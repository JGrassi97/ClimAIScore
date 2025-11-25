"""
Main orchestration class for climate LLM evaluation.
"""

import os
import json
import logging
import re
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

from ..utils.config import Config
from ..utils.data_loader import DataLoader
from ..utils import setup_langsmith_tracking
from .agents import AgentManager
from .metrics import EvaluationMetrics
from .pairwise_evaluator import PairwiseEvaluator
from ..models.model_factory import ModelFactory

logger = logging.getLogger(__name__)

# Helper per progress bar (tqdm opzionale)
def _progress(iterable, desc: str = ""):
    try:
        from tqdm import tqdm  # type: ignore
        return tqdm(iterable, desc=desc, leave=False)
    except Exception:
        # Fallback: restituisce l'iterabile originale senza progress bar
        return iterable


class ClimateEvaluator:
    """Main class for climate LLM evaluation."""
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize the climate evaluator.
        
        Args:
            config: System configuration. If None, uses default configuration.
        """
        self.config = config or Config()
        self.data_loader = DataLoader(self.config.data)
        self.agent_manager = AgentManager()
        # Initialize evaluation metrics
        self.metrics = EvaluationMetrics(self.config.evaluation)
        
        # Initialize pairwise evaluator
        self.pairwise_evaluator = PairwiseEvaluator(config, self.metrics)
        
        # LLM models (to be initialized externally)
        self.llm_instances = {}
        self.model_clients = {}  # Add model clients for our custom factory
        
        # Quiet mode (sopprime INFO/DEBUG se CLIMAISCORE_QUIET=1)
        self.quiet = os.getenv("CLIMAISCORE_QUIET", "0") in {"1", "true", "True"}
        if self.quiet:
            # Alza il livello a WARNING per i logger del pacchetto
            for lname in ["climaiscore", "climaiscore.core", "climaiscore.models", __name__]:
                logging.getLogger(lname).setLevel(logging.WARNING)

        # Setup LangSmith if enabled
        self.langsmith_client = setup_langsmith_tracking(self.config.langsmith)
        
        # Configuration validation
        config_errors = self.config.validate()
        if config_errors:
            logger.warning(f"Configuration issues: {config_errors}")
    
    def initialize_llm_models(self, llm_factory_function):
        """
        Initialize LLM models using a factory function.
        
        Args:
            llm_factory_function: Function that takes model_id and returns LLM instance
        """
        # Initialize generator models
        for model_config in self.config.generator_models:
            model_key = f"generator_{model_config.name}"
            use_langchain = True
            # Evita path LangChain per Ollama (nessuna integrazione LangChain prevista qui)
            if getattr(model_config, 'provider', None) == 'ollama' or model_config.model_id.startswith('ollama:') or model_config.model_id.startswith('ollama/'):
                use_langchain = False
            if use_langchain:
                try:
                    llm_instance = llm_factory_function(model_config.model_id)
                    self.llm_instances[model_key] = llm_instance
                    logger.info(f"Generator model initialized (LangChain): {model_config.name}")
                    continue
                except Exception as e:
                    logger.debug(f"LangChain factory failed for {model_config.name}: {e}")
            try:
                model_client = ModelFactory.create_model(model_config.__dict__)
                self.model_clients[model_key] = model_client
                logger.info(f"Generator model initialized (Custom): {model_config.name}")
            except Exception as e2:
                logger.error(f"Error initializing generator model {model_config.name}: {e2}")
        
        # Initialize evaluation models
        for model_config in self.config.evaluation_models:
            model_key = f"evaluator_{model_config.name}"
            use_langchain = True
            if getattr(model_config, 'provider', None) == 'ollama' or model_config.model_id.startswith('ollama:') or model_config.model_id.startswith('ollama/'):
                use_langchain = False
            if use_langchain:
                try:
                    llm_instance = llm_factory_function(model_config.model_id)
                    self.llm_instances[model_key] = llm_instance
                    logger.info(f"Evaluator model initialized (LangChain): {model_config.name}")
                    continue
                except Exception as e:
                    logger.debug(f"LangChain factory failed for {model_config.name}: {e}")
            try:
                model_client = ModelFactory.create_model(model_config.__dict__)
                self.model_clients[model_key] = model_client
                logger.info(f"Evaluator model initialized (Custom): {model_config.name}")
            except Exception as e2:
                logger.error(f"Error initializing evaluator model {model_config.name}: {e2}")

    def setup_agents(self, xclim_function=None):
        """
        Configure all agents based on configuration.
        Each agent is configured for each available generator model.
        
        Args:
            xclim_function: Function for XCLIM-AI (optional)
        """
        enabled_agents = self.config.get_enabled_agents()
        
        logger.info(f"Setting up {len(enabled_agents)} agents for {len(self.config.generator_models)} generator models")
        
        if xclim_function is not None:
            logger.info("XCLIM-AI function provided")
        else:
            logger.warning("XCLIM-AI function not provided - XCLIM-AI agents will not work")
        
        for agent_config in enabled_agents:
            logger.debug(f"Agent configuration: {agent_config.name} ({agent_config.type})")
            
            for generator_model in self.config.generator_models:
                try:
                    # Create a copy of agent_config with assigned model_config
                    from ..utils.config import AgentConfig
                    
                    agent_config_with_model = AgentConfig(
                        name=agent_config.name,
                        type=agent_config.type,
                        model_config=generator_model,  # Assign generator model
                        enabled=agent_config.enabled,
                        custom_params=agent_config.custom_params.copy()
                    )
                    
                    # Find corresponding LLM model for agents that require it
                    llm_instance = None
                    if agent_config.type in ["plain-llm"]:
                        generator_key = f"generator_{generator_model.name}"
                        llm_instance = self.llm_instances.get(generator_key)
                        
                        if llm_instance is None:
                            logger.warning(f"LLM model not found: {generator_model.name} for agent {agent_config.name}")
                            continue
                
                    # Create unique name for this agent-model combination
                    agent_instance_name = f"{agent_config.name}_{generator_model.name}"
                    
                    # Log parameters for debug
                    if agent_config.type == "xclim-ai":
                        logger.info(f"Creating XCLIM-AI agent: {agent_instance_name}")
                        logger.debug(f"  - XCLIM function: {'Present' if xclim_function else 'Missing'}")
                        logger.debug(f"  - Model: {generator_model.model_id}")
                    
                    # Create and register agent with correct configuration
                    agent = self.agent_manager.create_agent(
                        agent_config_with_model,  # Use configuration with model_config
                        llm_instance=llm_instance,
                        xclim_function=xclim_function
                    )
                    self.agent_manager.register_agent(agent, name=agent_instance_name)
                    
                    logger.info(f"Agent configured: {agent_instance_name}")
                    
                except Exception as e:
                    logger.error(f"Error configuring agent {agent_config.name} with model {generator_model.name}: {e}")
                    logger.exception("Full stack trace:")
    
    def run_generation(self, generator_model: str, force_regenerate: bool = False) -> Dict[str, List[str]]:
        """
        Esegue la generazione di risposte per tutti gli agenti che usano il modello generatore specificato.
        
        Args:
            generator_model: Nome del modello generatore da utilizzare
            force_regenerate: Se True, rigenera anche le risposte esistenti
            
        Returns:
            Dizionario con liste di path dei file di risposta per ogni agente
        """
        logger.info(f"Avvio generazione risposte con modello: {generator_model}")
        results = {}
        
        sample_data = self.data_loader.get_sample_data()
        
        # Filtra agenti che usano questo modello generatore (dal nome dell'agente)
        for agent_name in self.agent_manager.list_agents():
            if not agent_name.endswith(f"_{generator_model}"):
                continue
                
            # Estrae il nome base dell'agente (senza il suffisso del modello)
            base_agent_name = agent_name.rsplit('_', 1)[0]
            
            logger.info(f"Generazione risposte per agente: {base_agent_name} con modello {generator_model}")
            results[base_agent_name] = []
            
            for _, row in sample_data.iterrows():
                idx = row.name
                question_data = self.data_loader.get_question_data(idx)
                
                # Prepara path di output con modello generatore
                response_dir = self.config.output.base_output_dir / self.config.output.responses_dir / generator_model / base_agent_name
                response_path = response_dir / f"response_{idx}.json"
                
                # Controlla se già esiste
                if response_path.exists() and not force_regenerate:
                    logger.debug(f"Risposta già esistente per {base_agent_name} idx {idx}")
                    results[base_agent_name].append(str(response_path))
                    continue
                
                try:
                    # Genera risposta usando il nome completo dell'agente
                    response_text = self.agent_manager.generate_response(
                        agent_name=agent_name,
                        lat=question_data["lat"],
                        lon=question_data["lon"],
                        question=f'{question_data["question"]}',
                        idx=idx
                    )
                    
                    # Cattura token usage dall'agente
                    token_usage = None
                    agent = self.agent_manager.get_agent(agent_name)
                    if agent and hasattr(agent, 'get_last_token_usage'):
                        token_usage = agent.get_last_token_usage()
                        logger.debug(f"Token usage per {base_agent_name} idx {idx}: {token_usage}")
                    
                    # Prepara dati di risposta con token usage
                    response_data = {
                        "QuestionIdx": idx,
                        "Lat": question_data["lat"],
                        "Lon": question_data["lon"],
                        "QuestionText": question_data["question"],
                        "ResponseText": response_text,
                        "Theme": question_data["theme"],
                        "Category": question_data["category"],
                        "Timestamp": datetime.now().isoformat(),
                        "Agent": base_agent_name,
                        "GeneratorModel": generator_model,
                        "PromptTokens": token_usage.get("prompt_tokens", 0) if token_usage else 0,
                        "CompletionTokens": token_usage.get("completion_tokens", 0) if token_usage else 0,
                        "TotalTokens": token_usage.get("total_tokens", 0) if token_usage else 0,
                        "TokenUsageNote": token_usage.get("note", "") if token_usage else ""
                    }
                    
                    # Salva risposta
                    self.agent_manager.save_response(base_agent_name, response_data, response_path)
                    results[base_agent_name].append(str(response_path))
                    
                    logger.info(f"Risposta generata e salvata: {base_agent_name} idx {idx} (tokens: {token_usage.get('total_tokens', 0) if token_usage else 0})")
                    
                except Exception as e:
                    logger.error(f"Errore nella generazione risposta {base_agent_name} idx {idx}: {e}")
                    results[base_agent_name].append(f"ERROR: {str(e)}")
        
        return results
    
    def run_evaluation(self, generator_model: str, evaluation_model: str, force_reevaluate: bool = False) -> Dict[str, List[str]]:
        """Valuta le risposte generate per un dato (generator_model, evaluation_model)."""
        results: Dict[str, List[str]] = {}
        sample_data = self.data_loader.get_sample_data()

        evaluator_key = f"evaluator_{evaluation_model}"
        evaluator_llm = self.llm_instances.get(evaluator_key)
        evaluator_client = self.model_clients.get(evaluator_key)
        if evaluator_llm is None and evaluator_client is None:
            raise ValueError(f"Modello di valutazione non trovato: {evaluation_model}")

        model_type = "LangChain" if evaluator_llm is not None else "Custom"
        logger.info(f"Avvio valutazione con modelli: {generator_model} -> {evaluation_model} ({model_type})")

        matching_agents = [a for a in self.agent_manager.list_agents() if a.endswith(f"_{generator_model}")]
        logger.info(f"Agenti trovati per modello {generator_model}: {matching_agents}")
        if not matching_agents:
            logger.warning(f"Nessun agente trovato per il modello generatore: {generator_model}")
            return results

        for agent_name in _progress(matching_agents, desc=f"Eval {evaluation_model}"):
            base_agent_name = agent_name.rsplit('_', 1)[0]
            results[base_agent_name] = []

            for _, row in sample_data.iterrows():
                idx = row.name
                response_dir = (self.config.output.base_output_dir / self.config.output.responses_dir /
                                generator_model / base_agent_name)
                response_path = response_dir / f"response_{idx}.json"
                score_dir = (self.config.output.base_output_dir / self.config.output.scores_dir /
                             generator_model / evaluation_model / base_agent_name)
                score_path = score_dir / f"score_{idx}.csv"

                if score_path.exists() and not force_reevaluate:
                    results[base_agent_name].append(str(score_path))
                    continue

                response_data = self.agent_manager.load_response(response_path)
                if response_data is None:
                    results[base_agent_name].append("ERROR: Missing response")
                    continue

                try:
                    response_text = response_data["ResponseText"]
                    if base_agent_name == "XCLIM-Climsight":
                        appendix_path = (self.config.output.base_output_dir / "xclimai_resp" /
                                         generator_model / f"response_{idx}" / "final_output.md")
                        if appendix_path.exists():
                            with open(appendix_path, "r", encoding="utf-8") as f:
                                response_text += ("\n\nThe system also provides the following appendix:\n" + f.read())

                    evaluation_prompt = self.metrics.create_evaluation_prompt(
                        question=response_data["QuestionText"],
                        response=response_text
                    )
                    if evaluator_llm is not None:
                        raw_eval = evaluator_llm.invoke(evaluation_prompt)
                        evaluation_text = raw_eval.content if hasattr(raw_eval, 'content') else str(raw_eval)
                    else:
                        raw_eval = evaluator_client.invoke(evaluation_prompt)
                        evaluation_text = raw_eval.content if hasattr(raw_eval, 'content') else str(raw_eval)

                    scores = self.metrics.extract_json_from_response(evaluation_text)
                    if scores is None:
                        results[base_agent_name].append("ERROR: Invalid score format")
                        continue
                    if "average" not in scores or not isinstance(scores.get("average"), (int, float)):
                        scores["average"] = self.metrics.calculate_average(scores)
                    scores.update({
                        "System": base_agent_name,
                        "GeneratorModel": generator_model,
                        "EvaluatorModel": evaluation_model,
                        "QuestionIdx": idx,
                        "QuestionText": response_data["QuestionText"],
                        "ResponseText": response_text,
                        "Theme": response_data["Theme"],
                        "Category": response_data["Category"],
                        "Timestamp": datetime.now().isoformat(),
                        "GenerationPromptTokens": response_data.get("PromptTokens", 0),
                        "GenerationCompletionTokens": response_data.get("CompletionTokens", 0),
                        "GenerationTotalTokens": response_data.get("TotalTokens", 0),
                        "TokenUsageNote": response_data.get("TokenUsageNote", "")
                    })
                    self.metrics.export_scores([scores], score_path)
                    results[base_agent_name].append(str(score_path))
                except Exception as e:
                    logger.error(f"Errore valutazione {base_agent_name} idx {idx}: {e}")
                    results[base_agent_name].append(f"ERROR: {e}")

        logger.info(f"Valutazione completata per {len(results)} agenti con modello {generator_model}")
        return results
    
    def run_full_evaluation(self, force_regenerate: bool = False, force_reevaluate: bool = False) -> Dict[str, Any]:
        """
        Run complete evaluation process.
        
        Args:
            force_regenerate: If True, regenerate existing responses
            force_reevaluate: If True, reevaluate existing responses
        
        Returns:
            Dictionary with evaluation results
        """
        logger.info("Starting full evaluation process")
        
        results = {
            'generation': {},
            'evaluation': {},
            'summary': {}
        }
        
        # For each generator model
        for generator_model in self.config.generator_models:
            generator_name = generator_model.name
            
            logger.info(f"Processing generator model: {generator_name}")
            
            # Generate responses
            generation_results = self.run_generation(generator_name, force_regenerate)
            results['generation'][generator_name] = generation_results
            
            # Evaluate with each evaluator model
            results['evaluation'][generator_name] = {}
            
            for evaluator_model in self.config.evaluation_models:
                evaluator_name = evaluator_model.name
                
                logger.info(f"Evaluating with evaluator: {evaluator_name}")
                
                evaluation_results = self.run_evaluation(
                    generator_name, 
                    evaluator_name, 
                    force_reevaluate
                )
                results['evaluation'][generator_name][evaluator_name] = evaluation_results
        
        # Generate summary
        results['summary'] = self.generate_summary_report()
        
        logger.info("Full evaluation process completed")
        
        return results
    
    def generate_summary_report(self) -> Dict[str, Any]:
        """Generate summary report of evaluation results."""
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'config_summary': {
                'generator_models': len(self.config.generator_models),
                'evaluation_models': len(self.config.evaluation_models),
                'enabled_agents': len(self.config.get_enabled_agents()),
                'sample_size': len(self.data_loader.get_sample_data())
            },
            'agents': [agent.name for agent in self.config.get_enabled_agents()],
            'evaluation_criteria': self.config.evaluation.criteria
        }
        
        # Save summary to file
        try:
            output_dir = self.config.output.base_output_dir / self.config.output.reports_dir
            output_dir.mkdir(parents=True, exist_ok=True)
            
            summary_file = output_dir / f"evaluation_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
                
            logger.info(f"Summary report saved to: {summary_file}")
            
        except Exception as e:
            logger.warning(f"Could not save summary report: {e}")
        
        return summary
    def get_results_summary(self) -> Dict[str, Any]:
        """
        Restituisce un riassunto dei risultati disponibili.
        
        Returns:
            Dizionario con riassunto dei risultati
        """
        summary = {
            "data_summary": self.data_loader.get_data_summary(),
            "agents": self.agent_manager.list_agents(),
            "config": {
                "generator_models": [m.name for m in self.config.generator_models],
                "evaluation_models": [m.name for m in self.config.evaluation_models],
                "criteria": self.config.evaluation.criteria
            }
        }
        
        return summary
    
    def _get_scores_output_path(self, generator_model: str, evaluator_model: str, 
                           agent_name: str, question_idx: int) -> Path:
        """
        Genera il path per salvare i punteggi di valutazione.
        Include il nome del set di metriche utilizzate.
        
        Args:
            generator_model: Nome del modello generatore
            evaluator_model: Nome del modello di valutazione
            agent_name: Nome dell'agente
            question_idx: Indice della domanda
            
        Returns:
            Path completo per il file di output
        """
        # Ottieni il nome del set di metriche dalla configurazione
        metrics_name = getattr(self.config.evaluation, 'criteria_set', 'climate_services')
        
        # Struttura: scores_{metrics_name}/generator_model/evaluator_model/agent_name/
        scores_dir = self.config.output.base_output_dir / f"scores_{metrics_name}"
        agent_scores_dir = scores_dir / generator_model / evaluator_model / agent_name
        agent_scores_dir.mkdir(parents=True, exist_ok=True)
        
        return agent_scores_dir / f"score_{question_idx}.csv"
    
    def generate_evaluation_report(self) -> Dict[str, Any]:
        """Genera un report completo della valutazione."""
        
        logger.info("Generazione report di valutazione...")
        
        # Ottieni il nome del set di metriche
        metrics_name = getattr(self.config.evaluation, 'criteria_set', 'climate_services')
        
        report = {
            "evaluation_summary": {
                "timestamp": datetime.now().isoformat(),
                "metrics_set": metrics_name,  # Aggiungi info sulle metriche
                "total_questions": len(self.questions_data),
                "total_agents": len(self.agent_manager.agents),
                "generator_models": [model.name for model in self.config.generator_models],
                "evaluation_models": [model.name for model in self.config.evaluation_models],
                "criteria": self.evaluation_metrics.criteria
            },
            "agent_performance": {},
            "model_performance": {},
            "detailed_statistics": {}
        }
        
        # Carica tutti i risultati di valutazione dalla directory scores_{metrics_name}
        scores_dir = self.config.output.base_output_dir / f"scores_{metrics_name}"
        
        if scores_dir.exists():
            all_scores = []
            
            for score_file in scores_dir.rglob("score_*.csv"):
                try:
                    df = pd.read_csv(score_file)
                    # Estrai metadati dal path
                    parts = score_file.relative_to(scores_dir).parts
                    if len(parts) >= 4:  # generator/evaluator/agent/file
                        df['generator_model'] = parts[0]
                        df['evaluator_model'] = parts[1] 
                        df['agent'] = parts[2]
                        df['question_idx'] = score_file.stem.split('_')[1]
                        all_scores.append(df)
                except Exception as e:
                    logger.warning(f"Errore caricamento score da {score_file}: {e}")
            
            if all_scores:
                combined_scores = pd.concat(all_scores, ignore_index=True)
                
                # Statistiche per agente
                agent_stats = combined_scores.groupby('agent')[self.evaluation_metrics.criteria].mean()
                report["agent_performance"] = agent_stats.to_dict('index')
                
                # Statistiche per modello generatore
                model_stats = combined_scores.groupby('generator_model')[self.evaluation_metrics.criteria].mean()
                report["model_performance"] = model_stats.to_dict('index')
                
                # Statistiche dettagliate
                report["detailed_statistics"] = {
                    "overall_means": combined_scores[self.evaluation_metrics.criteria].mean().to_dict(),
                    "overall_stds": combined_scores[self.evaluation_metrics.criteria].std().to_dict()
                }
        
        # Salva il report nella directory appropriata
        reports_dir = self.config.output.base_output_dir / self.config.output.reports_dir
        reports_dir.mkdir(parents=True, exist_ok=True)
        
        report_file = reports_dir / f"evaluation_report_{metrics_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        logger.info(f"Report salvato in: {report_file}")
        
        return report
    
    def run_pairwise_evaluation(self, generator_model: str, evaluation_model: str, 
                               force_reevaluate: bool = False) -> Dict[str, Any]:
        """
        Esegue una valutazione pairwise tra agenti.
        
        Args:
            generator_model: Nome del modello generatore
            evaluation_model: Nome del modello di valutazione
            force_reevaluate: Se True, rivaluta anche le coppie già valutate
            
        Returns:
            Risultati della valutazione pairwise
        """
        logger.info(f"Avvio valutazione pairwise: {generator_model} -> {evaluation_model}")
        
        # Ottieni l'istanza del modello di valutazione
        evaluator_key = f"evaluator_{evaluation_model}"
        evaluator_llm = self.llm_instances.get(evaluator_key)
        evaluator_client = self.model_clients.get(evaluator_key)
        
        if evaluator_llm is None and evaluator_client is None:
            raise ValueError(f"Modello di valutazione non trovato: {evaluation_model}")
        
        model_instance = evaluator_llm if evaluator_llm is not None else evaluator_client
        
        # Passa il modello al pairwise evaluator
        return self.pairwise_evaluator.run_pairwise_evaluation_with_model(
            generator_model, evaluation_model, model_instance, force_reevaluate
        )
    
    def run_full_pairwise_evaluation(self, force_regenerate: bool = False, 
                                   force_reevaluate: bool = False) -> Dict[str, Any]:
        """
        Esegue valutazione pairwise completa per tutte le combinazioni modello/valutatore.
        
        Args:
            force_regenerate: Se True, rigenera le risposte
            force_reevaluate: Se True, rivaluta le coppie già valutate
            
        Returns:
            Risultati completi della valutazione pairwise
        """
        logger.info("Avvio valutazione pairwise completa")
        
        results = {
            "pairwise_results": {},
            "summary": {}
        }
        
        # Genera risposte se necessario
        if force_regenerate:
            logger.info("Generazione risposte...")
            for model_config in self.config.generator_models:
                self.run_generation(model_config.name, force_regenerate)
        
        # Valutazione pairwise per ogni combinazione
        for generator_config in _progress(self.config.generator_models, desc="Pairwise: generators"):
            generator_name = generator_config.name
            results["pairwise_results"][generator_name] = {}
            
            for evaluator_config in _progress(self.config.evaluation_models, desc=f"{generator_name}: evaluators"):
                evaluator_name = evaluator_config.name
                
                logger.info(f"Valutazione pairwise: {generator_name} -> {evaluator_name}")
                
                try:
                    pairwise_result = self.run_pairwise_evaluation(
                        generator_name, evaluator_name, force_reevaluate
                    )
                    results["pairwise_results"][generator_name][evaluator_name] = pairwise_result
                    
                    # Analizza risultati
                    analysis = self.pairwise_evaluator.analyze_pairwise_results(
                        generator_name, evaluator_name
                    )
                    results["summary"][f"{generator_name}_{evaluator_name}"] = analysis
                    
                except Exception as e:
                    logger.error(f"Errore valutazione pairwise {generator_name}->{evaluator_name}: {e}")
                    results["pairwise_results"][generator_name][evaluator_name] = {
                        "error": str(e),
                        "pairs_evaluated": 0
                    }
        
        # Salva risultati summary
        summary_file = (self.config.output.base_output_dir / 
                       f"pairwise_summary_{self.metrics.criteria_set}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        
        logger.info(f"Risultati pairwise salvati in: {summary_file}")
        
        return results
    
    def run_full_evaluation_with_pairwise(self, force_regenerate: bool = False, 
                                         force_reevaluate: bool = False, 
                                         include_pairwise: bool = True) -> Dict[str, Any]:
        """
        Esegue valutazione completa inclusa quella pairwise.
        
        Args:
            force_regenerate: Se True, rigenera le risposte esistenti
            force_reevaluate: Se True, rivaluta anche le risposte già valutate
            include_pairwise: Se True, include anche la valutazione pairwise
        
        Returns:
            Risultati completi di valutazione
        """
        logger.info("Avvio valutazione completa con pairwise")
        
        results = {
            'generation': {},
            'evaluation': {},
            'pairwise': {},
            'summary': {}
        }
        
        # Esegui generazione e valutazione standard
        standard_results = self.run_full_evaluation(force_regenerate, force_reevaluate)
        results['generation'] = standard_results['generation']
        results['evaluation'] = standard_results['evaluation']
        
        # Esegui valutazione pairwise se richiesta
        if include_pairwise:
            logger.info("Avvio valutazione pairwise")
            
            for generator_model in self.config.generator_models:
                generator_name = generator_model.name
                results['pairwise'][generator_name] = {}
                
                for evaluator_model in self.config.evaluation_models:
                    evaluator_name = evaluator_model.name
                    
                    try:
                        pairwise_result = self.run_pairwise_evaluation(
                            generator_name, evaluator_name, force_reevaluate
                        )
                        results['pairwise'][generator_name][evaluator_name] = pairwise_result
                        
                        # Analizza risultati pairwise
                        analysis = self.pairwise_evaluator.analyze_pairwise_results(
                            generator_name, evaluator_name
                        )
                        results['pairwise'][generator_name][f"{evaluator_name}_analysis"] = analysis
                        
                    except Exception as e:
                        logger.error(f"Errore pairwise {generator_name}->{evaluator_name}: {e}")
                        results['pairwise'][generator_name][evaluator_name] = {
                            "error": str(e),
                            "pairs_evaluated": 0
                        }
        
        # Genera summary combinato
        results['summary'] = {
            **standard_results.get('summary', {}),
            'pairwise_summary': self._generate_pairwise_summary(results['pairwise'])
        }
        
        return results
    
    def _generate_pairwise_summary(self, pairwise_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Genera un riassunto dei risultati pairwise.
        
        Args:
            pairwise_results: Risultati della valutazione pairwise
        
        Returns:
            Riassunto dei risultati pairwise
        """
        summary = {
            "total_generator_models": len(pairwise_results),
            "total_pairs_evaluated": 0,
            "comparison_overview": {}
        }
        
        for generator_name, generator_results in pairwise_results.items():
            for evaluator_name, evaluator_results in generator_results.items():
                if evaluator_name.endswith("_analysis"):
                    continue
                    
                if isinstance(evaluator_results, dict) and "pairs_evaluated" in evaluator_results:
                    summary["total_pairs_evaluated"] += evaluator_results["pairs_evaluated"]
                    
                    # Trova l'analisi corrispondente
                    analysis_key = f"{evaluator_name}_analysis"
                    if analysis_key in generator_results:
                        analysis = generator_results[analysis_key]
                        if "pairwise_comparisons" in analysis:
                            summary["comparison_overview"][f"{generator_name}_{evaluator_name}"] = analysis["pairwise_comparisons"]
        
        return summary
