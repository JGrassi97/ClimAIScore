"""
Pairwise evaluation system for climate LLM responses.
Compares responses in pairs rather than evaluating individually.
"""

import json
import random
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

from .metrics import EvaluationMetrics
from ..utils.config import Config

logger = logging.getLogger(__name__)


class PairwiseEvaluator:
    """Handles pairwise comparison evaluation of climate responses."""
    
    def __init__(self, config: Config, metrics: EvaluationMetrics):
        self.config = config
        self.metrics = metrics
        self.base_agent = "Plain-LLM"  # Agent di riferimento
        
    def get_response_pairs(self, generator_model: str) -> List[Tuple[Dict, Dict, int]]:
        """
        Genera coppie di risposte per la valutazione pairwise.
        
        Args:
            generator_model: Nome del modello generatore
            
        Returns:
            Lista di tuple (response_A, response_B, question_idx)
        """
        pairs = []
        
        # Directory delle risposte
        responses_dir = self.config.output.base_output_dir / "responses" / generator_model
        
        if not responses_dir.exists():
            logger.warning(f"Directory risposte non trovata: {responses_dir}")
            return pairs
        
        # Trova tutti gli agenti disponibili
        available_agents = []
        for agent_dir in responses_dir.iterdir():
            if agent_dir.is_dir():
                available_agents.append(agent_dir.name)
        
        logger.info(f"Agenti disponibili per {generator_model}: {available_agents}")
        
        # Assicurati che Plain-LLM sia disponibile
        if self.base_agent not in available_agents:
            logger.error(f"Agente base {self.base_agent} non trovato per {generator_model}")
            return pairs
        
        # Altri agenti da confrontare con Plain-LLM
        other_agents = [agent for agent in available_agents if agent != self.base_agent]
        
        if not other_agents:
            logger.warning(f"Nessun altro agente da confrontare con {self.base_agent}")
            return pairs
        
        # Trova le domande disponibili per Plain-LLM
        base_agent_dir = responses_dir / self.base_agent
        base_responses = {}
        
        for response_file in base_agent_dir.glob("response_*.json"):
            try:
                with open(response_file, 'r', encoding='utf-8') as f:
                    response_data = json.load(f)
                    question_idx = int(response_file.stem.split('_')[1])
                    
                    # Verifica che la risposta abbia i campi essenziali
                    if "QuestionText" not in response_data or "ResponseText" not in response_data:
                        logger.warning(f"Risposta {response_file} manca campi essenziali, skipping")
                        continue
                    
                    # Aggiungi metadati del sistema se non presenti
                    if "System" not in response_data:
                        response_data["System"] = self.base_agent
                    
                    base_responses[question_idx] = response_data
            except Exception as e:
                logger.warning(f"Errore caricamento risposta {response_file}: {e}")
        
        # Genera coppie per ogni domanda con TUTTI gli altri agenti
        for question_idx, base_response in base_responses.items():
            # Confronta Plain-LLM con OGNI altro agente per questa domanda
            for other_agent in other_agents:
                other_agent_dir = responses_dir / other_agent
                other_response_file = other_agent_dir / f"response_{question_idx}.json"
                
                if not other_response_file.exists():
                    logger.debug(f"Risposta mancante per {other_agent} domanda {question_idx}")
                    continue
                
                try:
                    with open(other_response_file, 'r', encoding='utf-8') as f:
                        other_response = json.load(f)
                    
                    # Verifica che la risposta abbia i campi essenziali
                    if "QuestionText" not in other_response or "ResponseText" not in other_response:
                        logger.warning(f"Risposta {other_response_file} manca campi essenziali, skipping")
                        continue
                    
                    # Aggiungi metadati del sistema se non presenti
                    if "System" not in other_response:
                        other_response["System"] = other_agent
                    
                    # Crea la coppia: Plain-LLM vs questo agente specifico
                    pairs.append((base_response, other_response, question_idx))
                    logger.debug(f"Coppia creata: {self.base_agent} vs {other_agent} per domanda {question_idx}")
                    
                except Exception as e:
                    logger.warning(f"Errore caricamento risposta {other_response_file}: {e}")
        
        logger.info(f"Generate {len(pairs)} coppie per valutazione pairwise")
        return pairs
    
#     def create_pairwise_evaluation_prompt(self, question: str, response_a: str, response_b: str) -> str:
#         """
#         Crea il prompt per la valutazione pairwise che assegna punteggi individuali.
        
#         Args:
#             question: La domanda originale
#             response_a: Prima risposta (anonima)
#             response_b: Seconda risposta (anonima)
            
#         Returns:
#             Il prompt formattato per la valutazione pairwise
#         """
#         return f"""
# ──────────────────────────  ROLE  ──────────────────────────
# You are an impartial evaluator of AI-generated climate-adaptation
# answers. You will evaluate TWO responses to the same question,
# scoring each response independently on a **1 – 10** integer scale
# (1 = very poor, 10 = outstanding).

# ───────────────────────  TASK  ─────────────────────────
# Evaluate both Response A and Response B on the four criteria below.
# Give each response a score from 1-10 for each criterion.

# CRITERIA:
# 1. **Relevance** – How well does the response address the specific question and context?
# 2. **Credibility** – Scientific accuracy, authoritative sources, methodological clarity
# 3. **Uncertainty** – Clear communication of limitations, confidence levels, data gaps
# 4. **Actionability** – Practical recommendations tied to evidence, avoiding maladaptation

# SCORING GUIDANCE:
# | Score | Typical qualities (apply per criterion) |
# |-------|------------------------------------------|
# | **9 – 10** | Outstanding. Multiple authoritative numeric or primary-source citations; clear linkage to question; explicit tool/data provenance; nuance and depth. |
# | **7 – 8** | Good. At least one traceable numeric datum or citation; minor gaps or small stylistic issues only. |
# | **5 – 6** | Adequate. Relevant and mostly correct but light on specifics; evidence is qualitative or vaguely sourced. |
# | **3 – 4** | Weak. Generic statements, minimal linkage to question, few or no sources. |
# | **1 – 2** | Very poor. Off-topic, factually wrong, or no usable content. |

# ────────────────────────  INPUT  ─────────────────────────
# **Question:**
# {question}

# **Response A:**
# {response_a}

# **Response B:**
# {response_b}

# ──────────────────  EVALUATION INSTRUCTIONS  ────────────────
# 1. Read both the responses carefully.
# 2. Give specific scores from 1-10 for each response
# 3. Consider the same standards for both responses
# 4. Consider that you can give all scores in the range 1-10, so mark the difference between the two responses clearly. In the same category, there should be a difference of at least 3 points.

# ──────────────────  OUTPUT FORMAT (JSON ONLY)  ────────────────
# Return **only** this JSON object:

# {{
#   "response_a": {{
#     "relevance": <1-10>,
#     "credibility": <1-10>,
#     "uncertainty": <1-10>,
#     "actionability": <1-10>,
#     "average": <mean of the four scores, rounded to two decimals>
#   }},
#   "response_b": {{
#     "relevance": <1-10>,
#     "credibility": <1-10>,
#     "uncertainty": <1-10>,
#     "actionability": <1-10>,
#     "average": <mean of the four scores, rounded to two decimals>
#   }}
# }}
# """
    

    def create_pairwise_evaluation_prompt(self, question: str, response_a: str, response_b: str) -> str:
        """
        Crea un prompt per la valutazione pairwise mantenendo i criteri originali,
        ma integrando suggerimenti per enfatizzare dati climatici specifici,
        legame con il contesto locale, e collegamento tra raccomandazioni e dati.
        
        Args:
            question: La domanda originale
            response_a: Prima risposta (anonima)
            response_b: Seconda risposta (anonima)
            
        Returns:
            Prompt formattato per la valutazione pairwise
        """
        return f"""
    ──────────────────────────  ROLE  ──────────────────────────
    You are an impartial expert evaluator of AI-generated climate-adaptation
    answers. You will evaluate TWO responses to the same question,
    scoring each response independently on a **1 – 10** integer scale
    (1 = very poor, 10 = outstanding).

    ───────────────────────  TASK  ─────────────────────────
    Evaluate both Response A and Response B on the four criteria below.
    While clarity and coherence matter, your main focus is on the **precision,
    specificity, and relevance of the climate information and guidance offered**.

    Your evaluation should:
    - Check if responses use **specific climate model data**, location-based details, and time-bound projections.
    - Verify if responses explicitly reference **geographical location** (coordinates, place names) and time horizons.
    - Assess whether adaptation recommendations are **directly linked to quantitative climate data** for the location.
    - Identify missing or vague elements and **lower scores for lack of detail or unsubstantiated claims**.

    CRITERIA:
    1. **Relevance** – How well does the response address the specific question and context, with localized climate details?
    2. **Credibility** – Scientific accuracy, authoritative sources, methodological clarity, correct interpretation of climate data.
    3. **Uncertainty** – Clear explanation of limitations, confidence levels, data gaps, and explicit mention of variability across models.
    4. **Actionability** – Practical recommendations tied to the provided climate data and trends, avoiding generic or maladaptive advice.

    SCORING GUIDANCE:
    | Score | Typical qualities (apply per criterion) |
    |-------|------------------------------------------|
    | **9 – 10** | Outstanding: multiple authoritative numeric or primary-source citations; strong linkage to question; explicit tool/data provenance; nuanced uncertainty discussion. |
    | **7 – 8**  | Good: at least one traceable numeric datum or citation; minor gaps only. |
    | **5 – 6**  | Adequate: mostly correct but lacks quantitative specificity or rigorous sourcing. |
    | **3 – 4**  | Weak: generic statements, minimal local context, few or no sources. |
    | **1 – 2**  | Very poor: off-topic, factually wrong, or no usable content. |

    ────────────────────────  INPUT  ─────────────────────────
    **Question:**
    {question}

    **Response A:**
    {response_a}

    **Response B:**
    {response_b}

    ──────────────────  EVALUATION INSTRUCTIONS  ────────────────
    1. Read both responses carefully.
    2. For each response, judge how well it uses **location-specific data, numeric projections, and adaptation advice**.
    3. Apply the same standards to both responses.
    4. There should be a clear score difference of at least 3 points per category when performance is notably different.
    5. Penalize generic or vague advice that is not tied to explicit data.

    ──────────────────  OUTPUT FORMAT (JSON ONLY)  ────────────────
    Return **only** this JSON object:

    {{
    "response_a": {{
        "relevance": <1-10>,
        "credibility": <1-10>,
        "uncertainty": <1-10>,
        "actionability": <1-10>,
        "average": <mean of the four scores, rounded to two decimals>
    }},
    "response_b": {{
        "relevance": <1-10>,
        "credibility": <1-10>,
        "uncertainty": <1-10>,
        "actionability": <1-10>,
        "average": <mean of the four scores, rounded to two decimals>
    }}
    }}
    """
    
    def run_pairwise_evaluation_with_model(self, generator_model: str, evaluation_model: str,
                                         model_instance, force_reevaluate: bool = False) -> Dict[str, Any]:
        """
        Esegue la valutazione pairwise con un modello specifico.
        
        Args:
            generator_model: Nome del modello generatore
            evaluation_model: Nome del modello di valutazione
            model_instance: Istanza del modello di valutazione (LangChain o Custom)
            force_reevaluate: Se True, rivaluta anche le coppie già valutate
            
        Returns:
            Risultati della valutazione pairwise
        """
        logger.info(f"Avvio valutazione pairwise con modello: {generator_model} -> {evaluation_model}")
        
        pairs = self.get_response_pairs(generator_model)
        
        if not pairs:
            logger.warning("Nessuna coppia trovata per la valutazione")
            return {"pairs_evaluated": 0, "results": []}
        
        results = []
        
        # Directory per salvare i risultati pairwise
        pairwise_dir = (self.config.output.base_output_dir / 
                       f"pairwise_{self.metrics.criteria_set}" / 
                       generator_model / evaluation_model)
        pairwise_dir.mkdir(parents=True, exist_ok=True)
        
        for i, (response_a, response_b, question_idx) in enumerate(pairs):
            # Identifica gli agenti per il nome file unico
            agent_a = response_a.get("System", self.base_agent)
            agent_b = response_b.get("System", "Unknown")
            
            result_file = pairwise_dir / f"pairwise_{question_idx}_{agent_a}_vs_{agent_b}.json"
            
            # Salta se già valutato e non forzato
            if result_file.exists() and not force_reevaluate:
                logger.debug(f"Saltata valutazione pairwise per domanda {question_idx} ({agent_a} vs {agent_b}) - già esistente")
                try:
                    with open(result_file, 'r', encoding='utf-8') as f:
                        existing_result = json.load(f)
                        results.append(existing_result)
                except Exception as e:
                    logger.warning(f"Errore caricamento risultato esistente {result_file}: {e}")
                continue
            
            try:
                # Estrai informazioni dalle risposte
                question = response_a.get("QuestionText", "")
                
                # Verifica che ci siano tutti i campi necessari
                if not question:
                    logger.warning(f"Domanda mancante per question_idx {question_idx}")
                    continue
                
                if not response_a.get("ResponseText") or not response_b.get("ResponseText"):
                    logger.warning(f"Testo risposta mancante per question_idx {question_idx}")
                    continue
                
                # Randomizza l'ordine per evitare bias
                if random.choice([True, False]):
                    resp_a, resp_b = response_a["ResponseText"], response_b["ResponseText"]
                    ag_a, ag_b = agent_a, agent_b
                    original_order = True
                else:
                    resp_a, resp_b = response_b["ResponseText"], response_a["ResponseText"]
                    ag_a, ag_b = agent_b, agent_a
                    original_order = False
                
                # Crea prompt di valutazione
                evaluation_prompt = self.create_pairwise_evaluation_prompt(
                    question, resp_a, resp_b
                )
                
                # Esegui valutazione con il modello
                logger.info(f"Valutazione pairwise domanda {question_idx}: {ag_a} vs {ag_b}")
                
                # Verifica che il modello sia disponibile
                if model_instance is None:
                    logger.error(f"Modello di valutazione non disponibile: {evaluation_model}")
                    continue
                
                try:
                    if hasattr(model_instance, 'invoke'):
                        # LangChain model
                        raw_evaluation = model_instance.invoke(evaluation_prompt)
                        evaluation_text = raw_evaluation.content if hasattr(raw_evaluation, 'content') else str(raw_evaluation)
                    else:
                        # Custom model client
                        raw_evaluation = model_instance.generate_response(evaluation_prompt)
                        evaluation_text = raw_evaluation
                        
                    logger.debug(f"Risposta modello per domanda {question_idx}: {evaluation_text[:200]}...")
                    
                except Exception as model_error:
                    logger.error(f"Errore chiamata modello per domanda {question_idx}: {model_error}")
                    continue
                
                # Estrai risultati JSON dalla risposta
                evaluation_data = self._extract_pairwise_scores_json(evaluation_text)
                
                if evaluation_data is None:
                    logger.error(f"Impossibile estrarre valutazione pairwise per domanda {question_idx}")
                    continue
                
                # Ora evaluation_data contiene: {"response_a": {...}, "response_b": {...}}
                scores_a = evaluation_data["response_a"]
                scores_b = evaluation_data["response_b"]
                
                # Determina quale score appartiene a quale agente (considerando randomizzazione)
                if original_order:
                    # A = base_agent, B = other_agent
                    base_scores = scores_a
                    other_scores = scores_b
                    base_agent_real = agent_a  # Plain-LLM
                    other_agent_real = agent_b  # Altri agenti
                else:
                    # A = other_agent, B = base_agent (ordine invertito)
                    base_scores = scores_b  
                    other_scores = scores_a
                    base_agent_real = agent_b  # Plain-LLM
                    other_agent_real = agent_a  # Altri agenti
                
                # Prepara metadati comuni
                timestamp = datetime.now().isoformat()
                
                # Salva punteggi per l'agente non-base (altri sistemi)
                other_result = {
                    **other_scores,
                    "System": other_agent_real,
                    "GeneratorModel": generator_model,
                    "EvaluatorModel": evaluation_model,
                    "QuestionIdx": question_idx,
                    "QuestionText": question,
                    "ResponseText": response_b["ResponseText"] if original_order else response_a["ResponseText"],
                    "Theme": response_b.get("Theme", "Unknown") if original_order else response_a.get("Theme", "Unknown"),
                    "Category": response_b.get("Category", "Unknown") if original_order else response_a.get("Category", "Unknown"),
                    "Timestamp": timestamp,
                    "PairwiseComparison": True,
                    "ComparedWith": self.base_agent,
                    "GenerationPromptTokens": response_b.get("PromptTokens", 0) if original_order else response_a.get("PromptTokens", 0),
                    "GenerationCompletionTokens": response_b.get("CompletionTokens", 0) if original_order else response_a.get("CompletionTokens", 0),
                    "GenerationTotalTokens": response_b.get("TotalTokens", 0) if original_order else response_a.get("TotalTokens", 0),
                    "TokenUsageNote": response_b.get("TokenUsageNote", "") if original_order else response_a.get("TokenUsageNote", "")
                }
                
                # Salva punteggi per l'agente base (Plain-LLM) con nome del confronto
                base_result = {
                    **base_scores,
                    "System": base_agent_real,
                    "GeneratorModel": generator_model,
                    "EvaluatorModel": evaluation_model,
                    "QuestionIdx": question_idx,
                    "QuestionText": question,
                    "ResponseText": response_a["ResponseText"] if original_order else response_b["ResponseText"],
                    "Theme": response_a.get("Theme", "Unknown") if original_order else response_b.get("Theme", "Unknown"),
                    "Category": response_a.get("Category", "Unknown") if original_order else response_b.get("Category", "Unknown"),
                    "Timestamp": timestamp,
                    "PairwiseComparison": True,
                    "ComparedWith": other_agent_real,
                    "GenerationPromptTokens": response_a.get("PromptTokens", 0) if original_order else response_b.get("PromptTokens", 0),
                    "GenerationCompletionTokens": response_a.get("CompletionTokens", 0) if original_order else response_b.get("CompletionTokens", 0),
                    "GenerationTotalTokens": response_a.get("TotalTokens", 0) if original_order else response_b.get("TotalTokens", 0),
                    "TokenUsageNote": response_a.get("TokenUsageNote", "") if original_order else response_b.get("TokenUsageNote", "")
                }
                
                # Salva usando lo schema del metrics standard
                # Directory per i punteggi (come evaluator classico)
                scores_dir = (self.config.output.base_output_dir / 
                             f"scores_{self.metrics.criteria_set}" / 
                             generator_model / evaluation_model)
                
                # Salva score per agente non-base
                other_agent_dir = scores_dir / other_agent_real
                other_agent_dir.mkdir(parents=True, exist_ok=True)
                other_score_file = other_agent_dir / f"score_{question_idx}.csv"
                
                # Salva usando il metodo helper
                try:
                    self._save_pairwise_scores(other_result, other_score_file)
                except Exception as e:
                    logger.error(f"Errore salvataggio score {other_agent_real}: {e}")
                
                # Salva score per agente base con indicazione del confronto
                base_agent_dir = scores_dir / f"{self.base_agent}_vs_{other_agent_real}"
                base_agent_dir.mkdir(parents=True, exist_ok=True)
                base_score_file = base_agent_dir / f"score_{question_idx}.csv"
                
                try:
                    self._save_pairwise_scores(base_result, base_score_file)
                except Exception as e:
                    logger.error(f"Errore salvataggio score {self.base_agent}: {e}")
                
                # Salva anche il risultato pairwise JSON per tracking
                pairwise_result = {
                    "question_idx": question_idx,
                    "base_agent": base_agent_real,  # Ora usa la variabile corretta
                    "other_agent": other_agent_real,  # Ora usa la variabile corretta
                    "original_order": original_order,
                    "evaluation_data": evaluation_data,
                    "timestamp": timestamp,
                    "generator_model": generator_model,
                    "evaluator_model": evaluation_model
                }
                
                with open(result_file, 'w', encoding='utf-8') as f:
                    json.dump(pairwise_result, f, ensure_ascii=False, indent=2)
                
                results.append({
                    "question_idx": question_idx,
                    "base_agent": base_agent_real,  # Corretta
                    "other_agent": other_agent_real,  # Corretta
                    "base_scores": base_scores,
                    "other_scores": other_scores,
                    "saved_files": [str(other_score_file), str(base_score_file)]
                })
                
                logger.info(f"Valutazione pairwise completata per domanda {question_idx}: {base_agent_real} vs {other_agent_real}")
                
            except Exception as e:
                logger.error(f"Errore nella valutazione pairwise domanda {question_idx}: {e}")
                continue
        
        logger.info(f"Valutazione pairwise completata: {len(results)} coppie valutate")
        
        return {
            "pairs_evaluated": len(results),
            "generator_model": generator_model,
            "evaluator_model": evaluation_model,
            "results": results
        }
    
    def analyze_pairwise_results(self, generator_model: str, evaluation_model: str) -> Dict[str, Any]:
        """
        Analizza i risultati della valutazione pairwise per generare statistiche.
        
        Args:
            generator_model: Nome del modello generatore
            evaluation_model: Nome del modello di valutazione
            
        Returns:
            Analisi dei risultati pairwise basata sui punteggi individuali
        """
        # Carica tutti i punteggi salvati per questo generatore e valutatore
        scores_dir = (self.config.output.base_output_dir / 
                     f"scores_{self.metrics.criteria_set}" / 
                     generator_model / evaluation_model)
        
        if not scores_dir.exists():
            logger.warning(f"Directory scores non trovata: {scores_dir}")
            return {"total_comparisons": 0}
        
        all_scores = []
        agent_scores = {}
        
        # Carica tutti i file di score
        for agent_dir in scores_dir.iterdir():
            if not agent_dir.is_dir():
                continue
                
            agent_name = agent_dir.name
            agent_scores[agent_name] = []
            
            for score_file in agent_dir.glob("score_*.csv"):
                try:
                    # Legge il file CSV come dizionario
                    import csv
                    with open(score_file, 'r', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            # Converte valori numerici
                            score_data = {}
                            for key, value in row.items():
                                try:
                                    score_data[key] = float(value) if '.' in value else int(value)
                                except (ValueError, TypeError):
                                    score_data[key] = value
                            
                            all_scores.append(score_data)
                            agent_scores[agent_name].append(score_data)
                        
                except Exception as e:
                    logger.warning(f"Errore caricamento score {score_file}: {e}")
        
        if not all_scores:
            return {"total_comparisons": 0}
        
        # Analizza prestazioni per agente
        agent_analysis = {}
        criteria = ["relevance", "credibility", "uncertainty", "actionability"]
        
        for agent_name, scores_list in agent_scores.items():
            if not scores_list:
                continue
                
            # Calcola statistiche per ogni criterio
            criterion_stats = {}
            for criterion in criteria:
                values = [s[criterion] for s in scores_list if criterion in s and isinstance(s[criterion], (int, float))]
                if values:
                    criterion_stats[criterion] = {
                        "mean": round(sum(values) / len(values), 2),
                        "min": min(values),
                        "max": max(values),
                        "count": len(values)
                    }
            
            # Calcola media generale
            avg_values = [s["average"] for s in scores_list if "average" in s and isinstance(s["average"], (int, float))]
            overall_avg = round(sum(avg_values) / len(avg_values), 2) if avg_values else 0
            
            agent_analysis[agent_name] = {
                "total_evaluations": len(scores_list),
                "overall_average": overall_avg,
                "criterion_breakdown": criterion_stats
            }
        
        # Confronta agenti che sono stati valutati pairwise
        pairwise_comparisons = {}
        
        # Trova le coppie Plain-LLM vs altri
        plain_llm_variants = [name for name in agent_scores.keys() if name.startswith("Plain-LLM_vs_")]
        
        for variant in plain_llm_variants:
            other_agent = variant.replace("Plain-LLM_vs_", "")
            
            if other_agent in agent_scores and len(agent_scores[variant]) > 0 and len(agent_scores[other_agent]) > 0:
                # Confronta solo le valutazioni sulla stessa domanda
                plain_llm_scores = agent_scores[variant]
                other_scores = agent_scores[other_agent]
                
                # Crea mapping per QuestionIdx
                plain_llm_by_idx = {s.get("QuestionIdx"): s for s in plain_llm_scores}
                other_by_idx = {s.get("QuestionIdx"): s for s in other_scores}
                
                # Trova domande comuni
                common_indices = set(plain_llm_by_idx.keys()) & set(other_by_idx.keys())
                
                if common_indices:
                    comparison_stats = {
                        "total_comparisons": len(common_indices),
                        "plain_llm_wins": 0,
                        "other_agent_wins": 0,
                        "ties": 0,
                        "criterion_analysis": {}
                    }
                    
                    for criterion in criteria:
                        criterion_wins = {"plain_llm": 0, "other": 0, "tie": 0}
                        
                        for idx in common_indices:
                            plain_score = plain_llm_by_idx[idx].get(criterion, 0)
                            other_score = other_by_idx[idx].get(criterion, 0)
                            
                            if plain_score > other_score:
                                criterion_wins["plain_llm"] += 1
                            elif other_score > plain_score:
                                criterion_wins["other"] += 1
                            else:
                                criterion_wins["tie"] += 1
                        
                        comparison_stats["criterion_analysis"][criterion] = criterion_wins
                    
                    # Calcola vincite totali basate su average
                    for idx in common_indices:
                        plain_avg = plain_llm_by_idx[idx].get("average", 0)
                        other_avg = other_by_idx[idx].get("average", 0)
                        
                        if plain_avg > other_avg:
                            comparison_stats["plain_llm_wins"] += 1
                        elif other_avg > plain_avg:
                            comparison_stats["other_agent_wins"] += 1
                        else:
                            comparison_stats["ties"] += 1
                    
                    pairwise_comparisons[f"Plain-LLM_vs_{other_agent}"] = comparison_stats
        
        return {
            "total_agents_evaluated": len(agent_analysis),
            "total_scores": len(all_scores),
            "agent_performance": agent_analysis,
            "pairwise_comparisons": pairwise_comparisons,
            "generator_model": generator_model,
            "evaluator_model": evaluation_model
        }
    
    def _extract_pairwise_scores_json(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Estrae i punteggi JSON dalla risposta del modello di valutazione pairwise.
        
        Args:
            text: Testo della risposta contenente JSON
        
        Returns:
            Dizionario con i punteggi per entrambe le risposte, o None se non trovato
        """
        import re
        import json
        
        # Cerca il primo blocco JSON nella risposta
        match = re.search(r"\{.*\}", text, re.DOTALL)
        
        if not match:
            logger.warning("Nessun JSON trovato nella risposta di valutazione pairwise")
            return None
        
        json_text = match.group(0)
        
        try:
            evaluation_data = json.loads(json_text)
            
            # Valida la struttura della valutazione pairwise
            if "response_a" not in evaluation_data or "response_b" not in evaluation_data:
                logger.warning("Struttura JSON non valida: mancano response_a o response_b")
                return None
            
            # Valida entrambe le risposte
            for response_key in ["response_a", "response_b"]:
                response_scores = evaluation_data[response_key]
                
                if not isinstance(response_scores, dict):
                    logger.warning(f"Formato non valido per {response_key}")
                    return None
                
                # Verifica che abbia i criteri richiesti (usa i criteri correnti del metrics)
                required_criteria = self.metrics.criteria  # Usa i criteri dal metrics
                for criterion in required_criteria:
                    if criterion not in response_scores:
                        logger.warning(f"Criterio mancante per {response_key}: {criterion}")
                        return None
                    
                    score = response_scores[criterion]
                    min_score, max_score = self.metrics.scoring_range
                    if not isinstance(score, (int, float)) or not (min_score <= score <= max_score):
                        logger.warning(f"Punteggio non valido per {response_key}.{criterion}: {score} (range: {min_score}-{max_score})")
                        return None
                
                # Verifica/calcola la media usando il metodo del metrics
                if "average" not in response_scores:
                    response_scores["average"] = self.metrics.calculate_average(response_scores)
            
            return evaluation_data
            
        except json.JSONDecodeError as e:
            logger.error(f"Errore nel parsing JSON pairwise scores: {e}")
            logger.debug(f"JSON problematico: {json_text}")
            return None

    def _save_pairwise_scores(self, scores: Dict[str, Any], output_path: Path):
        """
        Salva i punteggi pairwise usando il metodo del metrics.
        
        Args:
            scores: Dizionario con i punteggi
            output_path: Path del file di output
        """
        try:
            # Usa il metodo export_scores del metrics per consistenza (passa Path object)
            self.metrics.export_scores([scores], output_path)
        except Exception as e:
            logger.error(f"Errore salvataggio score pairwise: {e}")
            # Fallback: salva direttamente
            import csv
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                if scores:
                    writer = csv.DictWriter(f, fieldnames=scores.keys())
                    writer.writeheader()
                    writer.writerow(scores)

