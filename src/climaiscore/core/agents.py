"""
Agent classes for climate evaluation.
"""

import os
import json
import sys
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Callable, List
from abc import ABC, abstractmethod
import logging

from ..utils.config import AgentConfig, ModelConfig

logger = logging.getLogger(__name__)

class BaseAgent(ABC):
    """Base class for all evaluation agents."""
    
    def __init__(self, config: AgentConfig):
        """
        Initialize the agent.
        
        Args:
            config: Agent configuration
        """
        self.config = config
        self.name = config.name
        self.agent_type = config.type
        self.model_config = config.model_config
        self.custom_params = config.custom_params
        self.last_token_usage = None
    
    @abstractmethod
    def generate_response(self, lat: float, lon: float, question: str, idx: int) -> str:
        """
        Generate response for the specified question.
        
        Args:
            lat: Latitude
            lon: Longitude  
            question: Question to answer
            idx: Question index
        
        Returns:
            Generated response
        """
        pass
    
    def get_last_token_usage(self) -> Optional[Dict[str, int]]:
        """
        Get token usage information from last call.
        
        Returns:
            Dictionary with token usage or None
        """
        return self.last_token_usage

    def prepare_context(self, lat: float, lon: float, question: str) -> str:
        """
        Prepare context for response generation with standardized formatting instructions.
        
        Args:
            lat: Latitude
            lon: Longitude
            question: Question
        
        Returns:
            Prepared context with formatting template
        """
#         formatting_template = """
# ──────────────── RESPONSE FORMAT REQUIREMENTS ────────────────
# You must format your response using EXACTLY this Markdown structure:

# ### Question  
# {question}

# ### Short answer (1-line)  
# <Provide a direct, concise answer>

# ### Executive summary (≤ 120 words)  
# <Concise overview that directly answers the question, highlights key drivers, and mentions the main opportunities or risks>

# ### Evidence & sources *(supports credibility)*  
# | # | Statement | Evidence supporting the statement | Source | Type | 
# |---|-----------|-----------------------------------|--------|------|
# | 1 | <key claim from your analysis> | <exact data, number, or citation> | <dataset/paper/url or "N/A"> | <numeric / citation / text> |
# | 2 | <second claim if applicable> | <supporting evidence> | <source or "N/A"> | <type> |
# *Add/delete rows as needed; if no evidence available, use single row with "N/A"*

# ### Key uncertainties & assumptions  
# - Scenario / model range: <describe or "N/A">  
# - Data limitations: <explain or "N/A">  
# - Confidence statements: <your confidence level or "N/A">

# ### Recommendations *(supports actionability)*  
# 1. <concrete, feasible action step>  
# 2. <second action if applicable>  

# *If no specific recommendations, write "N/A"*

# ### Accessibility notes  
# - <brief explanation of any technical terms used>  
# - <second explanation if needed>  

# *If no technical terms used, write "N/A"*

# IMPORTANT RULES:
# - Use ONLY the information you can access through your tools and knowledge
# - Do NOT invent data, citations, or sources
# - If information is missing for any section, write "N/A"
# - Keep technical language simple or explain it in accessibility notes
# - Provide specific, actionable recommendations when possible

# ────────────────────────────────────────────────────────────

# QUESTION: {question}
# LOCATION: Latitude {lat}, Longitude {lon}

# Please provide your analysis following the exact format above.
# """
        formatting_template = """
──────────────── PROMPT PER GENERAZIONE RISPOSTE ────────────────

You ha been asked to answer the following question:\n
{question}\n

The question is related to a specific location with coordinates:
Latitude: {lat}, Longitude: {lon}\n

You must format your response using EXACTLY this Markdown structure:

---

### Executive summary
<Concise answer to the question>  

**Key relevance points**:  
- <How the answer relates directly to the question>  
- <Why this information matters for the ecosystem / decision context>

---

### Credibility  
**Evidence table**:  
| # | Claim | Evidence | Source |
|---|-------|----------|--------|
| 1 | <Key statement> | <Data/citation> | <Source> |
| 2 | <Additional claim> | <Data/citation> | <Source> |
| 3 | <Further claim if needed> | <Data/citation> | <Source> |
...
*Add rows as needed; if no evidence, use "N/A"*

**Source quality**:  
- Mention if the sources used are peer-reviewed, model-based, expert-reviewed, or otherwise.  
- Avoid speculation or unsupported claims.

---

### Uncertainty  
<Write a paragraph discussing the uncertainty of the analysis, basing on the sources used.>

---

### Actionability  
**Recommendations**:  
1. <Concrete action tailored to this situation>  
2. <Optional second action>  

---

### RULES:
- Each section must be clearly separated.
- Use plain, non-technical language where possible.
- Do NOT invent data, statistics, or citations.
- If data is unavailable, explicitly write `"N/A"` in the relevant field.
- You MUST use Markdown formatting exactly as shown.
- Be sure to cite sources in a way that is understandable by final users.
 
"""

        return formatting_template.format(
            question=question,
            lat=lat,
            lon=lon
        )


class PlainLLMAgent(BaseAgent):
    """Agent using a simple LLM without additional tools."""
    
    def __init__(self, config: AgentConfig, llm_instance=None):
        super().__init__(config)
        self.llm = llm_instance
    
    def generate_response(self, lat: float, lon: float, question: str, idx: int) -> str:
        """Generate response using simple LLM."""
        if self.llm is None:
            raise ValueError("LLM not initialized for PlainLLMAgent")
        
        context = self.prepare_context(lat, lon, question)
        
        try:
            self.last_token_usage = None
            
            response = self.llm.invoke(context)
            response_text = response.content if hasattr(response, 'content') else str(response)
            
            from ..utils import extract_token_usage_from_response
            self.last_token_usage = extract_token_usage_from_response(response)
            
            if self.last_token_usage:
                logger.debug(f"Token usage PlainLLM (idx {idx}): {self.last_token_usage}")
            
            return response_text
            
        except Exception as e:
            logger.error(f"Error generating PlainLLM response (idx {idx}): {e}")
            raise


class XCLIMAIAgent(BaseAgent):
    """Agent using XCLIM-AI for climate responses."""
    
    def __init__(self, config: AgentConfig, xclim_function: Optional[Callable] = None):
        super().__init__(config)
        self.xclim_function = xclim_function
        
        if self.xclim_function is None:
            logger.warning("XCLIM-AI function not provided - agent will not work")
        else:
            logger.info("XCLIM-AI agent initialized with provided function")
    
    def generate_response(self, lat: float, lon: float, question: str, idx: int) -> str:
        """Generate response using XCLIM-AI with formatting instructions."""
        if self.xclim_function is None:
            error_msg = "XCLIM-AI function not initialized"
            logger.error(error_msg)
            return f"ERROR: {error_msg}"
        
        # Aggiungi istruzioni di formattazione alla query
        formatting_instructions = self.prepare_context(lat, lon, question)
        
        self.last_token_usage = None
        
        model_name = self.model_config.name if self.model_config else "default"
        output_dir = Path('./outputs/xclimai_resp') / model_name / f"response_{idx}"
        output_dir = output_dir.resolve()
        
        logger.info(f"XCLIM-AI Agent - Generating response {idx}")
        
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Initialize token tracker
            from .token_tracker import TokenTracker
            tracker = TokenTracker()
            
            params = {
                'lat': lat,
                'lon': lon,
                'query': formatting_instructions,  # Usa le istruzioni formattate
                'model_name': self.model_config.model_id if self.model_config else "default",
                'k': self.custom_params.get('k', 2),
                'max_iters': self.custom_params.get('max_iters', 5),
                'llm_summary': self.custom_params.get('llm_summary', False),
                'verbose': self.custom_params.get('verbose', True),
                'output_dir': output_dir,
                'start_date': self.custom_params.get('start_date', "1950-01-01"),
                'end_date': self.custom_params.get('end_date', "2050-12-31")
            }
            
            # Execute with token tracking
            from ..utils import patch_llm_for_token_tracking
            
            cleanup_fn = patch_llm_for_token_tracking(tracker)
            
            try:
                with tracker.track_session():
                    response = self.xclim_function(**params)
            finally:
                cleanup_fn()
            
            self.last_token_usage = tracker.get_aggregated_usage()
            
            if response is None:
                logger.warning("XCLIM-AI returned None")
                return "ERROR: XCLIM-AI returned empty response"
            
            response_str = str(response)
            logger.info(f"XCLIM-AI Agent - Response generated (length: {len(response_str)})")

            
            return response_str
            
        except Exception as e:
            error_msg = f"Error generating XCLIM-AI response: {e}"
            logger.error(error_msg)
            return f"ERROR: {error_msg}"


class ClimsightAgent(BaseAgent):
    """Agent integrating the Climsight system."""
    
    def __init__(self, config: AgentConfig, climsight_config_path=None, xclim_ai_path=None):
        super().__init__(config)
        
        # Configuration paths from custom params or defaults
        self.climsight_config_path = climsight_config_path or self.custom_params.get(
            'climsight_config_path', 
            './climsight/config.yml'
        )

        self.climsight_src_path = Path(self.custom_params.get(
            'climsight_src_path',
            './climsight/src/climsight'
        ))
        
        self.climsight_root = Path(self.custom_params.get(
            'climsight_root',
            './climsight'
        ))
        
        self.xclim_ai_path = xclim_ai_path or self.custom_params.get(
            'xclim_ai_path',
            './xclim-AI/src'
        )
        
        self.rag_activated = self.custom_params.get('rag_activated', True)
        self.verbose = self.custom_params.get('verbose', False)
        
        self._setup_paths()
        self._load_climsight_config()
    
    def _setup_paths(self):
        """Configure necessary paths for Climsight and xclim-AI."""
        # Check xclim-AI path
        xclim_ai_path = Path(self.xclim_ai_path)
        if xclim_ai_path.exists():
            if str(xclim_ai_path) not in sys.path:
                sys.path.insert(0, str(xclim_ai_path))
            self.xclim_available = True
            logger.info(f"xclim-AI path found: {xclim_ai_path}")
        else:
            logger.warning(f"xclim-AI path not found: {xclim_ai_path}")
            self.xclim_available = False
        
        # Check Climsight path
        if self.climsight_src_path.exists():
            if str(self.climsight_src_path) not in sys.path:
                sys.path.insert(0, str(self.climsight_src_path))
            self.climsight_available = True
            logger.info(f"Climsight path found: {self.climsight_src_path}")
        else:
            logger.warning(f"Climsight path not found: {self.climsight_src_path}")
            self.climsight_available = False
    
    def _load_climsight_config(self):
        """Load Climsight configuration."""
        config_path = Path(self.climsight_config_path)
        if not config_path.exists():
            logger.error(f"Climsight config file not found: {config_path}")
            self.climsight_config = None
            return
        
        try:
            with config_path.open("r", encoding="utf-8") as f:
                self.climsight_config = yaml.safe_load(f)
            logger.info(f"Climsight configuration loaded from: {config_path}")
            
            self._override_model_config()
            
        except ImportError:
            logger.error("PyYAML not installed - install with: pip install pyyaml")
            self.climsight_config = None
        except Exception as e:
            logger.error(f"Error loading Climsight config: {e}")
            self.climsight_config = None
    
    def _override_model_config(self):
        """Override LLM model configurations in Climsight config."""
        if self.climsight_config is None or self.model_config is None:
            logger.warning("Cannot override model_config: climsight_config or model_config is None")
            return
        
        model_keys = [
            'model_name',
            'model_name_rag', 
            'model_name_tools',
            'model_name_combine_agent',
            'model_name_agents'
        ]
        
        for key in model_keys:
            if key in self.climsight_config:
                self.climsight_config[key] = self.model_config.model_id
        
        logger.info(f"Model configurations overridden with: {self.model_config.model_id}")
    
    def _create_temp_config_file(self) -> Path:
        """
        Create temporary configuration file with model overrides.
        
        Returns:
            Path to the created temporary file
        """
        if self.climsight_config is None:
            raise RuntimeError("Climsight configuration not loaded")
        
        import tempfile
        import yaml
        
        # Create temporary file
        temp_config = tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.yml',
            prefix='climsight_temp_',
            delete=False,
            encoding='utf-8'
        )
        
        try:
            # Write modified configuration
            yaml.dump(self.climsight_config, temp_config, default_flow_style=False, allow_unicode=True)
            temp_config.flush()
            temp_path = Path(temp_config.name)
            
            logger.debug(f"Temporary config file created: {temp_path}")
            return temp_path
            
        finally:
            temp_config.close()

    def generate_response(self, lat: float, lon: float, question: str, idx: int) -> str:
        """Generate response using Climsight system."""
        logger.info(f"Climsight Agent - Generating response for question {idx}")
        
        if not self.climsight_available:
            return "ERROR: Climsight system not available - check paths"
        
        if not self.climsight_config:
            return "ERROR: Climsight configuration not loaded"
        
        self.last_token_usage = None
        
        try:
            from .token_tracker import TokenTracker
            tracker = TokenTracker()
            
            from ..utils import patch_llm_for_token_tracking
            cleanup_fn = patch_llm_for_token_tracking(tracker)
            
            try:
                with tracker.track_session():
                    response = self._run_climsight_batch(question, lat, lon)
            finally:
                cleanup_fn()
            
            self.last_token_usage = tracker.get_aggregated_usage()
            
            # Add robust response validation
            if response is None:
                logger.warning(f"Climsight returned None for question {idx}")
                return "ERROR: Climsight returned no response"
            
            # Ensure response is a string
            response_str = str(response) if response is not None else ""
            
            if len(response_str.strip()) == 0:
                logger.warning(f"Climsight returned empty response for question {idx}")
                return "ERROR: Climsight returned empty response"
            
            logger.info(f"Climsight Agent - Response generated for question {idx} (length: {len(response_str)})")
            
            return response_str
            
        except Exception as e:
            logger.error(f"Error generating Climsight response for question {idx}: {e}")
            logger.exception("Full stack trace:")
            return f"ERROR: Failed to generate Climsight response - {str(e)}"

    def _run_climsight_batch(self, question: str, lat: float, lon: float) -> str:
        """Execute Climsight system for a single question with formatting."""
        
        # Prepara la domanda con istruzioni di formattazione
        formatted_question = self.prepare_context(lat, lon, question)
        
        if not self.climsight_available:
            raise RuntimeError("Climsight system not available - check paths")
        
        if not self.climsight_config:
            raise RuntimeError("Climsight configuration not loaded")
        
        # Save current directory
        original_cwd = os.getcwd()
        temp_config_path = None
        
        try:
            # Change to Climsight directory to resolve relative paths
            if self.climsight_root.exists():
                os.chdir(self.climsight_root)
                logger.debug(f"Changed working directory to: {self.climsight_root}")
            else:
                logger.warning(f"Climsight root directory not found: {self.climsight_root}")
                # Try fallback path
                climsight_root_fallback = self.climsight_src_path.parent.parent
                if climsight_root_fallback.exists():
                    os.chdir(climsight_root_fallback)
                    logger.debug(f"Using fallback path: {climsight_root_fallback}")
                else:
                    logger.error("Cannot find Climsight root directory")
            
            # Create temporary config file with modifications
            temp_config_path = self._create_temp_config_file()
            
            # Dynamic import of Climsight function
            try:
                from terminal_interface import run_terminal
            except ImportError as e:
                logger.error(f"Cannot import terminal_interface: {e}")
                raise RuntimeError(f"Cannot import Climsight terminal_interface: {e}")
            
            # API key validation
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY missing for Climsight")
            
            # Load temporary configuration
            with temp_config_path.open("r", encoding="utf-8") as f:
                temp_config = yaml.safe_load(f)
            
            logger.debug(f"Executing Climsight with: lat={lat}, lon={lon}, question={formatted_question[:50]}...")
            
            # Execute Climsight with modified configuration
            result = run_terminal(
                temp_config,  # Use configuration with overridden model
                skip_llm_call=False,
                lon=lon,
                lat=lat,
                user_message=formatted_question,  # Usa la domanda formattata
                show_add_info="n",
                verbose=self.verbose,
                rag_activated=self.rag_activated,
            )
            
            # Handle different return formats
            if isinstance(result, tuple):
                output = result[0] if len(result) > 0 else None
            else:
                output = result
            
            # Validate output
            if output is None:
                logger.warning("Climsight returned None output")
                return "ERROR: Climsight generated no output"
            
            # Convert to string and validate
            output_str = str(output)
            if len(output_str.strip()) == 0:
                logger.warning("Climsight returned empty string")
                return "ERROR: Climsight generated empty output"
            
            logger.debug(f"Climsight successful execution, output length: {len(output_str)}")
            return output_str
            
        except Exception as e:
            logger.error(f"Error in Climsight execution: {e}")
            logger.exception("Full Climsight execution error:")
            raise RuntimeError(f"Error during Climsight execution: {e}")
        
        finally:
            # Always restore original directory
            os.chdir(original_cwd)
            logger.debug(f"Restored working directory to: {original_cwd}")
            
            # Remove temporary file
            if temp_config_path and temp_config_path.exists():
                try:
                    temp_config_path.unlink()
                    logger.debug(f"Removed temporary config file: {temp_config_path}")
                except Exception as e:
                    logger.warning(f"Cannot remove temporary file {temp_config_path}: {e}")


# Additional agent classes...
class AgentManager:
    """Manager for all evaluation agents."""
    
    def __init__(self):
        self.agents: Dict[str, BaseAgent] = {}
        self.agent_types = {
            "plain-llm": PlainLLMAgent,
            "xclim-ai": XCLIMAIAgent,
            "climsight": ClimsightAgent,
        }
    
    def register_agent(self, agent: BaseAgent, name: str = None):
        """Register an agent in the manager."""
        agent_name = name if name is not None else agent.name
        self.agents[agent_name] = agent
        logger.info(f"Agent registered: {agent_name} (type: {agent.agent_type})")
    
    def create_agent(self, config: AgentConfig, **kwargs) -> BaseAgent:
        """Create an agent based on configuration."""
        if config.type not in self.agent_types:
            raise ValueError(f"Unsupported agent type: {config.type}")
        
        agent_class = self.agent_types[config.type]
        
        if config.type == "plain-llm":
            agent = agent_class(config, llm_instance=kwargs.get('llm_instance'))
        elif config.type == "xclim-ai":
            agent = agent_class(config, xclim_function=kwargs.get('xclim_function'))
        elif config.type == "climsight":
            agent = agent_class(
                config,
                climsight_config_path=kwargs.get('climsight_config_path'),
                xclim_ai_path=kwargs.get('xclim_ai_path')
            )
        else:
            agent = agent_class(config)
        
        return agent
    
    def register_agents_from_configs(self, configs: list, **kwargs):
        """
        Registra multipli agenti da configurazioni.
        
        Args:
            configs: Lista di configurazioni agenti
            **kwargs: Parametri aggiuntivi per la creazione degli agenti
        """
        for config in configs:
            if config.enabled:
                try:
                    agent = self.create_agent(config, **kwargs)
                    self.register_agent(agent)
                except Exception as e:
                    logger.error(f"Errore nella creazione agente {config.name}: {e}")
    
    def get_agent(self, name: str) -> Optional[BaseAgent]:
        """
        Restituisce un agente per nome.
        
        Args:
            name: Nome dell'agente
        
        Returns:
            Istanza dell'agente o None se non trovato
        """
        return self.agents.get(name)
    
    def list_agents(self) -> List[str]:
        """List all registered agent names."""
        return list(self.agents.keys())
    
    def generate_response(self, agent_name: str, lat: float, lon: float, question: str, idx: int) -> str:
        """
        Genera una risposta usando un agente specifico.
        
        Args:
            agent_name: Nome dell'agente da usare
            lat: Latitudine
            lon: Longitudine
            question: Domanda
            idx: Indice della domanda
        
        Returns:
            Risposta generata
        
        Raises:
            ValueError: Se l'agente non è trovato
        """
        agent = self.get_agent(agent_name)
        
        if agent is None:
            raise ValueError(f"Agente non trovato: {agent_name}")
        
        return agent.generate_response(lat, lon, question, idx)
    
    def save_response(self, agent_name: str, response_data: Dict[str, Any], output_path: Path):
        """
        Salva una risposta su file.
        
        Args:
            agent_name: Nome dell'agente
            response_data: Dati della risposta
            output_path: Path del file di output
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Aggiungi informazioni sull'agente
        response_data["Agent"] = agent_name
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(response_data, f, ensure_ascii=False, indent=2)
        
        logger.debug(f"Risposta salvata: {output_path}")
    
    def load_response(self, response_path: Path) -> Optional[Dict[str, Any]]:
        """
        Load a response from file.
        
        Args:
            response_path: Path to the response file
        
        Returns:
            Response data or None if not found
        """
        if not response_path.exists():
            return None
        
        try:
            with open(response_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading response from {response_path}: {e}")
            return None

    def _override_model_config(self):
        """Override LLM model configurations in Climsight config."""
        if self.climsight_config is None or self.model_config is None:
            logger.warning("Cannot override model_config: climsight_config or model_config is None")
            return
        
        model_keys = [
            'model_name',
            'model_name_rag', 
            'model_name_tools',
            'model_name_combine_agent',
            'model_name_agents'
        ]
        
        original_values = {}
        for key in model_keys:
            if key in self.climsight_config:
                original_values[key] = self.climsight_config[key]
                self.climsight_config[key] = self.model_config.model_id
                logger.debug(f"Sovrascritto {key}: {original_values[key]} -> {self.model_config.model_id}")
        
        logger.info(f"Configurazioni modello sovrascritte con: {self.model_config.model_id}")
        self._original_model_values = original_values
        
        logger.info(f"Configurazioni modello sovrascritte con: {self.model_config.model_id}")
        self._original_model_values = original_values
    
    def _create_temp_config_file(self) -> Path:
        """
        Crea un file di configurazione temporaneo con le modifiche.
        
        Returns:
            Path del file temporaneo creato
        """
        if self.climsight_config is None:
            raise RuntimeError("Configurazione Climsight non caricata")
        
        import tempfile
        import yaml
        
        # Crea file temporaneo
        temp_config = tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.yml',
            prefix='climsight_temp_',
            delete=False,
            encoding='utf-8'
        )
        
        try:
            # Scrivi la configurazione modificata
            yaml.dump(self.climsight_config, temp_config, default_flow_style=False, allow_unicode=True)
            temp_config.flush()
            temp_path = Path(temp_config.name)
            
            logger.debug(f"File config temporaneo creato: {temp_path}")
            return temp_path
            
        finally:
            temp_config.close()
    
    def _run_climsight_batch(self, question: str, lat: float, lon: float) -> str:
        """
        Esegue il sistema Climsight per una singola domanda.
        
        Args:
            question: Domanda da elaborare
            lat: Latitudine
            lon: Longitudine
        
        Returns:
            Risposta generata da Climsight
        """
        
        # Prepara la domanda con istruzioni di formattazione
        formatted_question = self.prepare_context(lat, lon, question)
        
        if not self.climsight_available:
            raise RuntimeError("Sistema Climsight non disponibile - controllare i path")
        
        if not self.climsight_config:
            raise RuntimeError("Configurazione Climsight non caricata")
        
        # Salva la directory corrente
        original_cwd = os.getcwd()
        temp_config_path = None
        
        try:
            # Cambia nella directory di Climsight per risolvere i path relativi
            if self.climsight_root.exists():
                os.chdir(self.climsight_root)
                logger.debug(f"Cambiata working directory a: {self.climsight_root}")
            else:
                logger.warning(f"Directory root Climsight non trovata: {self.climsight_root}")
                # Prova con il path derivato da src
                climsight_root_fallback = self.climsight_src_path.parent.parent
                if climsight_root_fallback.exists():
                    os.chdir(climsight_root_fallback)
                    logger.debug(f"Usato path fallback: {climsight_root_fallback}")
                else:
                    logger.error("Impossibile trovare la directory root di Climsight")
            
            # Crea file di configurazione temporaneo con le modifiche
            temp_config_path = self._create_temp_config_file()
            
            # Import dinamico della funzione Climsight
            from terminal_interface import run_terminal
            
            # API key
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY mancante per Climsight")
            
            # Carica la configurazione temporanea
            import yaml
            with temp_config_path.open("r", encoding="utf-8") as f:
                temp_config = yaml.safe_load(f)
            
            # Esegui Climsight con la configurazione modificata
            output, *_tail = run_terminal(
                temp_config,  # Usa la configurazione con il modello sovrascritto
                skip_llm_call=False,
                lon=lon,
                lat=lat,
                user_message=formatted_question,  # Usa la domanda formattata
                show_add_info="n",
                verbose=self.verbose,
                rag_activated=self.rag_activated,
            )
            
            # output dovrebbe essere la risposta generata
            if output is None:
                logger.warning("Climsight ha restituito output None")
                return "Errore: Climsight non ha generato una risposta valida"
            
            return str(output)
            
        except ImportError as e:
            logger.error(f"Errore import Climsight: {e}")
            raise RuntimeError(f"Impossibile importare terminal_interface: {e}")
        
        except Exception as e:
            logger.error(f"Errore esecuzione Climsight: {e}")
            raise RuntimeError(f"Errore durante l'esecuzione di Climsight: {e}")
        
        finally:
            # Ripristina sempre la directory originale
            os.chdir(original_cwd)
            logger.debug(f"Ripristinata working directory a: {original_cwd}")
            
            # Rimuovi il file temporaneo
            if temp_config_path and temp_config_path.exists():
                try:
                    temp_config_path.unlink()
                    logger.debug(f"File config temporaneo rimosso: {temp_config_path}")
                except Exception as e:
                    logger.warning(f"Impossibile rimuovere file temporaneo {temp_config_path}: {e}")

    def generate_response(self, lat: float, lon: float, question: str, idx: int) -> str:
        """Genera risposta usando il sistema Climsight."""
        
        logger.info(f"Climsight Agent - Generazione risposta per domanda {idx}")
        logger.debug(f"Posizione: ({lat}, {lon})")
        logger.debug(f"Domanda: {question[:100]}...")
        
        # Reset token usage
        self.last_token_usage = None
        
        try:
            # Inizializza tracker per i token
            from .token_tracker import TokenTracker
            tracker = TokenTracker()
            
            # Esegui con token tracking
            from ..utils import patch_llm_for_token_tracking
            
            cleanup_fn = patch_llm_for_token_tracking(tracker)
            
            try:
                with tracker.track_session():
                    response = self._run_climsight_batch(question, lat, lon)
            finally:
                cleanup_fn()
            
            # Salva i token aggregati
            self.last_token_usage = tracker.get_aggregated_usage()
            
            logger.info(f"Climsight Agent - Risposta generata per domanda {idx} (lunghezza: {len(response)})")
            logger.info(f"Climsight Token usage: {self.last_token_usage}")
            
            return response
            
        except Exception as e:
            logger.error(f"Errore generazione risposta Climsight per domanda {idx}: {e}")
            # Rilancia l'errore per il debugging
            raise


class ClimsightXclimAgent(ClimsightAgent):
    """Agente Climsight con configurazione alternativa per integrazione XCLIM."""
    
    def __init__(self, config: AgentConfig, climsight_config_path=None, xclim_ai_path=None):
        """
        Inizializza l'agente Climsight-XCLIM.
        
        Args:
            config: Configurazione dell'agente ClimAIScore
            climsight_config_path: Path al config.yml alternativo di Climsight
            xclim_ai_path: Path al progetto xclim-AI
        """
        # Usa un file di configurazione diverso se non specificato
        if climsight_config_path is None and 'climsight_config_path' not in config.custom_params:
            # Default per climsight-xclim: usa config alternativo
            config.custom_params['climsight_config_path'] = config.custom_params.get(
                'climsight_xclim_config_path',
                '/Users/jacopograssi/climsight/config_xclim.yml'
            )
        
        # Log per debug - verifica il modello prima di chiamare il padre
        model_info = f"'{config.model_config.model_id}'" if config.model_config else "None"
        logger.info(f"ClimsightXclimAgent inizializzazione con modello: {model_info}")
        
        # Chiama il costruttore della classe padre (che chiamerà _override_model_config)
        super().__init__(config, climsight_config_path, xclim_ai_path)
        
        # Verifica che la sovrascrittura sia avvenuta
        if self.climsight_config and self.model_config:
            logger.info(f"ClimsightXclimAgent - Modelli nel config finale:")
            for key in ['model_name', 'model_name_rag', 'model_name_tools', 'model_name_combine_agent', 'model_name_agents']:
                if key in self.climsight_config:
                    logger.debug(f"  {key}: {self.climsight_config[key]}")

    def generate_response(self, lat: float, lon: float, question: str, idx: int) -> str:
        """Genera risposta usando il sistema Climsight con config XCLIM."""
        
        logger.info(f"Climsight-XCLIM Agent - Generazione risposta per domanda {idx}")
        logger.debug(f"Posizione: ({lat}, {lon})")
        logger.debug(f"Config utilizzata: {self.climsight_config_path}")
        
        # Reset token usage
        self.last_token_usage = None
        
        try:
            # Inizializza tracker per i token
            from .token_tracker import TokenTracker
            tracker = TokenTracker()
            
            # Esegui con token tracking
            from ..utils import patch_llm_for_token_tracking
            
            cleanup_fn = patch_llm_for_token_tracking(tracker)
            
            try:
                with tracker.track_session():
                    response = self._run_climsight_batch(question, lat, lon)
            finally:
                cleanup_fn()
            
            # Salva i token aggregati
            self.last_token_usage = tracker.get_aggregated_usage()
            
            logger.info(f"Climsight-XCLIM Agent - Risposta generata per domanda {idx} (lunghezza: {len(response)})")
            logger.info(f"Climsight-XCLIM Token usage: {self.last_token_usage}")
            
            return response
            
        except Exception as e:
            logger.error(f"Errore generazione risposta Climsight-XCLIM per domanda {idx}: {e}")
            return f"Errore nell'elaborazione della domanda con Climsight-XCLIM: {str(e)}"
    
    def __str__(self):
        return f"ClimsightXclimAgent(name={self.name}, config={self.climsight_config_path}, rag_activated={self.rag_activated})"


class ClimSightAgent(BaseAgent):
    """Agente per ClimSight (placeholder per compatibilità)."""
    
    def generate_response(self, lat: float, lon: float, question: str, idx: int) -> str:
        """Placeholder per ClimSight."""
        logger.warning("ClimSight agent placeholder - usare ClimsightAgent invece")
        return "ClimSight agent placeholder - usare ClimsightAgent"


class XCLIMClimsightAgent(BaseAgent):
    """Agente combinato XCLIM + Climsight."""
    
    def generate_response(self, lat: float, lon: float, question: str, idx: int) -> str:
        """Placeholder per XCLIM-Climsight."""
        logger.warning("XCLIM-Climsight agent non ancora implementato")
        return "XCLIM-Climsight agent non disponibile"


class AgentManager:
    """Classe per la gestione di tutti gli agenti."""
    
    def __init__(self):
        """Inizializza il manager degli agenti."""
        self.agents: Dict[str, BaseAgent] = {}
        self.agent_types = {
            "plain-llm": PlainLLMAgent,
            "xclim-ai": XCLIMAIAgent,
            "climsight": ClimsightAgent,  # Agente Climsight standard
            "climsight-xclim": ClimsightXclimAgent,  # Agente Climsight con config XCLIM
            "climsight-legacy": ClimSightAgent,  # Vecchio placeholder per compatibilità
            "xclim-climsight": XCLIMClimsightAgent
        }
    
    def register_agent(self, agent: BaseAgent, name: str = None):
        """
        Registra un agente nel manager.
        
        Args:
            agent: Agente da registrare
            name: Nome personalizzato per l'agente (opzionale, default: agent.name)
        """
        agent_name = name if name is not None else agent.name
        self.agents[agent_name] = agent
        logger.info(f"Agente registrato: {agent_name} (tipo: {agent.agent_type})")
    
    def create_agent(self, config: AgentConfig, **kwargs) -> BaseAgent:
        """
        Crea un agente basato sulla configurazione.
        
        Args:
            config: Configurazione dell'agente
            **kwargs: Parametri aggiuntivi specifici per tipo di agente
        
        Returns:
            Istanza dell'agente creato
        """
        if config.type not in self.agent_types:
            raise ValueError(f"Tipo di agente non supportato: {config.type}")
        
        agent_class = self.agent_types[config.type]
        
        # Parametri specifici per tipo di agente
        if config.type == "plain-llm":
            agent = agent_class(config, llm_instance=kwargs.get('llm_instance'))
        elif config.type == "xclim-ai":
            agent = agent_class(config, xclim_function=kwargs.get('xclim_function'))
        elif config.type == "climsight":
            agent = agent_class(
                config,
                climsight_config_path=kwargs.get('climsight_config_path'),
                xclim_ai_path=kwargs.get('xclim_ai_path')
            )
        elif config.type == "climsight-xclim":
            agent = agent_class(
                config,
                climsight_config_path=kwargs.get('climsight_config_path'),
                xclim_ai_path=kwargs.get('xclim_ai_path')
            )
        else:
            agent = agent_class(config)
        
        return agent
    
    def register_agents_from_configs(self, configs: list, **kwargs):
        """
        Registra multipli agenti da configurazioni.
        
        Args:
            configs: Lista di configurazioni agenti
            **kwargs: Parametri aggiuntivi per la creazione degli agenti
        """
        for config in configs:
            if config.enabled:
                try:
                    agent = self.create_agent(config, **kwargs)
                    self.register_agent(agent)
                except Exception as e:
                    logger.error(f"Errore nella creazione agente {config.name}: {e}")
    
    def get_agent(self, name: str) -> Optional[BaseAgent]:
        """
        Restituisce un agente per nome.
        
        Args:
            name: Nome dell'agente
        
        Returns:
            Istanza dell'agente o None se non trovato
        """
        return self.agents.get(name)
    
    def list_agents(self) -> Dict[str, str]:
        """
        Lista tutti gli agenti registrati.
        
        Returns:
            Dizionario con nome -> tipo agente
        """
        return {name: agent.agent_type for name, agent in self.agents.items()}
    
    def generate_response(self, agent_name: str, lat: float, lon: float, question: str, idx: int) -> str:
        """
        Genera una risposta usando un agente specifico.
        
        Args:
            agent_name: Nome dell'agente da usare
            lat: Latitudine
            lon: Longitudine
            question: Domanda
            idx: Indice della domanda
        
        Returns:
            Risposta generata
        
        Raises:
            ValueError: Se l'agente non è trovato
        """
        agent = self.get_agent(agent_name)
        
        if agent is None:
            raise ValueError(f"Agente non trovato: {agent_name}")
        
        return agent.generate_response(lat, lon, question, idx)
    
    def save_response(self, agent_name: str, response_data: Dict[str, Any], output_path: Path):
        """
        Salva una risposta su file.
        
        Args:
            agent_name: Nome dell'agente
            response_data: Dati della risposta
            output_path: Path del file di output
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Aggiungi informazioni sull'agente
        response_data["Agent"] = agent_name
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(response_data, f, ensure_ascii=False, indent=2)
        
        logger.debug(f"Risposta salvata: {output_path}")
    
    def load_response(self, response_path: Path) -> Optional[Dict[str, Any]]:
        """
        Carica una risposta da file.
        
        Args:
            response_path: Path del file di risposta
        
        Returns:
            Dati della risposta o None se non trovata
        """
        if not response_path.exists():
            return None
        
        try:
            with open(response_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Errore nel caricamento risposta da {response_path}: {e}")
            return None
            logger.error(f"Errore nel caricamento risposta da {response_path}: {e}")
            return None
