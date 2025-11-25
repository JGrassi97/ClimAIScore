"""
Configuration module for the evaluation framework.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, TYPE_CHECKING
from pathlib import Path
import yaml
import json

if TYPE_CHECKING:
    pass


@dataclass
class ModelConfig:
    """Configuration for an LLM model."""
    name: str
    model_id: str
    max_tokens: Optional[int] = None
    additional_params: Dict[str, Any] = field(default_factory=dict)
    provider: Optional[str] = None  # e.g., 'ollama', 'openai', etc.


@dataclass
class AgentConfig:
    """Configuration for an evaluation agent."""
    name: str
    type: str  # "xclim-ai", "plain-llm", "climsight", etc.
    model_config: Optional[ModelConfig] = None
    enabled: bool = True
    custom_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation criteria."""
    criteria_set: str = "climate_services"  # "climate_services" or "vincent_nguyen"
    criteria: List[str] = field(default_factory=lambda: [
        "uncertainty", "tailored_communication", "science_based", 
        "credible", "relevant", "decision_support", "usability", 
        "site_specificity", "transparency"
    ])
    scoring_range: tuple = (1, 10)
    include_average: bool = True


@dataclass
class DataConfig:
    """Configuration for input data."""
    dataset_url: Optional[str] = None
    local_dataset_path: Optional[Path] = None
    sample_indices: List[int] = field(default_factory=lambda: list(range(0, 45, 10)))
    required_columns: List[str] = field(default_factory=lambda: [
        "question", "lat", "lon", "theme", "category"
    ])


@dataclass
class OutputConfig:
    """Configuration for output."""
    base_output_dir: Path = field(default_factory=lambda: Path("./outputs"))
    responses_dir: str = "responses"
    scores_dir: str = "scores"
    reports_dir: str = "reports"
    save_intermediate: bool = True
    output_format: str = "json"
    track_tokens: bool = True


@dataclass
class LangSmithConfig:
    """Configuration for LangSmith tracking."""
    enabled: bool = True
    project_name: str = "ClimAIScore-Evaluation"
    api_key: Optional[str] = None
    endpoint: Optional[str] = None


class Config:
    """Main configuration management class."""
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to YAML/JSON configuration file
        """
        self.generator_models: List[ModelConfig] = []
        self.evaluation_models: List[ModelConfig] = []
        self.agents: List[AgentConfig] = []
        self.evaluation: EvaluationConfig = EvaluationConfig()
        self.data: DataConfig = DataConfig()
        self.output: OutputConfig = OutputConfig()
        self.langsmith: LangSmithConfig = LangSmithConfig()
        
        if config_path and config_path.exists():
            self.load_from_file(config_path)
        else:
            self._set_defaults()
    
    def _set_defaults(self):
        """Set default values."""
        # Default generator models
        default_generators = [
            ModelConfig("gpt-4.1-mini", "gpt-4.1-mini"),
        ]
        self.generator_models = default_generators
        
        # Default evaluation models
        default_evaluators = [
            ModelConfig("o3-mini", "o3-mini"),
        ]
        self.evaluation_models = default_evaluators
        
        # Default agents
        self.agents = []
        for gen_model in self.generator_models:
            self.agents.append(AgentConfig("Plain-LLM", "plain-llm", model_config=gen_model))

    def load_from_file(self, config_path: Path):
        """Load configuration from file."""
        with open(config_path, 'r', encoding='utf-8') as f:
            if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
                data = yaml.safe_load(f)
            else:
                data = json.load(f)
        
        self._parse_config_data(data)
    
    def _parse_config_data(self, data: Dict[str, Any]):
        """Parse configuration data from loaded file."""
        # Parse generator models
        if 'generator_models' in data:
            self.generator_models = [
                ModelConfig(**model_data) for model_data in data['generator_models']
            ]
        
        # Parse evaluation models
        if 'evaluation_models' in data:
            self.evaluation_models = [
                ModelConfig(**model_data) for model_data in data['evaluation_models']
            ]
        
        # Parse agents
        if 'agents' in data:
            self.agents = []
            for agent_data in data['agents']:
                model_config = None
                if 'model_config' in agent_data:
                    model_config = ModelConfig(**agent_data['model_config'])
                
                agent_config = AgentConfig(
                    name=agent_data['name'],
                    type=agent_data['type'],
                    model_config=model_config,
                    enabled=agent_data.get('enabled', True),
                    custom_params=agent_data.get('custom_params', {})
                )
                self.agents.append(agent_config)
        
        # Parse additional configurations
        if 'evaluation' in data:
            eval_data = data['evaluation'].copy()
            
            # Special handling for criteria_set
            if 'criteria_set' in eval_data:
                criteria_set = eval_data['criteria_set']
                
                # Auto-set criteria based on criteria_set
                if criteria_set == 'vincent_nguyen':
                    eval_data.setdefault('criteria', [
                        'context_1a', 'context_1b', 'context_1c', 'context_total',
                        'structure_2a', 'structure_2b', 'structure_2c', 'structure_total',
                        'language_3a', 'language_3b', 'language_3c', 'language_total',
                        'citations_4a', 'citations_4b', 'citations_4c', 'citations_total',
                        'specificity_5a', 'specificity_5b', 'specificity_5c', 'specificity_total',
                        'comprehensiveness_6a', 'comprehensiveness_6b', 'comprehensiveness_6c', 'comprehensiveness_total',
                        'scientific_accuracy_7a', 'scientific_accuracy_7b', 'scientific_accuracy_7c', 'scientific_accuracy_total'
                    ])
                elif criteria_set == 'climate_services':
                    eval_data.setdefault('criteria', [
                        "uncertainty", "tailored_communication", "science_based", 
                        "credible", "relevant", "decision_support", "usability", 
                        "site_specificity", "transparency"
                    ])
            
            self.evaluation = EvaluationConfig(**eval_data)
        
        if 'data' in data:
            data_config = data['data'].copy()
            if 'local_dataset_path' in data_config and data_config['local_dataset_path']:
                data_config['local_dataset_path'] = Path(data_config['local_dataset_path'])
            self.data = DataConfig(**data_config)
        
        if 'output' in data:
            output_config = data['output'].copy()
            if 'base_output_dir' in output_config:
                output_config['base_output_dir'] = Path(output_config['base_output_dir'])
            self.output = OutputConfig(**output_config)
        
        if 'langsmith' in data:
            self.langsmith = LangSmithConfig(**data['langsmith'])
    
    def save_to_file(self, config_path: Path):
        """Save configuration to file."""
        config_data = {
            'generator_models': [
                {
                    'name': model.name,
                    'model_id': model.model_id,
                    'max_tokens': model.max_tokens,
                    'additional_params': model.additional_params,
                    'provider': model.provider
                }
                for model in self.generator_models
            ],
            'evaluation_models': [
                {
                    'name': model.name,
                    'model_id': model.model_id,
                    'max_tokens': model.max_tokens,
                    'additional_params': model.additional_params,
                    'provider': model.provider
                }
                for model in self.evaluation_models
            ],
            'agents': [
                {
                    'name': agent.name,
                    'type': agent.type,
                    'enabled': agent.enabled,
                    'model_config': {
                        'name': agent.model_config.name,
                        'model_id': agent.model_config.model_id,
                        'max_tokens': agent.model_config.max_tokens,
                        'additional_params': agent.model_config.additional_params
                    } if agent.model_config else None,
                    'custom_params': agent.custom_params
                }
                for agent in self.agents
            ],
            'evaluation': {
                'criteria_set': self.evaluation.criteria_set,
                'criteria': self.evaluation.criteria,
                'scoring_range': self.evaluation.scoring_range,
                'include_average': self.evaluation.include_average
            },
            'data': {
                'dataset_url': self.data.dataset_url,
                'local_dataset_path': str(self.data.local_dataset_path) if self.data.local_dataset_path else None,
                'sample_indices': self.data.sample_indices,
                'required_columns': self.data.required_columns
            },
            'output': {
                'base_output_dir': str(self.output.base_output_dir),
                'responses_dir': self.output.responses_dir,
                'scores_dir': self.output.scores_dir,
                'reports_dir': self.output.reports_dir,
                'save_intermediate': self.output.save_intermediate,
                'output_format': self.output.output_format,
                'track_tokens': self.output.track_tokens
            },
            'langsmith': {
                'enabled': self.langsmith.enabled,
                'project_name': self.langsmith.project_name,
                'api_key': self.langsmith.api_key,
                'endpoint': self.langsmith.endpoint
            }
        }
        
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            if config_path.suffix.lower() in ['.yaml', '.yml']:
                yaml.dump(config_data, f, default_flow_style=False, allow_unicode=True)
            else:
                json.dump(config_data, f, ensure_ascii=False, indent=2)
    
    def get_enabled_agents(self) -> List[AgentConfig]:
        """Get list of enabled agents."""
        return [agent for agent in self.agents if agent.enabled]
    
    def validate(self) -> List[str]:
        """
        Validate configuration and return list of issues.
        
        Returns:
            List of validation error messages
        """
        errors = []
        
        # Validate models
        if not self.generator_models:
            errors.append("No generator models configured")
        
        if not self.evaluation_models:
            errors.append("No evaluation models configured")
        
        # Validate agents
        enabled_agents = self.get_enabled_agents()
        if not enabled_agents:
            errors.append("No enabled agents configured")
        
        # Validate paths in agent configs
        for agent in enabled_agents:
            if agent.type == "climsight":
                required_paths = ['climsight_src_path', 'climsight_root']
                for path_key in required_paths:
                    if path_key in agent.custom_params:
                        path = Path(agent.custom_params[path_key])
                        if not path.exists():
                            errors.append(f"Path not found for {agent.name}: {path_key} = {path}")
        
        # Validate evaluation criteria
        if not self.evaluation.criteria:
            errors.append("No evaluation criteria configured")
        
        return errors
        # Validate criteria_set
        valid_criteria_sets = ['climate_services', 'vincent_nguyen']
        if self.evaluation.criteria_set not in valid_criteria_sets:
            errors.append(f"Invalid criteria set: {self.evaluation.criteria_set}. Valid: {valid_criteria_sets}")
        
        return errors
        
        return errors
