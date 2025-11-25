"""
ClimAIScore: A comprehensive framework for evaluating AI agents on climate science questions.

This framework provides tools for:
- Evaluating multiple AI agent types (Plain LLM, XCLIM-AI, Climsight)
- Comparing performance across different evaluation criteria
- Tracking token usage and costs
- Generating detailed analysis reports
"""

__version__ = "0.1.0"
__author__ = "Jacopo Grassi"

from .core.generator import ClimateEvaluator
from .core.agents import AgentManager
from .core.metrics import EvaluationMetrics
from .core.pairwise_evaluator import PairwiseEvaluator
from .utils.data_loader import DataLoader
from .utils.config import Config

from .analysis_results import EvidenceTables
from .analysis_results import ScoreLoader 
from .analysis_results import ScoreLoader_expert

__all__ = [
    "ClimateEvaluator",
    "AgentManager", 
    "EvaluationMetrics",
    "PairwiseEvaluator",
    "DataLoader",
    "Config"
]
