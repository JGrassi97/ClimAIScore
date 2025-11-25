"""
Test script for pairwise evaluation functionality.
"""

import os
from pathlib import Path
from climaiscore import ClimateEvaluator, Config
from climaiscore.utils import setup_logging
from langchain_openai import ChatOpenAI

def main():
    # Setup logging
    setup_logging(level="INFO")
    
    # Check API keys
    api_keys_needed = []
    if not os.getenv("OPENAI_API_KEY"):
        api_keys_needed.append("OPENAI_API_KEY")
    if not os.getenv("GEMINI_API_KEY"):
        api_keys_needed.append("GEMINI_API_KEY")
    
    if api_keys_needed:
        print(f"Warning: Missing API keys: {', '.join(api_keys_needed)}")
    
    # Load configuration
    config_path = Path("configs/config.yaml")

    # Check if the config file exists
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found at {config_path}")
    
    config = Config(config_path)

    # Initialize evaluator
    evaluator = ClimateEvaluator(config)
    
    # Initialize LLM models with support for both OpenAI and Gemini
    def llm_factory(model_id):
        print(f"LLM Factory called with model_id: {model_id}")
        
        if model_id.startswith("gemini"):
            # Import and return Gemini client
            from climaiscore.models.gemini_client import GeminiClient
            print(f"Creating Gemini client for: {model_id}")
            return GeminiClient(model_id=model_id, max_tokens=4000)
        else:
            # Default to OpenAI
            print(f"Creating OpenAI client for: {model_id}")
            return ChatOpenAI(
                model=model_id,
                max_tokens=4000
            )
    
    print("Initializing LLM models...")
    evaluator.initialize_llm_models(llm_factory)

    try:
        from xclim_ai.cli.xclimai_cli import call_xclim_ai_direct
        evaluator.setup_agents(xclim_function=call_xclim_ai_direct)
    except ImportError:
        evaluator.setup_agents()
    
    print("Starting pairwise evaluation...")
    
    # Run pairwise evaluation
    results = evaluator.run_full_pairwise_evaluation(
        force_regenerate=False,
        force_reevaluate=False
    )
        
    print(f"Pairwise evaluation complete!")
    print(f"Results saved to: {config.output.base_output_dir}")
    
    # Print summary
    if "summary" in results:
        for comparison_key, analysis in results["summary"].items():
            print(f"\n=== {comparison_key} ===")
            if "agent_statistics" in analysis:
                for agent, stats in analysis["agent_statistics"].items():
                    print(f"Agent {agent}: {stats['win_rate']:.2%} win rate ({stats['total_comparisons']} comparisons)")

if __name__ == "__main__":
    main()
