"""
Utility functions for the ClimAIScore evaluation framework.
"""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    format_string: Optional[str] = None
):
    """
    Configure logging system for the framework.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
        format_string: Custom log format string
    """
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string,
        handlers=[logging.StreamHandler(sys.stdout)]
    )

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(format_string))
        logging.getLogger().addHandler(file_handler)


def validate_environment():
    """
    Validate that the environment has all necessary dependencies.

    Returns:
        List of validation errors found
    """
    errors = []
    required_packages = ["pandas", "requests", "pathlib", "json", "logging"]

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            errors.append(f"Missing package: {package}")

    return errors


def create_directory_structure(base_path: Path):
    """
    Create standard directory structure for results.

    Args:
        base_path: Base path where to create the structure
    """
    directories = [
        "responses",
        "scores",
        "reports",
        "xclimai_resp",
        "logs",
        "configs"
    ]

    for directory in directories:
        (base_path / directory).mkdir(parents=True, exist_ok=True)


def setup_langsmith_tracking(config):
    """
    Configure LangSmith tracking.

    Args:
        config: LangSmith configuration object

    Returns:
        LangSmith client or None
    """
    if not config.enabled:
        return None

    import os
    try:
        from langsmith import Client

        if config.api_key:
            os.environ['LANGCHAIN_API_KEY'] = config.api_key
        if config.project_name:
            os.environ['LANGCHAIN_PROJECT'] = config.project_name
        if config.endpoint:
            os.environ['LANGCHAIN_ENDPOINT'] = config.endpoint

        os.environ['LANGCHAIN_TRACING_V2'] = 'true'
        client = Client()

        logging.getLogger(__name__).info(f"LangSmith tracking enabled for project: {config.project_name}")
        return client

    except Exception as e:
        logging.getLogger(__name__).warning(f"LangSmith configuration error: {e}")
        return None


def extract_token_usage_from_response(response, run_id: str = None, client=None):
    """
    Extract token usage information from LLM response.

    Args:
        response: LLM model response
        run_id: Optional LangSmith run ID
        client: Optional LangSmith client

    Returns:
        Dictionary with token usage or None
    """
    # Method 1: Check direct usage metadata
    if hasattr(response, 'usage_metadata') and response.usage_metadata:
        usage = response.usage_metadata
        return {
            'prompt_tokens': usage.get('input_tokens', 0),
            'completion_tokens': usage.get('output_tokens', 0),
            'total_tokens': usage.get('total_tokens', 0)
        }

    # Method 2: Check response metadata
    if hasattr(response, 'response_metadata'):
        metadata = response.response_metadata
        for key in ['token_usage', 'usage']:
            if key in metadata:
                usage = metadata[key]
                return {
                    'prompt_tokens': usage.get('prompt_tokens', 0),
                    'completion_tokens': usage.get('completion_tokens', 0),
                    'total_tokens': usage.get('total_tokens', 0)
                }

    # Method 3: Use LangSmith if available
    if run_id and client:
        try:
            run = client.read_run(run_id)

            if hasattr(run, 'usage_metadata') and run.usage_metadata:
                usage = run.usage_metadata
                return {
                    'prompt_tokens': usage.get('input_tokens', 0),
                    'completion_tokens': usage.get('output_tokens', 0),
                    'total_tokens': usage.get('total_tokens', 0)
                }

            if hasattr(run, 'outputs') and run.outputs:
                usage = run.outputs.get('usage', {})
                return {
                    'prompt_tokens': usage.get('prompt_tokens', 0),
                    'completion_tokens': usage.get('completion_tokens', 0),
                    'total_tokens': usage.get('total_tokens', 0)
                }

        except Exception as e:
            logging.getLogger(__name__).debug(f"Error extracting tokens from LangSmith: {e}")

    return None


def patch_llm_for_token_tracking(tracker):
    """
    Patch LLM calls to capture token usage (advanced feature).

    Args:
        tracker: TokenTracker instance

    Returns:
        Cleanup function to restore original methods
    """
    from functools import wraps

    original_methods = {}
    patched_modules = []

    def create_token_tracking_wrapper(original_method, module_path):
        @wraps(original_method)
        def wrapper(*args, **kwargs):
            response = original_method(*args, **kwargs)
            token_usage = extract_token_usage_from_response(response)
            if token_usage and tracker.is_tracking:
                tracker.add_usage(token_usage)
                logging.getLogger(__name__).debug(f"Tokens captured from {module_path}: {token_usage}")
            return response
        return wrapper

    # Target modules for patching
    targets = [
        ('langchain_openai.chat_models.ChatOpenAI', 'invoke'),
        ('langchain_openai.llms.OpenAI', 'invoke'),
        ('langchain_community.llms.openai.OpenAI', 'invoke'),
        ('openai.resources.chat.completions.Completions', 'create'),
    ]

    for module_path, method_name in targets:
        try:
            module_parts = module_path.split('.')
            base_module = sys.modules.get(module_parts[0])
            if base_module is None:
                try:
                    base_module = __import__(module_parts[0])
                except ImportError:
                    continue

            current = base_module
            for part in module_parts[1:]:
                current = getattr(current, part, None)
                if current is None:
                    break

            if current is None or not hasattr(current, method_name):
                continue

            original_method = getattr(current, method_name)
            key = f"{module_path}.{method_name}"
            original_methods[key] = (current, method_name, original_method)

            wrapped_method = create_token_tracking_wrapper(original_method, key)
            setattr(current, method_name, wrapped_method)

            patched_modules.append(key)
            logging.getLogger(__name__).debug(f"Patched {key}")

        except Exception as e:
            logging.getLogger(__name__).debug(f"Error patching {module_path}.{method_name}: {e}")

    def cleanup():
        """Restore all patched methods."""
        for key, (obj, method_name, original_method) in original_methods.items():
            try:
                setattr(obj, method_name, original_method)
                logging.getLogger(__name__).debug(f"Restored {key}")
            except Exception as e:
                logging.getLogger(__name__).warning(f"Error restoring {key}: {e}")

    logging.getLogger(__name__).info(f"Patched {len(patched_modules)} LLM methods for token tracking")
    return cleanup


def extract_openai_token_usage(response):
    """
    Extract token usage from OpenAI response.

    Args:
        response: OpenAI API response object or dictionary

    Returns:
        Dictionary with token usage or None
    """
    try:
        if hasattr(response, 'usage'):
            usage = response.usage
            return {
                'prompt_tokens': getattr(usage, 'prompt_tokens', 0),
                'completion_tokens': getattr(usage, 'completion_tokens', 0),
                'total_tokens': getattr(usage, 'total_tokens', 0)
            }

        if isinstance(response, dict) and 'usage' in response:
            usage = response['usage']
            return {
                'prompt_tokens': usage.get('prompt_tokens', 0),
                'completion_tokens': usage.get('completion_tokens', 0),
                'total_tokens': usage.get('total_tokens', 0)
            }

        if hasattr(response, 'choices') and hasattr(response, 'usage'):
            usage = response.usage
            return {
                'prompt_tokens': getattr(usage, 'prompt_tokens', 0),
                'completion_tokens': getattr(usage, 'completion_tokens', 0),
                'total_tokens': getattr(usage, 'total_tokens', 0)
            }

    except Exception as e:
        logging.getLogger(__name__).debug(f"Errore estrazione token OpenAI: {e}")

    return None


def extract_gemini_token_usage(response):
    """
    Extract token usage from Gemini response.

    Args:
        response: Gemini API response object

    Returns:
        Dictionary with token usage or None
    """
    try:
        # Gemini usage metadata structure
        if hasattr(response, 'usage_metadata'):
            usage = response.usage_metadata
            return {
                'prompt_tokens': getattr(usage, 'prompt_token_count', 0),
                'completion_tokens': getattr(usage, 'candidates_token_count', 0),
                'total_tokens': getattr(usage, 'total_token_count', 0)
            }

        # Alternative structure check
        if hasattr(response, 'candidates') and response.candidates:
            candidate = response.candidates[0]
            if hasattr(candidate, 'token_count'):
                return {
                    'prompt_tokens': 0,  # Gemini might not separate these
                    'completion_tokens': candidate.token_count,
                    'total_tokens': candidate.token_count
                }

    except Exception as e:
        logging.getLogger(__name__).debug(f"Errore estrazione token Gemini: {e}")

    return None


__all__ = [
    "setup_logging",
    "validate_environment",
    "create_directory_structure",
    "setup_langsmith_tracking",
    "extract_token_usage_from_response",
    "patch_llm_for_token_tracking",
    "extract_openai_token_usage",
    "extract_gemini_token_usage"
]