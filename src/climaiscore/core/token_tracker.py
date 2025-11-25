"""
Token tracking module for multiple LLM calls.
"""

import logging
from typing import Dict, Any, List
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class TokenTracker:
    """Class for tracking token usage across multiple calls."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset the tracker."""
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0
        self.call_count = 0
        self.individual_calls: List[Dict[str, Any]] = []
        self.is_tracking = False
    
    @contextmanager
    def track_session(self):
        """Context manager for tracking a session."""
        self.is_tracking = True
        logger.debug("Started token tracking")
        try:
            yield self
        finally:
            self.is_tracking = False
            logger.debug(f"Finished token tracking - "
                        f"Captured {self.call_count} calls, "
                        f"Total tokens: {self.total_tokens}")
    
    def add_usage(self, token_usage: Dict[str, Any]):
        """Add token usage from tracking."""
        if not self.is_tracking:
            return
            
        try:
            prompt_tokens = int(token_usage.get('prompt_tokens', 0))
            completion_tokens = int(token_usage.get('completion_tokens', 0))
            total_tokens = int(token_usage.get('total_tokens', 0))
            
            # If total_tokens is not available, calculate it
            if total_tokens == 0 and (prompt_tokens > 0 or completion_tokens > 0):
                total_tokens = prompt_tokens + completion_tokens
            
            # Update totals
            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens
            self.total_tokens += total_tokens
            self.call_count += 1
            
            # Record individual call
            call_info = {
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': total_tokens,
                'call_number': self.call_count
            }
            self.individual_calls.append(call_info)
            
            logger.debug(f"TokenTracker: Call {self.call_count} - "
                        f"prompt: {prompt_tokens}, completion: {completion_tokens}, total: {total_tokens}")
                        
        except (ValueError, TypeError) as e:
            logger.warning(f"Error converting token usage: {e}")
        except Exception as e:
            logger.warning(f"Error adding token usage: {e}")
    
    def get_aggregated_usage(self) -> Dict[str, Any]:
        """Return aggregated usage."""
        if self.call_count == 0:
            # Return empty usage with note
            result = {
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0,
                'call_count': 0,
                'note': "No token usage captured - check LLM configuration"
            }
        else:
            result = {
                'prompt_tokens': self.total_prompt_tokens,
                'completion_tokens': self.total_completion_tokens,
                'total_tokens': self.total_tokens,
                'call_count': self.call_count,
                'note': f"Aggregated from {self.call_count} internal calls"
            }
        
        # Include individual call details if in debug mode
        if logger.isEnabledFor(logging.DEBUG) and self.individual_calls:
            result['individual_calls'] = self.individual_calls
        
        return result
    
    def set_system_note(self, system_name: str):
        """Set system-specific note."""
        self.system_note = f"Token usage from {system_name}"
    
    def get_stats(self) -> Dict[str, Any]:
        """Return tracking statistics."""
        if self.call_count == 0:
            return {"message": "No calls tracked"}
        
        avg_prompt = self.total_prompt_tokens / self.call_count
        avg_completion = self.total_completion_tokens / self.call_count
        avg_total = self.total_tokens / self.call_count
        
        return {
            'total_calls': self.call_count,
            'total_tokens': self.total_tokens,
            'average_tokens_per_call': avg_total,
            'average_prompt_tokens': avg_prompt,
            'average_completion_tokens': avg_completion,
            'prompt_completion_ratio': avg_completion / avg_prompt if avg_prompt > 0 else 0
        }
