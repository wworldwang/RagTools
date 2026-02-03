from .structured_output import StructuredOutputPrompt
from .multi_language import MultiLanguagePrompt
from .domain_specific import DomainSpecificPrompt
from .summary import SummaryPrompt
from .critical_thinking import CriticalThinkingPrompt
from .tool_use import ToolUsePrompt

__all__ = [
    "StructuredOutputPrompt",
    "MultiLanguagePrompt",
    "DomainSpecificPrompt",
    "SummaryPrompt",
    "CriticalThinkingPrompt",
    "ToolUsePrompt"
]
