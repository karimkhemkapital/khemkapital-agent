"""Two-level fractal router and in-process prefix-stable agent loop."""

from agent.agent import (
    AgentConfig,
    AgentResult,
    AgentStep,
    FractalAgent,
    PrefixStableTranscript,
    ToolRegistry,
    ToolSpec,
    truncate_output,
)
from core.membrane import safe_eval_math
from agent.router import (
    AttributionRegistry,
    FractalRouter,
    RouteDecision,
    extract_json_object,
    strip_thinking,
)

__all__ = [
    "AgentConfig",
    "AgentResult",
    "AgentStep",
    "AttributionRegistry",
    "FractalAgent",
    "FractalRouter",
    "PrefixStableTranscript",
    "RouteDecision",
    "ToolRegistry",
    "ToolSpec",
    "extract_json_object",
    "safe_eval_math",
    "strip_thinking",
    "truncate_output",
]
