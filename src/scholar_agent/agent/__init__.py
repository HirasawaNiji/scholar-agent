"""The copilot agent package: state tree, toolbelt, ReAct loop, reviewer."""

from .copilot import Copilot
from .state import Citation, DocumentState, Section, render_citations
from .tools import CopilotContext, build_tools, make_context

__all__ = [
    "Copilot",
    "CopilotContext",
    "Citation",
    "DocumentState",
    "Section",
    "build_tools",
    "make_context",
    "render_citations",
]
