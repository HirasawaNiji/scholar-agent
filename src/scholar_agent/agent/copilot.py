"""ReAct assembly: the copilot loop on LangGraph.

Classic two-node graph: an ``agent`` node that calls the LLM with tools
bound, and a hand-rolled ``tools`` node (instead of the prebuilt ToolNode)
so every call/result can be surfaced on the SSE event pipe. Guardrails:
- recursion_limit bounds the ReAct loop length (LangGraph config),
- the LLM budget counter lives in LLMClient (raises when exhausted),
- unknown tool names are answered in-band instead of crashing the loop.

Judgment stays with the LLM; mechanics live in the tools (see tools.py).
"""

from __future__ import annotations

import json
import logging

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.graph import END, MessagesState, StateGraph

from ..config import get_settings
from .tools import CopilotContext, build_tools

logger = logging.getLogger(__name__)


def _to_api_message(m, idx: int = 0) -> dict:
    """Convert a LangChain message (or plain dict) to the OpenAI wire format."""
    if isinstance(m, dict):
        return m
    if isinstance(m, ToolMessage):
        return {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content or ""}
    role = {"ai": "assistant", "system": "system"}.get(m.type, "user")
    d: dict = {"role": role, "content": m.content or ""}
    tool_calls = getattr(m, "tool_calls", None)
    if tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.get("id") or f"call_{idx}_{i}",
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                },
            }
            for i, tc in enumerate(tool_calls)
        ]
    return d


def _to_lc_message(msg) -> AIMessage:
    """Convert an OpenAI completion message back to a LangChain AIMessage
    so the graph state stays in one message family."""
    tool_calls = []
    for tc in getattr(msg, "tool_calls", None) or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        tool_calls.append({"name": tc.function.name, "args": args, "id": tc.id})
    return AIMessage(content=msg.content or "", tool_calls=tool_calls)


class Copilot:
    """One copilot instance per session, bound to that session's context."""

    def __init__(self, ctx: CopilotContext, system_prompt: str | None = None):
        from ..pipeline.prompts import COPILOT_SYSTEM

        self.ctx = ctx
        self.tools = build_tools(ctx)
        self.tool_by_name = {t.name: t for t in self.tools}
        self.tool_schemas = [self._to_openai_schema(t) for t in self.tools]
        self.system_prompt = system_prompt or COPILOT_SYSTEM
        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    @staticmethod
    def _to_openai_schema(t) -> dict:
        # t.args is the bare properties map; OpenAI-compatible endpoints
        # require a proper JSON Schema object wrapper.
        params = {
            "type": "object",
            "properties": t.args,
        }
        required = [
            name
            for name, spec in t.args.items()
            if "default" not in spec
        ]
        if required:
            params["required"] = required
        return {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": params,
            },
        }

    def _build_graph(self):
        builder = StateGraph(MessagesState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tool_node)
        builder.set_entry_point("agent")
        builder.add_conditional_edges("agent", self._route, {"tools": "tools", END: END})
        builder.add_edge("tools", "agent")
        return builder.compile()

    @staticmethod
    def _route(state) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    # ------------------------------------------------------------------
    async def _agent_node(self, state) -> dict:
        messages = list(state["messages"])
        if not messages or getattr(messages[0], "type", "") != "system":
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        api_messages = [_to_api_message(m, i) for i, m in enumerate(messages)]
        response = await self.ctx.llm.chat_message(api_messages, tools=self.tool_schemas)
        ai = _to_lc_message(response)
        if ai.content:
            await self.ctx.emit("thought", {"content": str(ai.content)[:400]})
        return {"messages": [ai]}

    async def _tool_node(self, state) -> dict:
        last = state["messages"][-1]
        outputs: list[BaseMessage] = []
        for call in last.tool_calls:
            name = call.get("name", "?")
            args = call.get("args", {}) or {}
            await self.ctx.emit("tool_call", {"name": name, "args": args})
            try:
                chosen = self.tool_by_name.get(name)
                result = (
                    f"ERROR: unknown tool {name!r}; available: {sorted(self.tool_by_name)}"
                    if chosen is None
                    else await chosen.ainvoke(args)
                )
            except Exception as exc:  # noqa: BLE001 - surface, don't crash the loop
                logger.exception("tool %s failed", name)
                result = f"ERROR in {name}: {exc}"
            result_text = str(result)
            await self.ctx.emit("tool_result", {"name": name, "preview": result_text[:200]})
            outputs.append(ToolMessage(content=result_text, tool_call_id=call.get("id", name)))
        return {"messages": outputs}

    # ------------------------------------------------------------------
    async def run(self, messages: list) -> BaseMessage:
        """Run the ReAct loop to completion; return the final assistant message."""
        settings = get_settings()
        result = await self.graph.ainvoke(
            {"messages": messages},
            config={"recursion_limit": settings.agent_recursion_limit},
        )
        return result["messages"][-1]


__all__ = ["Copilot"]
