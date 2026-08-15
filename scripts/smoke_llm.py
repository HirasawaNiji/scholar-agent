"""Smoke test: LLM connectivity + function calling roundtrip."""

import asyncio

from scholar_agent.llm.client import get_llm_client


async def main() -> None:
    client = get_llm_client()
    r1 = await client.chat_message(
        [{"role": "user", "content": "Say OK in one word."}]
    )
    print("chat OK:", str(r1.content)[:60])

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather of a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    r2 = await client.chat_message(
        [{"role": "user", "content": "What is the weather in Beijing? Use the tool."}],
        tools=tools,
    )
    print("tool_calls:", r2.tool_calls)


if __name__ == "__main__":
    asyncio.run(main())
