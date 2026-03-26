import json
import logging
from typing import AsyncGenerator, List
from groq import AsyncGroq

logger = logging.getLogger(__name__)

# Tools the LLM can call
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for real-time information: current weather, news, "
                "sports scores, stock prices, events, or anything that changes day to day. "
                "Always use this for questions about 'today', 'now', 'current', 'latest'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise search query, e.g. 'weather Belgaum Karnataka today'"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time. Use for questions like 'what time is it', 'what day is it today'.",
            "parameters": {"type": "object", "properties": {}}
        }
    }
]


class LLMService:
    """
    Agentic LLM with web search via Tavily.
    Flow: user input → Groq decides if search needed → searches → streams final answer.
    """

    def __init__(self, api_key: str, model: str, base_url: str, system_prompt: str):
        self._client = AsyncGroq(api_key=api_key)
        self._model = model
        self._system_prompt = system_prompt
        self._history: List[dict] = []
        self._tavily = None
        self._init_tavily()

    def _init_tavily(self):
        try:
            from tavily import TavilyClient
            import os
            key = os.getenv("TAVILY_API_KEY", "")
            if key:
                self._tavily = TavilyClient(api_key=key)
                logger.info("LLM: Tavily search ready")
            else:
                logger.warning("LLM: TAVILY_API_KEY not set — web search disabled")
        except ImportError:
            logger.warning("LLM: tavily-python not installed — web search disabled")

    def _web_search(self, query: str) -> str:
        """Run a Tavily search and return formatted results."""
        if not self._tavily:
            return "Web search is not available."
        try:
            logger.info(f"LLM: searching → '{query}'")
            result = self._tavily.search(
                query=query,
                search_depth="basic",
                max_results=3,
                include_answer=True,   # Tavily's own summary
            )
            # Build a compact context string
            lines = []
            if result.get("answer"):
                lines.append(f"Summary: {result['answer']}")
            for r in result.get("results", [])[:3]:
                lines.append(f"- {r.get('title','')}: {r.get('content','')[:200]}")
            out = "\n".join(lines)
            logger.info(f"LLM: search result preview: {out[:120]}")
            return out
        except Exception as e:
            logger.error(f"LLM: search error: {e}")
            return f"Search failed: {e}"

    def _get_current_time(self) -> str:
        from datetime import datetime
        import pytz
        # India timezone since user is in Karnataka
        ist = pytz.timezone("Asia/Kolkata")
        now = datetime.now(ist)
        return now.strftime("Current date and time in India: %A, %d %B %Y, %I:%M %p IST")

    def _run_tool(self, name: str, args: dict) -> str:
        if name == "web_search":
            return self._web_search(args.get("query", ""))
        if name == "get_current_time":
            return self._get_current_time()
        return "Unknown tool"

    def clear_history(self):
        self._history = []

    async def stream(self, user_text: str) -> AsyncGenerator[str, None]:
        """
        Agentic stream:
        1. Send to Groq with tools
        2. If Groq calls a tool → run it → send result back → stream final answer
        3. If no tool call → stream directly
        """
        self._history.append({"role": "user", "content": user_text})

        messages = [
            {"role": "system", "content": self._system_prompt},
            *self._history[-10:],
        ]

        full_response = ""

        try:
            # ── Step 1: check if LLM wants to call a tool ──────────────────
            first = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=300,
                temperature=0.4,
            )

            choice = first.choices[0]

            # ── Step 2: tool call branch ────────────────────────────────────
            if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
                tool_calls = choice.message.tool_calls

                # Add assistant's tool-call message to history
                messages.append(choice.message)

                # Run each tool and collect results
                for tc in tool_calls:
                    args = json.loads(tc.function.arguments or "{}")
                    logger.info(f"LLM: tool call → {tc.function.name}({args})")
                    result = self._run_tool(tc.function.name, args)

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })

                # ── Step 3: stream final answer with tool results ───────────
                stream = await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=200,
                    temperature=0.6,
                    stream=True,
                )
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        full_response += delta
                        yield delta

            # ── No tool call — stream directly ──────────────────────────────
            else:
                # Re-request with streaming (tool check was non-streaming)
                stream = await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=200,
                    temperature=0.6,
                    stream=True,
                )
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        full_response += delta
                        yield delta

            self._history.append({"role": "assistant", "content": full_response})
            logger.info(f"LLM: '{user_text[:40]}' -> '{full_response[:80]}'")

        except Exception as e:
            logger.error(f"LLM error: {e}")
            yield "Sorry, I ran into an error. Please try again."