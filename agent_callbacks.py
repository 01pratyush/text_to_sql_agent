"""LangChain callback handler that logs every LLM call and graph node.

Attach it through the run config ({"callbacks": [LoggingCallbackHandler()]});
LangChain passes it down to every nested run, so the node code doesn't need
its own logging for these events.

INFO events carry counts and timings; DEBUG events (file only, by default)
carry the full model output.
"""

import logging
import time
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

log = logging.getLogger("agent")


class LoggingCallbackHandler(BaseCallbackHandler):
    def __init__(self):
        # Start time per callback run_id, to compute durations on *_end
        self._started: dict[UUID, float] = {}

    def _elapsed_ms(self, run_id: UUID) -> int | None:
        start = self._started.pop(run_id, None)
        return round((time.perf_counter() - start) * 1000) if start else None

    # --- graph nodes ------------------------------------------------------

    def on_chain_start(self, serialized, inputs, *, run_id, **kwargs):
        # LangGraph reports each node (and some internal steps) as a chain
        log.debug("node_start", extra={"node": kwargs.get("name")})

    def on_chain_error(self, error, *, run_id, **kwargs):
        log.debug("node_error", extra={"error": f"{type(error).__name__}: {error}"})

    # --- LLM calls --------------------------------------------------------

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._started[run_id] = time.perf_counter()
        log.debug("llm_start", extra={"message_count": len(messages[0])})

    def on_llm_end(self, response, *, run_id, **kwargs):
        duration = self._elapsed_ms(run_id)
        message = response.generations[0][0].message
        usage = message.usage_metadata or {}
        log.info("llm_end", extra={
            "model": message.response_metadata.get("model_name"),
            "duration_ms": duration,
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
        })
        log.debug("llm_output", extra={"content": message.content})

    def on_llm_error(self, error, *, run_id, **kwargs):
        log.error("llm_error", extra={
            "duration_ms": self._elapsed_ms(run_id),
            "error": f"{type(error).__name__}: {error}",
        })
