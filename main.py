"""The chat CLI for the agent (the agent itself is in agent/).

    python main.py
"""

import logging
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent.graph import create_graph, make_config
from database import format_rows
from llm_config import get_provider_config
from log_config import run_context, setup_logging
from tracing import setup_tracing

log = logging.getLogger("cli")


def main():
    load_dotenv()
    # Windows consoles default to cp1252, which can't print some characters LLMs emit
    sys.stdout.reconfigure(encoding="utf-8")
    setup_logging()
    setup_tracing("text-to-sql-chat")

    # Which provider and models to use: see llm_config.py
    provider = get_provider_config()
    graph = create_graph(provider)
    config = make_config("chat-1")
    log.info("session_start", extra={"provider": provider.name, "model": provider.model, "thread_id": "chat-1"})
    print("Chat started. Type 'exit' to quit, 'history' to see the messages list.\n")

    # The multi-turn chat. History lives in the checkpointer
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input.lower() == "history":
            # Read the saved state for this thread from the checkpointer
            for m in graph.get_state(config).values.get("messages", []):
                m.pretty_print()
            continue

        # Only the NEW message is sent; earlier ones are loaded from the checkpointer
        inputs = {"messages": [HumanMessage(content=user_input)]}
        # One run_id per turn: every event in this turn is tagged with it
        with run_context() as run_id:
            log.info("turn_start", extra={"question": user_input})
            try:
                # run_id in the metadata tags this turn's Phoenix trace, matching the logs
                result = graph.invoke(inputs, {**config, "metadata": {"run_id": run_id}})
                # Temporary, until the respond node writes a reply: show the SQL and its result too
                query = result["result"]
                reply = "\n".join([
                    result["messages"][-1].content,
                    f"Attempts: {len(result['failed_attempts']) + (result['status'] == 'ok')} ({result['status']})",
                    f"SQL: {result['sql']}",
                    f"Error: {query.error}" if query.error else format_rows(query.columns, query.rows)
                    + ("\n(more rows exist)" if query.truncated else ""),
                ])
                log.info("turn_end", extra={"status": "ok"})
            except Exception:
                log.exception("turn_end", extra={"status": "error"})
                reply = "Sorry, something went wrong (details are in logs/agent.jsonl)."
        print(f"Bot: {reply}\n")


if __name__ == "__main__":
    main()
