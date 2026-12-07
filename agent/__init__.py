"""The text-to-SQL agent: a fixed LangGraph pipeline, built one node at a time.

So far:
  understand    turns the user's latest message (a new question or a follow-up)
                into a standalone question plus the assumptions made to interpret
                it. The only node that reads the conversation history.
  generate_sql  writes one DuckDB query for that question, knowing the schema.
  execute       runs it safely (database.execute_select); code, no LLM.
  validate      checks the result (no SQL, error, no data) and sends generate_sql
                back with feedback, at most twice; code, no LLM.
  respond       writes the answer from the result (or a failure message, without
                an LLM), and adds the turn's one reply to the conversation.

Modules:
  prompts.py  the system prompts
  state.py    the nodes' output schemas and the graph state
  nodes.py    the nodes
  graph.py    wiring the nodes into a graph, and the run config

Run the chat with: python main.py
"""
