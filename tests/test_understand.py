"""Tests for the understand node's code paths, with a fake LLM (no API calls).

Run from the project root:

    python -m unittest discover -s tests -t .
"""

import json
import logging
import unittest

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.graph import build_graph
from agent.state import SqlQuery, Understanding

logging.disable(logging.CRITICAL)


class FakeLLM:
    """Returns the given outputs in order, in the shape build_llm's model returns,
    and records the messages of every call."""

    def __init__(self, *outputs: Understanding | None):
        self.outputs = list(outputs)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        parsed = self.outputs.pop(0)
        return {"raw": AIMessage(content="..."), "parsed": parsed,
                "parsing_error": None if parsed else ValueError("not JSON")}


class FakeChat:
    """A plain chat model (respond's) that always answers with the same text."""

    def invoke(self, messages):
        return AIMessage(content="the answer")


def run(llm, *messages, thread="t"):
    # The later steps aren't under test here: a trivial query, and a fixed answer
    graph = build_graph(llm, FakeLLM(*[SqlQuery(sql="SELECT 1")] * len(messages)), FakeChat())
    config = {"configurable": {"thread_id": thread}}
    result = None
    for text in messages:
        result = graph.invoke({"messages": [HumanMessage(content=text)]}, config)
    return result


class Understand(unittest.TestCase):
    def test_sets_question_and_assumptions_and_replies(self):
        u = Understanding(needs_data=True, reply="", question="Total revenue in 1995?", assumptions=["by order date"])
        result = run(FakeLLM(u), "revenue in 1995?")
        self.assertEqual(result["understanding"], u)
        # The turn's reply (written by respond) carries the understanding and the answer
        self.assertEqual(json.loads(result["messages"][-1].content),
                         {"question": u.question, "assumptions": u.assumptions, "answer": "the answer"})

    def test_unparseable_output_falls_back_to_the_message(self):
        result = run(FakeLLM(None), "revenue in 1995?")
        self.assertEqual(result["understanding"], Understanding(needs_data=True, reply="", question="revenue in 1995?", assumptions=[]))

    def test_follow_up_sees_the_conversation(self):
        llm = FakeLLM(Understanding(needs_data=True, reply="", question="Revenue by year?", assumptions=[]),
                      Understanding(needs_data=True, reply="", question="Revenue by region?", assumptions=[]))
        result = run(llm, "revenue by year?", "and by region?")
        second = llm.calls[1]
        self.assertIsInstance(second[0], SystemMessage)
        self.assertEqual([m.content for m in second[1:] if isinstance(m, HumanMessage)],
                         ["revenue by year?", "and by region?"])
        self.assertEqual(len(second), 4)  # system, turn 1 question and reply, turn 2 question
        self.assertEqual(result["understanding"].question, "Revenue by region?")


if __name__ == "__main__":
    unittest.main()
