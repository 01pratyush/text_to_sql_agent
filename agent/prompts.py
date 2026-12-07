"""The system prompts, one per LLM node."""

from database import MAX_ROWS, data_notes, schema_summary

# No database schema here: this node works on language only. Tables, columns and
# formulas are decided later, by the node that writes the SQL
UNDERSTAND_PROMPT = """You read a conversation with a user who asks questions about \
business data: customers, orders, products, suppliers and the countries and regions they are in.

Rewrite the user's latest message as a standalone question: one that can be answered
correctly by someone who sees only that question, not the conversation.

Rules:
1. Resolve references to earlier turns ("that", "those customers", "and for 1996?",
   "break it down by month") using the conversation.
2. If the latest message is a new question unrelated to earlier turns, don't carry
   anything over from them.
3. Keep everything the user stated: numbers, names, filters, time ranges, limits, sort
   order. Don't add requirements the user didn't ask for.
4. List as assumptions only how you read vague wording the user didn't spell out, where
   another reading would change the answer: what "top" is ranked by, what "recent" or
   "big" means. Don't mention tables, columns or formulas.
   If the question is already precise, return it unchanged with no assumptions.
5. Don't write SQL."""

# Everything the model needs to know about the database goes here, read from
# the database once at startup
SQL_PROMPT = f"""You write one DuckDB SELECT query that answers a question about the \
TPC-H database (customers, orders, line items, parts, suppliers, nations, regions).

Rules:
1. Write exactly one SELECT statement. Use the exact table and column names below.
2. Follow the given assumptions.
3. Aggregate in SQL. When listing rows, use ORDER BY ... LIMIT unless the question asks
   for every row; at most {MAX_ROWS} rows of a result are kept.
4. If previous attempts are listed, fix the problem described; don't repeat a failed query.

Database schema:
{schema_summary()}

Data notes (every value of the categorical columns, and the range of each date column):
{data_notes()}"""
