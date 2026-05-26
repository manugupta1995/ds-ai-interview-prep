# Agentic AI — Fundamentals & Patterns

The hottest skill in AI right now. These questions are asked at every senior GenAI interview.

---

## 1. What is an AI Agent?

**Q: Define an AI agent. How is it different from a simple LLM call?**
> 🟡 Medium

**Answer:**

An AI agent is an LLM that:
1. **Perceives** its environment (via tools, memory, external data)
2. **Reasons** about what to do next (planning, chain-of-thought)
3. **Acts** by calling tools or taking actions
4. **Observes** the results and iterates

```
Simple LLM call:    Input → LLM → Output  (single shot)

Agent loop:
  Input
    ↓
  LLM thinks: "I need to search for X first"
    ↓
  Tool call: search("X")
    ↓
  Observe result: "Here's what I found..."
    ↓
  LLM thinks: "Now I need to calculate Y"
    ↓
  Tool call: calculator("...")
    ↓
  Observe → Final answer
```

**Key components:**
- **LLM** — the "brain" (reasoning engine)
- **Tools** — functions the agent can call (search, code exec, API, DB)
- **Memory** — short-term (context window) + long-term (vector store)
- **Planning** — how to decompose a goal into steps

---

## 2. ReAct Pattern

**Q: What is the ReAct pattern? How does it work?**
> 🟡 Medium — foundational

**ReAct = Reasoning + Acting**

Each step: **Thought → Action → Observation** (loop until done)

```python
from langchain.agents import create_react_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain import hub

@tool
def search_web(query: str) -> str:
    """Search the web for current information."""
    # ... actual search implementation
    return f"Search results for: {query}"

@tool
def run_python(code: str) -> str:
    """Execute Python code and return the output."""
    import io, contextlib
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(code)
    return output.getvalue()

llm = ChatOpenAI(model="gpt-4", temperature=0)
tools = [search_web, run_python]
prompt = hub.pull("hwchase17/react")

agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

result = executor.invoke({
    "input": "What is the current price of NVIDIA stock? Calculate what $10,000 invested 1 year ago would be worth today."
})
```

**ReAct trace looks like:**
```
Thought: I need to find the current NVIDIA stock price and the price 1 year ago.
Action: search_web
Action Input: "NVIDIA stock price today and 1 year ago"
Observation: NVDA current: $875. One year ago: $425.
Thought: Now I can calculate the return.
Action: run_python
Action Input: print((875/425 - 1) * 10000 + 10000)
Observation: 30588.23
Final Answer: $10,000 invested in NVIDIA 1 year ago would be worth approximately $30,588 today.
```

---

## 3. Tool Design

**Q: What makes a well-designed tool for an agent?**
> 🔴 Hard — tests production engineering thinking

```python
from langchain.tools import StructuredTool
from pydantic import BaseModel, Field

class DatabaseQueryInput(BaseModel):
    table: str = Field(description="Table name to query. Options: users, orders, products")
    filters: dict = Field(default={}, description="Column-value filters to apply")
    limit: int = Field(default=10, ge=1, le=100, description="Max rows to return (1-100)")

def query_database(table: str, filters: dict = {}, limit: int = 10) -> str:
    """
    Query the production database.
    Returns results as a formatted string.
    """
    # Validate table name (prevent SQL injection)
    allowed_tables = {"users", "orders", "products"}
    if table not in allowed_tables:
        return f"Error: Table '{table}' not allowed. Choose from: {allowed_tables}"

    # Build safe parameterised query
    query = f"SELECT * FROM {table}"
    if filters:
        conditions = [f"{k} = %s" for k in filters.keys()]
        query += " WHERE " + " AND ".join(conditions)
    query += f" LIMIT {min(limit, 100)}"

    # Execute and return as string
    try:
        results = db.execute(query, list(filters.values()))
        return f"Found {len(results)} rows:\n" + "\n".join(str(r) for r in results)
    except Exception as e:
        return f"Database error: {str(e)}"

db_tool = StructuredTool.from_function(
    func=query_database,
    name="query_database",
    description="Query production database tables. Use for looking up user info, orders, or product details.",
    args_schema=DatabaseQueryInput
)
```

**Good tool design principles:**
1. **Clear name and description** — the LLM chooses tools based on these
2. **Typed inputs with validation** — prevent bad calls
3. **Informative error messages** — the agent reads these to self-correct
4. **Never destructive by default** — make writes explicit and confirmable
5. **Return strings** — agents read text, not Python objects

---

## 4. Memory in Agents

**Q: How do you give an agent memory that persists across conversations?**
> 🟡 Medium

```python
from langchain.memory import ConversationBufferWindowMemory, VectorStoreRetrieverMemory
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Short-term memory: last N turns (sliding window)
short_term = ConversationBufferWindowMemory(k=10, return_messages=True)

# Long-term memory: vector store of past conversations
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local("./agent_memory", embeddings)

long_term = VectorStoreRetrieverMemory(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    memory_key="relevant_history"
)

# Entity memory: track specific entities (users, projects)
from langchain.memory import ConversationEntityMemory
entity_memory = ConversationEntityMemory(llm=llm)
# Automatically extracts and remembers entities: "User prefers Python over R"

# Production pattern: hybrid memory
# - Short-term: last 5 messages in context (free, fast)
# - Long-term: vector search of relevant past interactions (for returning users)
# - Entity: structured facts about the user/context (DB row)
```

---

## 5. Agent Reliability & Failure Modes

**Q: What are the main failure modes of agents in production? How do you handle them?**
> 🔴 Hard — separates builders from theorists

**Failure modes:**

```python
# 1. Infinite loops — agent keeps calling tools without reaching answer
executor = AgentExecutor(
    agent=agent, 
    tools=tools,
    max_iterations=10,      # hard limit
    max_execution_time=30,  # seconds timeout
    early_stopping_method="generate"  # generate final answer when limit hit
)

# 2. Tool call errors — model hallucinates wrong args
# Solution: structured tool schemas + informative error messages
# The agent reads errors and self-corrects

# 3. Context window overflow — long tool outputs fill up context
# Solution: summarise tool outputs before returning them
@tool
def search_web(query: str) -> str:
    raw_results = actual_search(query)
    if len(raw_results) > 2000:
        # Summarise before returning to agent
        summary = llm.invoke(f"Summarise in 200 words: {raw_results}")
        return summary.content
    return raw_results

# 4. Sycophancy — agent agrees with user even when wrong
# Solution: explicit instructions in system prompt + self-critique step

# 5. Prompt injection in tool outputs
# If tools return user-controlled content (web pages, user docs)
# that content might contain injection attempts
# Solution: sanitise tool outputs, separate system/user/tool namespaces
```

---

## 6. Evaluating Agents

**Q: How do you evaluate an agent system?**
> 🔴 Hard

```python
# Agents are hard to evaluate because:
# - Non-deterministic (same query, different tool call sequences)
# - Multi-step (where did it go wrong?)
# - Often no single "correct" answer

# Evaluation framework:

# 1. Task completion rate
# Does the agent eventually produce the right answer?
def evaluate_task_completion(agent, test_cases):
    results = []
    for case in test_cases:
        output = agent.invoke({"input": case["question"]})
        correct = case["answer"].lower() in output["output"].lower()
        results.append({"question": case["question"], "correct": correct})
    return sum(r["correct"] for r in results) / len(results)

# 2. Tool use accuracy
# Did it call the RIGHT tools with the RIGHT arguments?
# Log all tool calls and compare against expected tool call sequences

# 3. Efficiency
# How many steps / tool calls did it take? (fewer = better)

# 4. Trajectory evaluation
# Use GPT-4-as-judge to rate the reasoning quality in each step

# 5. Human evaluation
# For production agents: A/B test, user satisfaction scores, escalation rate
```
