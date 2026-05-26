# Agentic AI — LangGraph & Multi-Agent Systems

---

## 1. LangGraph vs LangChain Agents

**Q: Why was LangGraph created? What problem does it solve?**
> 🟡 Medium

**LangChain agents** are good for simple linear ReAct loops but break down when you need:
- **Cycles** (check a condition, loop back)
- **Parallel branches** (run two tools simultaneously)
- **Human-in-the-loop** (pause, wait for approval, resume)
- **Conditional routing** (if X, do A; else do B)
- **State persistence** across a long workflow

**LangGraph** models agents as a **state machine graph**:
- **Nodes** = functions (LLM calls, tool calls, logic)
- **Edges** = transitions between nodes (conditional or unconditional)
- **State** = shared dict that all nodes read and write

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated
import operator

# Define state schema
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]   # append-only message history
    search_results: str
    final_answer: str
    iterations: int

# Define nodes (each takes state dict, returns partial update)
def call_llm(state: AgentState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response], "iterations": state.get("iterations", 0) + 1}

def call_search_tool(state: AgentState) -> dict:
    query = extract_search_query(state["messages"][-1])
    results = search(query)
    return {"search_results": results, "messages": [ToolMessage(results, tool_call_id="search")]}

def should_continue(state: AgentState) -> str:
    """Conditional edge: decide next node based on state."""
    last_message = state["messages"][-1]
    if state["iterations"] >= 5:
        return "end"
    elif hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tool"
    else:
        return "end"

# Build graph
graph = StateGraph(AgentState)
graph.add_node("agent", call_llm)
graph.add_node("tool", call_search_tool)

graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tool": "tool", "end": END})
graph.add_edge("tool", "agent")   # after tool → back to agent

# Compile with checkpointing (enables human-in-the-loop, resumption)
memory = MemorySaver()
app = graph.compile(checkpointer=memory)

# Run
result = app.invoke(
    {"messages": [HumanMessage("What's the latest news on LLM benchmarks?")]},
    config={"configurable": {"thread_id": "session_1"}}  # persistent session
)
```

---

## 2. Human-in-the-Loop

**Q: How do you implement human approval in an agentic workflow?**
> 🔴 Hard — critical for production systems

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# Interrupt before a dangerous action (e.g. sending an email, writing to DB)
graph = StateGraph(AgentState)
graph.add_node("plan", planning_node)
graph.add_node("execute", execution_node)
graph.add_node("send_email", send_email_node)

graph.set_entry_point("plan")
graph.add_edge("plan", "execute")
graph.add_edge("execute", "send_email")
graph.add_edge("send_email", END)

app = graph.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["send_email"]   # pause here for human review
)

# Run until interrupt
thread_config = {"configurable": {"thread_id": "task_42"}}
result = app.invoke({"messages": [HumanMessage("Draft and send weekly report")]}, thread_config)
# Execution stops before send_email node

# Human reviews the draft...
pending_state = app.get_state(thread_config)
print(pending_state.values["draft_email"])   # show human what will be sent

# Human approves → resume
app.invoke(None, thread_config)   # pass None to resume from checkpoint
```

---

## 3. Multi-Agent Systems

**Q: Design a multi-agent system for automated data analysis.**
> 🔴 Hard — system design

**Patterns:**

**1. Supervisor (most common):**
```
User query
    ↓
Supervisor Agent (decides which specialist to call)
    ├─→ Data Agent (SQL queries, pandas)
    ├─→ Viz Agent (charts, plots)
    ├─→ Stats Agent (hypothesis tests, regression)
    └─→ Report Agent (synthesise findings, write summary)
    ↓
Final report to user
```

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

# Specialist agents
data_agent = create_react_agent(llm, tools=[sql_tool, pandas_tool])
viz_agent = create_react_agent(llm, tools=[matplotlib_tool, plotly_tool])
stats_agent = create_react_agent(llm, tools=[scipy_tool, statsmodels_tool])

# Supervisor decides routing
supervisor_prompt = """You are a supervisor coordinating a data analysis team.
Team members: data_analyst, visualisation_expert, statistician
Given the task, decide who should act next. When done, respond with FINISH."""

def supervisor_node(state):
    response = supervisor_llm.invoke([
        SystemMessage(supervisor_prompt),
        *state["messages"]
    ])
    return {"next_agent": response.content}   # "data_analyst" or "FINISH"
```

**2. Peer-to-peer (debate / critique):**
```
Agent A generates solution
Agent B critiques it
Agent A revises based on critique
... iterate until consensus
Used for: code review, essay improvement, hypothesis validation
```

**3. Sequential pipeline:**
```
Agent 1 (scrape data) → Agent 2 (clean data) → Agent 3 (analyse) → Agent 4 (report)
Each agent hands off to the next
Used for: ETL pipelines, document processing
```

---

## 4. Common Interview System Design Questions

**Q: Design an agent that monitors production ML models and alerts on data drift.**
> 🔴 Hard

```
Architecture:
┌─────────────────────────────────────────────────┐
│                 Orchestrator Agent               │
│  - Runs on schedule (cron) or event trigger      │
│  - Coordinates specialist agents                 │
└──────────┬──────────────┬───────────────────────┘
           │              │              │
    ┌──────▼─────┐ ┌──────▼─────┐ ┌────▼──────────┐
    │Data Monitor│ │Drift Detect│ │Alert & Report │
    │  Agent     │ │   Agent    │ │    Agent      │
    │            │ │            │ │               │
    │- Query DB  │ │- PSI/KL    │ │- Slack/email  │
    │- Compare   │ │  divergence│ │- Root cause   │
    │  distributions│- Feature  │ │- Suggested    │
    │            │ │  importance│ │  actions      │
    └────────────┘ └────────────┘ └───────────────┘

Tools needed:
- query_feature_store(date_range) → current feature distributions
- compute_psi(baseline, current) → drift score per feature
- get_model_performance(date_range) → recent accuracy/AUC
- send_slack_alert(channel, message)
- create_drift_report(findings) → PDF/HTML report
```

**Key design decisions to discuss in interview:**
1. **Polling vs event-driven?** Event-driven (on new batch) is better — polling wastes compute
2. **What drift threshold triggers alert?** PSI > 0.2 = significant drift (Kolmogorov-Smirnov, PSI)
3. **False positive handling?** Rate-limit alerts, require drift on multiple features
4. **Human-in-the-loop?** Yes — agent flags, human approves retraining

---

## 5. Production Considerations

**Q: What are the top concerns when deploying agents in production?**
> 🔴 Hard

```
1. RELIABILITY
   - Retry logic with exponential backoff
   - Fallback chains (GPT-4 fails → GPT-3.5)
   - Circuit breakers for flaky tools

2. COST CONTROL
   - Token budgets per session
   - Cache frequent LLM calls (same prompt → same response)
   - Use smaller models for simple routing/classification

3. OBSERVABILITY
   - Trace every step: input, tool calls, outputs, tokens used
   - Use LangSmith / Langfuse / Phoenix for agent tracing
   - Alert on: high latency, tool errors, context overflow

4. SAFETY
   - Input/output guardrails (Llama Guard, NeMo Guardrails)
   - Sandboxed code execution (never exec() user code in production)
   - Principle of least privilege for tools

5. LATENCY
   - Parallel tool calls where possible
   - Streaming responses to show progress
   - Cache vector store queries
```
