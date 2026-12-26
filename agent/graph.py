
from typing import TypedDict, Annotated
from operator import add
import time
import uuid

from langgraph.graph import StateGraph, START, END

from agent.planner import make_plan
from agent.router import choose_tool
from agent.prompts import SYNTHESIS_PROMPT
from tools import ToolRegistry


MAX_RETRIES = 2

FAILURE_PHRASES = [
    "failed",
    "error",
    "no relevant",
    "not found",
    "i don't know",
]


class AgentState(TypedDict):
    query: str
    plan: list[str]
    current_index: int
    current_subtask: str
    selected_tool: str
    used_tools: list[str]

    findings: Annotated[list[dict], add]
    steps: Annotated[list[dict], add]

    answer: str
    error: str
    started_at: float
    trace_id: str


def is_failure(result: str) -> bool:
    text = result.lower()
    return any(word in text for word in FAILURE_PHRASES)


def planner_node(state: AgentState):
    plan = make_plan(state["query"])

    return {
        "plan": plan,
        "current_index": 0,
        "current_subtask": "",
        "used_tools": [],
        "steps": [{
            "event": "plan_created",
            "plan": plan,
        }],
    }


def router_node(state: AgentState):
    index = state["current_index"]
    plan = state["plan"]

    if index >= len(plan):
        return {"selected_tool": "finish"}

    subtask = plan[index]

    tool_name = choose_tool(
        subtask,
        state["used_tools"],
    )

    if tool_name is None:
        return {
            "selected_tool": "next",
            "current_subtask": subtask,
        }

    return {
        "selected_tool": tool_name,
        "current_subtask": subtask,
        "steps": [{
            "event": "tool_selected",
            "tool": tool_name,
            "subtask": subtask,
        }],
    }


def route_execution(state: AgentState):
    selected = state["selected_tool"]

    if selected == "finish":
        return "finish"

    if selected == "next":
        return "next"

    return "execute"


def execute_tool_node(state: AgentState):
    tool_name = state["selected_tool"]
    subtask = state["current_subtask"]

    try:
        tool = ToolRegistry.get(tool_name)
        result = str(tool.fn(subtask))

        failed = is_failure(result)

        finding = {
            "tool": tool_name,
            "subtask": subtask,
            "result": result,
            "success": not failed,
        }

        return {
            "findings": [finding],
            "used_tools": state["used_tools"] + [tool_name],
            "steps": [{
                "event": "tool_execution",
                **finding,
            }],
            "error": "",
        }

    except Exception as exc:
        return {
            "used_tools": state["used_tools"] + [tool_name],
            "error": str(exc),
            "steps": [{
                "event": "tool_error",
                "tool": tool_name,
                "error": str(exc),
            }],
        }


def after_execution(state: AgentState):
    last = state["findings"][-1] if state["findings"] else None

    if last and last["success"]:
        return "next"

    if len(state["used_tools"]) < MAX_RETRIES + 1:
        return "retry"

    return "next"


def advance_node(state: AgentState):
    return {
        "current_index": state["current_index"] + 1,
        "used_tools": [],
        "error": "",
    }


def synthesis_node(state: AgentState, synthesize_fn=None):
    findings = state["findings"]

    findings_text = "\n\n".join(
        f"[{item['tool']}]\n{item['result']}"
        for item in findings
        if item["success"]
    )

    if not findings_text:
        answer = (
            "I could not find sufficient information "
            "to answer this question."
        )
    elif synthesize_fn is None:
        answer = findings_text
    else:
        prompt = SYNTHESIS_PROMPT.format(
            conversation="",
            memory="",
            query=state["query"],
            findings=findings_text,
        )

        try:
            answer = synthesize_fn(prompt)
        except Exception as exc:
            answer = findings_text

    elapsed = round(time.time() - state["started_at"], 3)

    return {
        "answer": answer,
        "steps": [{
            "event": "final_answer",
            "elapsed_s": elapsed,
        }],
    }


def build_agent_graph(synthesize_fn=None, checkpointer=None):

    def synthesize(state):
        return synthesis_node(state, synthesize_fn)

    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("router", router_node)
    graph.add_node("execute", execute_tool_node)
    graph.add_node("advance", advance_node)
    graph.add_node("synthesize", synthesize)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "router")

    graph.add_conditional_edges(
        "router",
        route_execution,
        {
            "execute": "execute",
            "next": "advance",
            "finish": "synthesize",
        },
    )

    graph.add_conditional_edges(
        "execute",
        after_execution,
        {
            "retry": "router",
            "next": "advance",
        },
    )

    graph.add_edge("advance", "router")
    graph.add_edge("synthesize", END)

    return graph.compile(checkpointer=checkpointer)


class LangGraphAgent:

    def __init__(
        self,
        synthesize_fn=None,
        checkpointer=None,
    ):
        self.graph = build_agent_graph(
            synthesize_fn=synthesize_fn,
            checkpointer=checkpointer,
        )

    def run(self, query: str) -> dict:
        trace_id = str(uuid.uuid4())

        initial_state = {
            "query": query,
            "plan": [],
            "current_index": 0,
            "current_subtask": "",
            "selected_tool": "",
            "used_tools": [],
            "findings": [],
            "steps": [],
            "answer": "",
            "error": "",
            "started_at": time.time(),
            "trace_id": trace_id,
        }

        started = time.time()

        result = self.graph.invoke(initial_state)

        elapsed = round(time.time() - started, 3)

        return {
            "answer": result["answer"],
            "trace_id": trace_id,
            "steps": result["steps"],
            "findings": result["findings"],
            "elapsed_s": elapsed,
        }
