from __future__ import annotations
from typing import Any
try:
    from langgraph.graph import StateGraph, START, END
except ImportError:
    StateGraph = None
from .state import AgentState

# The service contains the deterministic orchestration. This graph wrapper makes
# the API explicit and is the extension point for durable checkpointers in deployment.
def build_graph(service):
    if StateGraph is None:
        return None
    async def run_service(state: AgentState) -> dict[str, Any]:
        response=await service.handle(state["query_request"])
        return {"query_response":response}
    graph=StateGraph(dict)
    graph.add_node("controlled_formulary_workflow",run_service)
    graph.add_edge(START,"controlled_formulary_workflow")
    graph.add_edge("controlled_formulary_workflow",END)
    return graph.compile()
