from edges import Edges

# from langchain_core.messages import BaseMessage # TODO: Integrate BaseMessages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from nodes import Nodes
from state import AgentState


class Graph:
    def __init__(self):
        nodes = Nodes()
        edges = Edges()

        # Instantiate Graph
        graph = StateGraph(AgentState)

        # Set Nodes
        graph.add_node("router", nodes.router)
        graph.add_node("auto_response", nodes.auto_response)
        graph.add_node("incident_solution_matching", nodes.incident_solution_matching)
        graph.add_node(
            "incident_solution_matching_rag", nodes.incident_solution_matching_rag
        )
        graph.add_node("query_rewriter", nodes.query_rewriter)
        graph.add_node("context_grader", nodes.context_grader)
        graph.add_node("answer_generator", nodes.answer_generator)
        graph.add_node("customer", nodes.customer)

        # Set Edges
        graph.add_edge(START, "router")
        graph.add_conditional_edges(
            "router",
            edges.decide_route,
            {
                "auto_response": "auto_response",
                "query_rewriter": "query_rewriter",
                "incident_solution_matching": "incident_solution_matching",
                "end": END,
            },
        )
        graph.add_conditional_edges(
            "auto_response",
            edges.decide_confidence,
            {"confident": "customer", "not_confident": "router"},
        )
        graph.add_edge("query_rewriter", "incident_solution_matching")
        graph.add_edge("incident_solution_matching", "incident_solution_matching_rag")
        graph.add_edge("incident_solution_matching_rag", "context_grader")
        graph.add_conditional_edges(
            "context_grader",
            edges.decide_relevance,
            {"relevant": "answer_generator", "not_relevant": "router"},
        )
        graph.add_edge("answer_generator", "customer")
        graph.add_conditional_edges(
            "customer",
            edges.decide_resolution,
            {"resolved": END, "not_resolved": "router"},
        )

        # A checkpointer to save a snapshot of the graph state
        checkpointer = MemorySaver()

        # Compile Graph
        self.agent = graph.compile(checkpointer=checkpointer)
