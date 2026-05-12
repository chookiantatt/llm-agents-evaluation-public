from typing import Literal

from langgraph.constants import END

from language_models import gpt_4o  # , llama_8b_instruct
from parsers import context_grader_output_parser, router_output_parser
from prompt_templates import context_grader_prompt, router_prompt
from retrievers import AutoResponseRetriever


class Edges:
    def __init__(self):
        self.router_runnable = router_prompt | gpt_4o | router_output_parser
        # self.context_grader_runnable = (
        #     context_grader_prompt | llama_8b_instruct | context_grader_output_parser
        # )
        self.context_grader_runnable = (
            context_grader_prompt | gpt_4o | context_grader_output_parser
        )
        self.auto_response_retriever = AutoResponseRetriever()

    def decide_route(
        self, state
    ) -> Literal["auto_response", "query_rewriter", "incident_solution_matching", END]:
        prev_node = state["prev_node"]
        n_turns = state["n_turns"]

        if n_turns == 3:
            print("\n\n---ROUTER DECISION: ROUTE TO end---\n\n")
            return END
        elif prev_node == "start" and n_turns == 0:
            print("\n\n---ROUTER DECISION: ROUTE TO auto_response---\n\n")
            return "auto_response"
        elif n_turns == 1:
            print("\n\n---ROUTER DECISION: ROUTE TO incident_solution_matching---\n\n")
            return "incident_solution_matching"
        elif n_turns >= 2:
            print("\n\n---ROUTER DECISION: ROUTE TO query_rewriter---\n\n")
            return "query_rewriter"

    def decide_confidence(self, state) -> Literal["confident", "not_confident"]:
        query = state["query"]

        documents = self.auto_response_retriever.invoke(query)

        if len(documents) != 0:
            print(
                "\n\n---AUTO RESPONSE CONFIDENCE DECISION: HIGH CONFIDENCE, ROUTE TO customer---\n\n"
            )
            return "confident"
        else:
            print(
                "\n\n---AUTO RESPONSE CONFIDENCE DECISION: LOW CONFIDENCE, ROUTE TO router---\n\n"
            )
            return "not_confident"

    def decide_relevance(self, state) -> Literal["relevant", "not_relevant"]:
        case_title = state["case_title"]
        case_description = state["case_description"]
        documents = state["documents"]

        documents = [
            {
                "title": doc.page_content.lower().strip().split(":")[1][:-9],
                "summary": doc.page_content.lower().strip().split(":")[2][:-11],
                "resolution": doc.page_content.lower().strip().split(":")[3],
            }
            for doc in documents
        ]

        relevances = [
            self.context_grader_runnable.invoke(
                {
                    "case_title": case_title,
                    "case_description": case_description,
                    "doc_title": doc["title"],
                    "doc_summary": doc["summary"],
                    "doc_resolution": doc["resolution"],
                }
            )
            for doc in documents
        ]

        if "<yes>" in relevances:
            print(
                "\n\n---CONTEXT GRADER DECISION: RELEVANT, ROUTE TO answer_generator---\n\n"
            )
            return "relevant"
        else:
            print(
                "\n\n---CONTEXT GRADER DECISION: NOT RELEVANT, ROUTE TO router---\n\n"
            )
            return "not_relevant"

    def decide_resolution(self, state) -> Literal["resolved", "not_resolved"]:
        customer_feedback = state["customer_feedback"]

        print(customer_feedback)

        if customer_feedback.lower() == "yes":
            print("\n\n---CUSTOMER DECISION: RESOLVED, ROUTE TO end---\n\n")
            return "resolved"
        else:
            print("\n\n---CUSTOMER DECISION: NOT RESOLVED, ROUTE TO router---\n\n")
            return "not_resolved"
