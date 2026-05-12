import json
import logging
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.documents import Document

from language_models import gpt_4o
from parsers import (
    answer_generator_output_parser,
    context_grader_output_parser,
    query_rewriter_output_parser,
)
from prompt_templates import (
    answer_generator_prompt,
    context_grader_prompt,
    query_rewriter_prompt,
)
from retrievers import AutoResponseRetriever, IncidentSolutionMatchingRetriever

logger = logging.getLogger(__name__)

MAX_TURNS = 3


@dataclass(kw_only=True)
class Query:
    qid: str | None
    case_title: str
    case_description: str
    case_component: str | None
    clean_title: str
    clean_description: str
    clean_component: str | None
    case_product: str | None
    valid_solutions: list[str] | None


@dataclass(kw_only=True)
class RouterResponse:
    customer_prompt: str
    agent_output: str
    recommendations: list[Document]


class Router:
    query: Query
    pseudo_relevance_feedback_top3: str
    answer: str
    customer_feedback: str
    initial_query: str
    rewritten_query: str

    def __init__(self, query: Query):
        self.query = query
        self.reset()

        # TODO: implement?
        # self.router_runnable = router_prompt | gpt_4o | router_output_parser
        self.auto_response_retriever = AutoResponseRetriever()
        self.context_grader_runnable = (
            # FIXME: switched to GPT-4o since Llama doesn't work atm
            # context_grader_prompt | llama_8b_instruct | context_grader_output_parser
            context_grader_prompt
            | gpt_4o
            | context_grader_output_parser
        )
        self.query_rewriter_runnable = (
            query_rewriter_prompt | gpt_4o | query_rewriter_output_parser
        )
        self.ism_retriever = IncidentSolutionMatchingRetriever()
        # TODO: implement?
        # self.ism_rag_tool = IncidentSolutionMatchingRAGTool()
        self.answer_generator_runnable = (
            # FIXME: switched to GPT-4o since Llama doesn't work atm
            # answer_generator_prompt | llama_8b_instruct | answer_generator_output_parser
            answer_generator_prompt
            | gpt_4o
            | answer_generator_output_parser
        )

    def reset(self):
        # self.messages = []  # FIXME: doesn't seem like this is currently used?
        self.pseudo_relevance_feedback_top3 = ""
        self.answer = ""
        self.customer_feedback = ""
        self.initial_query = self.query.clean_title + self.query.clean_description
        self.rewritten_query = ""

    def route(self, callback_customer: Callable[[RouterResponse], str]):
        for num_turns in range(MAX_TURNS):
            self.reset()

            if num_turns == 0:
                is_confident = self.auto_response()
                if not is_confident:
                    continue
            elif num_turns >= 1:
                if num_turns >= 2:
                    self.query_rewriter()

                is_relevant = self.incident_solution_matching()
                if not is_relevant:
                    continue

                self.answer_generator()

            self.customer_feedback = callback_customer(
                RouterResponse(
                    customer_prompt="Does the following resolve your case?",
                    agent_output=self.answer,
                    recommendations=self.documents,
                )
            )
            is_resolved = self.customer()
            if is_resolved:
                break
        else:
            logger.info("--- ROUTE TO end ---")

    def auto_response(self) -> bool:
        logger.info("--- ROUTE TO auto_response ---")

        logger.info(f"Input: {self.query}")
        self.documents = self.auto_response_retriever.invoke(
            json.dumps(vars(self.query))
        )
        if len(self.documents) == 0:
            logger.info("No documents retrieved.")
        else:
            for i, document in enumerate(self.documents):
                logger.info(f"Document {i}: {document}")

        is_confident = len(self.documents) != 0
        logger.info(
            f"AUTO RESPONSE DECISION: {'HIGH' if is_confident else 'LOW'} CONFIDENCE"
        )
        return is_confident

    def query_rewriter(self):
        logger.info("--- ROUTE TO query_rewriter ---")

        msg = {
            "case_title": self.query.case_title,
            "case_description": self.query.case_description,
            "context": self.pseudo_relevance_feedback_top3,
        }
        logger.info(f"Input: {msg}")
        rewritten_query = self.query_rewriter_runnable.invoke(msg)
        logger.info(f"Rewritten Query: {rewritten_query}")

        self.query.case_description += rewritten_query
        self.rewritten_query = self.query.case_description

    def incident_solution_matching(self) -> bool:
        logger.info("--- ROUTE TO incident_solution_matching ---")

        logger.info(f"Input: {self.query}")
        self.documents = self.ism_retriever.invoke(json.dumps(vars(self.query)))
        self.pseudo_relevance_feedback_top3 = "\n".join(
            [
                f"Document {i+1}: {doc.page_content}"
                for i, doc in enumerate(self.documents[:3])
            ]
        )
        documents = [
            {
                "title": doc.page_content.lower().strip().split(":")[1][:-9],
                "summary": doc.page_content.lower().strip().split(":")[2][:-11],
                "resolution": doc.page_content.lower().strip().split(":")[3],
            }
            for doc in self.documents
        ]
        if len(self.documents) == 0:
            logger.info("No documents retrieved.")
        else:
            for i, document in enumerate(documents):
                logger.info(f"Document {i}: {document}")

        relevances = [
            self.context_grader_runnable.invoke(
                {
                    "case_title": self.query.case_title,
                    "case_description": self.query.case_description,
                    "doc_title": doc["title"],
                    "doc_summary": doc["summary"],
                    "doc_resolution": doc["resolution"],
                }
            )
            for doc in documents
        ]
        logger.info(f"Relevances: {relevances}")

        is_relevant = "<yes>" in relevances
        logger.info(
            f"CONTEXT GRADER DECISION: {'RELEVANT' if is_relevant else 'NOT RELEVANT'}"
        )
        return is_relevant

    def answer_generator(self):
        msg = {
            "case_title": self.query.clean_title,
            "case_description": self.query.clean_description,
            "context": self.pseudo_relevance_feedback_top3,
        }
        logger.info(f"Input: {msg}")
        self.answer = self.answer_generator_runnable.invoke(msg)

    def customer(self) -> bool:
        logger.info("--- ROUTE TO customer ---")

        logger.info(f"Customer Feedback: {self.customer_feedback}")

        is_resolved = self.customer_feedback.lower() == "yes"
        logger.info(
            f"CUSTOMER DECISION: {'RESOLVED' if is_resolved else 'NOT RESOLVED'}"
        )
        return is_resolved
