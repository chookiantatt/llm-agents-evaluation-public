# Implement LlamaIndex here
import json
import logging
from typing import Any

from langchain_core.documents import Document
from llama_index.core.workflow import Workflow, step
from llama_index.core.workflow.events import Event, StartEvent, StopEvent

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


# Initialize events
class QueryEvent(Event):
    query: dict[str, Any]


class DocumentsEvent(Event):
    query: dict[str, Any]
    documents: list[Document]


class RewrittenQueryEvent(Event):
    query: dict[str, Any]
    rewritten_query: str


class AnswerEvent(Event):
    query: dict[str, Any]
    answer: str
    documents: list[Document]


class FeedbackEvent(Event):
    query: dict[str, Any]
    answer: str
    documents: list[Document]
    feedback: str


# Main class
class AgenticRAGWorkflow(Workflow):
    def __init__(self):
        super().__init__()
        self.max_attempts = 3
        self.attempt_count = 0
        self.first_attempt = True
        self.logger = logging.getLogger(__name__)

        self.auto_response_retriever = AutoResponseRetriever()
        self.context_grader_runnable = (
            context_grader_prompt | gpt_4o | context_grader_output_parser
        )
        self.query_rewriter_runnable = (
            query_rewriter_prompt | gpt_4o | query_rewriter_output_parser
        )
        self.ism_retriever = IncidentSolutionMatchingRetriever()
        self.answer_generator_runnable = (
            answer_generator_prompt | gpt_4o | answer_generator_output_parser
        )
        self.llm = gpt_4o

    @step
    async def start(self, ev: StartEvent) -> QueryEvent:
        """
        Initial step that creates a QueryEvent from the start event.
        """
        if hasattr(self, "query") and self.query:
            print(f"[Start] Starting workflow with query: {self.query}")
            return QueryEvent(query=self.query)
        else:
            raise ValueError("Workflow requires a query to be set")

    @step
    async def start_query(self, ev: QueryEvent) -> AnswerEvent | RewrittenQueryEvent:
        """
        First entry always startswith auto response
        """
        self.logger.info(f"[Start Query] Received query: {ev.query}")
        self.first_attempt = False
        return await self.auto_response(ev)

    @step
    async def auto_response(
        self, ev: QueryEvent
    ) -> DocumentsEvent | RewrittenQueryEvent:
        """
        Call auto response service once only
        """
        self.logger.info("--- ROUTE TO auto_response ---")
        print(f"Input query: {ev.query}")

        documents = self.auto_response_retriever.invoke(json.dumps(ev.query))

        if documents:
            for i, document in enumerate(documents):
                self.logger.info(f"AutoResponse Document {i}: {document}")
            return await self.answer_generator(
                DocumentsEvent(query=ev.query, documents=documents)
            )

        self.logger.info("No auto response found. Redirecting to ISM.")
        return await self.incident_solution_matching(ev)

    @step
    async def query_rewriter(self, ev: QueryEvent) -> AnswerEvent:
        """
        Rewrite the query and pass to ISM service.
        """
        self.logger.info("--- ROUTE TO query_rewriter ---")
        self.attempt_count += 1

        if self.attempt_count > self.max_attempts:
            return StopEvent(result="Max attempts reached. Unable to resolve.")

        msg = {
            "case_title": self.query.get("case_title"),
            "case_description": self.query.get("case_description"),
            "context": self.query.get("pseudo_relevance_feedback_top3"),
        }
        self.logger.info(f"Original query: \n {msg}")
        rewritten_query = self.query_rewriter_runnable.invoke(msg)
        self.logger.info(f"Rewritten Query: \n {rewritten_query}")

        updated_query = ev.query.copy()
        updated_query["case_description"] = (
            ev.query.get("case_description", "") + rewritten_query
        )
        self.query = updated_query

        return await self.incident_solution_matching(QueryEvent(query=updated_query))

    @step
    async def incident_solution_matching(
        self, ev: DocumentsEvent | RewrittenQueryEvent
    ) -> AnswerEvent | RewrittenQueryEvent:
        """
        Call ISM Service
        """
        self.logger.info("--- ROUTE TO incident_solution_matching ---")

        query = ev.query
        documents = self.ism_retriever.invoke(json.dumps(query))

        if not documents:
            self.logger.info(
                "No documents retrieved from ISM. Going back to Query Rewriter."
            )
            return await self.query_rewriter(QueryEvent(query=query))

        self.pseudo_relevance_feedback_top3 = "\n".join(
            [
                f"Document {i+1}: {doc.page_content}"
                for i, doc in enumerate(documents[:3])
            ]
        )

        # Parse documents to extract title, summary, resolution
        parsed_documents = []
        for doc in documents:
            try:
                parts = doc.page_content.lower().strip().split(":")
                parsed_doc = {
                    "title": parts[1][:-9] if len(parts) > 1 else "",
                    "summary": parts[2][:-11] if len(parts) > 2 else "",
                    "resolution": parts[3] if len(parts) > 3 else "",
                }
                parsed_documents.append(parsed_doc)
            except Exception as e:
                self.logger.error(f"Error parsing document: {e}")
                continue

        relevances = [
            self.context_grader_runnable.invoke(
                {
                    "case_title": self.query.get("case_title"),
                    "case_description": self.query.get("case_description"),
                    "doc_title": doc["title"],
                    "doc_summary": doc["summary"],
                    "doc_resolution": doc["resolution"],
                }
            )
            for doc in parsed_documents
        ]

        self.logger.info(f"Relevances: {relevances}")

        # If any document is relevant, generate answer
        if "<yes>" in relevances:
            self.logger.info("CONTEXT GRADER DECISION: RELEVANT")
            return await self.answer_generator(
                DocumentsEvent(query=query, documents=documents)
            )
        else:
            self.logger.info("CONTEXT GRADER DECISION: NOT RELEVANT")
            return await self.query_rewriter(QueryEvent(query=query))

    @step
    async def answer_generator(self, ev: DocumentsEvent) -> AnswerEvent:
        """
        Generate answer based on retrieved documents.
        """
        self.logger.info("--- ROUTE TO answer_generator ---")

        msg = {
            "case_title": self.query.get("case_title"),
            "case_description": self.query.get("case_description"),
            "context": self.pseudo_relevance_feedback_top3,
        }
        self.logger.info(f"Input: {msg}")
        answer = self.answer_generator_runnable.invoke(msg)

        self.logger.info(f"Generated answer: {self.answer}")

        return AnswerEvent(
            query=ev.query, answer=answer.strip(), documents=ev.documents
        )

    @step
    async def get_feedback(self, ev: AnswerEvent) -> FeedbackEvent:
        """
        Get feedback from user on generated answer.
        """
        self.logger.info("--- ROUTE TO get_feedback ---")

        # Display answer to user and get feedback
        print("\n" + "=" * 80)
        print("GENERATED ANSWER:")
        print(ev.answer)
        print("=" * 80)

        feedback = input("\nDoes this resolve your case? (yes/no): ").strip().lower()
        while feedback not in ["yes", "no"]:
            feedback = input("Please enter either 'yes' or 'no': ").strip().lower()

        return FeedbackEvent(
            query=ev.query, answer=ev.answer, documents=ev.documents, feedback=feedback
        )

    @step
    async def handle_feedback(
        self, ev: FeedbackEvent
    ) -> StopEvent | RewrittenQueryEvent:
        """
        Handle user feedback and determine next steps.
        """
        self.logger.info(f"Customer Feedback: {ev.feedback}")

        if ev.feedback == "yes":
            self.logger.info("CUSTOMER DECISION: RESOLVED")
            return StopEvent(result=f"Case resolved. Final answer: {ev.answer}")
        else:
            self.logger.info("CUSTOMER DECISION: NOT RESOLVED")
            # Reset first attempt flag for next round
            self.first_attempt = False
            # Go back to query rewriting
            return await self.query_rewriter(QueryEvent(query=ev.query))
