import json
import logging
from dataclasses import dataclass

from haystack import Pipeline, component
from haystack.components.joiners import BranchJoiner
from langchain_core.documents import Document

# from language_models import gpt_4o, llama_8b_instruct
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


def get_pseudo_relevance_feedback_top3(documents: list[Document]) -> str:
    return "\n".join(
        [f"Document {i+1}: {doc.page_content}" for i, doc in enumerate(documents[:3])]
    )


@component
class QueryRouter:
    def __init__(self, max_turns: int):
        if max_turns < 1:
            raise AssertionError("max turns must be >= 1")
        self.max_turns = max_turns

    @component.output_types(
        auto_response=Query,
        incident_solution_matching=Query,
        query_rewriter=list[Document] | None,
        end=None,
    )
    def run(
        self, num_turns: int, input_query: Query, prev_documents: list[Document] | None
    ):
        if num_turns >= self.max_turns:
            return {"end": None}

        if num_turns == 0:
            return {"auto_response": input_query}
        elif num_turns == 1:
            return {"incident_solution_matching": input_query}
        elif num_turns >= 2:
            if prev_documents is None:
                raise ValueError(
                    "prev_documents should be a list of LangChain documents"
                )
            return {"query_rewriter": prev_documents}


@component
class AutoResponse:
    auto_response_retriever = AutoResponseRetriever()

    @component.output_types(is_confident=list[Document], is_not_confident=None)
    def run(self, query: Query):
        documents = self.auto_response_retriever.invoke(json.dumps(vars(query)))
        logger.debug(documents)

        is_confident = len(documents) > 0
        logger.info(
            f"AutoResponse decision: {'HIGH' if is_confident else 'LOW'} CONFIDENCE"
        )
        if is_confident:
            return {"is_confident": documents}
        else:
            return {"is_not_confident": None}


@component
class IncidentSolutionMatching:
    ism_retriever = IncidentSolutionMatchingRetriever()

    @component.output_types(documents=list[Document])
    def run(self, query: Query):
        documents = self.ism_retriever.invoke(json.dumps(vars(query)))
        logger.debug(documents)

        return {"documents": documents}


@component
class ContextGrader:
    context_grader_runnable = (
        # FIXME: switched to GPT-4o since Llama doesn't work atm
        # context_grader_prompt | llama_8b_instruct | context_grader_output_parser
        context_grader_prompt
        | gpt_4o
        | context_grader_output_parser
    )

    @component.output_types(is_relevant=list[Document], is_not_relevant=None)
    def run(self, input_query: Query, documents: list[Document]):
        relevances = [
            self.context_grader_runnable.invoke(
                {
                    "case_title": input_query.case_title,
                    "case_description": input_query.case_description,
                    "doc_title": doc.page_content.lower().strip().split(":")[1][:-9],
                    "doc_summary": doc.page_content.lower().strip().split(":")[2][:-11],
                    "doc_resolution": doc.page_content.lower().strip().split(":")[3],
                }
            )
            for doc in documents
        ]
        logger.debug(relevances)

        is_relevant = "<yes>" in relevances
        logger.info(
            f"ContextGrader decision: {'HIGH' if is_relevant else 'LOW'} RELEVANCE"
        )
        if is_relevant:
            return {"is_relevant": documents}
        else:
            return {"is_not_relevant": None}


@component
class AnswerGenerator:
    answer_generator_runnable = (
        # FIXME: switched to GPT-4o since Llama doesn't work atm
        # answer_generator_prompt | llama_8b_instruct | answer_generator_output_parser
        answer_generator_prompt
        | gpt_4o
        | answer_generator_output_parser
    )

    @component.output_types(answer=str)
    def run(self, input_query: Query, documents: list[Document]):
        msg = {
            "case_title": input_query.clean_title,
            "case_description": input_query.clean_description,
            "context": get_pseudo_relevance_feedback_top3(documents),
        }
        answer = self.answer_generator_runnable.invoke(msg)
        logger.debug(answer)

        return {"answer": answer}


@component
class QueryRewriter:
    query_rewriter_runnable = (
        query_rewriter_prompt | gpt_4o | query_rewriter_output_parser
    )

    @component.output_types(query=Query)
    def run(self, input_query: Query, prev_documents: list[Document] | None):
        if prev_documents is None:
            return {}

        msg = {
            "case_title": input_query.case_title,
            "case_description": input_query.case_description,
            "context": get_pseudo_relevance_feedback_top3(prev_documents),
        }
        rewritten_query = self.query_rewriter_runnable.invoke(msg)
        logger.debug(rewritten_query)

        input_query.case_description += rewritten_query
        return {"query": input_query}


@component
class CustomerFeedback:
    @component.output_types(
        customer_prompt=str, agent_output=str, recommendations=list[Document]
    )
    def run(self, answer: str | None, documents: list[Document]):
        return {
            "customer_prompt": "Does the following resolve your case?",
            "agent_output": answer,
            "recommendations": documents,
        }


def get_pipeline(max_turns: int = 3):
    pipeline = Pipeline()

    pipeline.add_component("query_router", QueryRouter(max_turns))
    pipeline.add_component("auto_response", AutoResponse())
    pipeline.add_component("query_rewriter", QueryRewriter())
    pipeline.add_component("query_joiner", BranchJoiner(Query))
    pipeline.add_component("incident_solution_matching", IncidentSolutionMatching())
    pipeline.add_component("context_grader", ContextGrader())
    pipeline.add_component("answer_generator", AnswerGenerator())
    pipeline.add_component("documents_joiner", BranchJoiner(list[Document]))
    pipeline.add_component("context_joiner", BranchJoiner(list[Document]))
    pipeline.add_component("customer_feedback", CustomerFeedback())

    pipeline.connect("query_router.auto_response", "auto_response.query")
    pipeline.connect("query_router.incident_solution_matching", "query_joiner")
    pipeline.connect("query_router.query_rewriter", "query_rewriter.prev_documents")

    pipeline.connect("auto_response.is_confident", "documents_joiner")

    pipeline.connect("query_rewriter.query", "query_joiner")
    pipeline.connect("query_joiner", "incident_solution_matching.query")

    pipeline.connect("incident_solution_matching.documents", "context_grader.documents")
    pipeline.connect("incident_solution_matching.documents", "documents_joiner")
    pipeline.connect("incident_solution_matching.documents", "context_joiner")
    pipeline.connect("context_grader.is_relevant", "answer_generator.documents")
    pipeline.connect("answer_generator.answer", "customer_feedback.answer")

    pipeline.connect("documents_joiner", "customer_feedback.documents")

    return pipeline
