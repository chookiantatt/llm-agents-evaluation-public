import ast
import json

from langgraph.types import interrupt

from language_models import gpt_4o, llama_8b_instruct
from parsers import answer_generator_output_parser, query_rewriter_output_parser
from prompt_templates import answer_generator_prompt, query_rewriter_prompt
from retrievers import IncidentSolutionMatchingRetriever
from tools import IncidentSolutionMatchingRAGTool


class Nodes:
    def __init__(self):
        self.query_rewriter_runnable = (
            query_rewriter_prompt | gpt_4o | query_rewriter_output_parser
        )
        self.answer_generator_runnable = (
            answer_generator_prompt | llama_8b_instruct | answer_generator_output_parser
        )
        self.ism_retriever = IncidentSolutionMatchingRetriever()
        self.ism_rag_tool = IncidentSolutionMatchingRAGTool()

    def router(self, state):
        update = state

        if "prev_node" not in state.keys():
            update["messages"] = []
            update["documents"] = []
            update["pseudo_relevance_feedback_top3"] = ""
            update["answer"] = ""
            update["customer_feedback"] = ""
            query_json = ast.literal_eval(state["query"])
            update.update(query_json)
            update["initial_query"] = (
                query_json["clean_title"] + query_json["clean_description"]
            )
            update["rewritten_query"] = ""
            update["n_turns"] = 0
            update["prev_node"] = "start"
        else:
            update["n_turns"] += 1
            update["prev_node"] = "router"

        return update

    def query_rewriter(self, state):
        case_title = state["clean_title"]
        case_description = state["clean_description"]
        context = state["pseudo_relevance_feedback_top3"]
        query = state["query"]
        query_json = ast.literal_eval(query)

        msg = {
            "case_title": case_title,
            "case_description": case_description,
            "context": context,
        }

        rewritten_query = self.query_rewriter_runnable.invoke(msg)

        query_json["case_description"] += rewritten_query
        new_query = json.dumps(query_json)

        update = {
            "query": new_query,
            "rewritten_query": query_json["case_description"],
            "prev_node": "query_rewriter",
        }

        return update

    def context_grader(self, state):
        update = {"prev_node": "context_grader"}
        return update

    def answer_generator(self, state):
        case_title = state["clean_title"]
        case_description = state["clean_description"]
        context = state["pseudo_relevance_feedback_top3"]

        msg = {
            "case_title": case_title,
            "case_description": case_description,
            "context": context,
        }

        answer = self.answer_generator_runnable.invoke(msg)

        update = {"answer": answer, "prev_node": "answer_generator"}

        return update

    def incident_solution_matching(self, state):
        query = state["query"]

        documents = self.ism_retriever.invoke(query)

        prf = "\n".join(
            [
                f"Document {i+1}: {doc.page_content}"
                for i, doc in enumerate(documents[:3])
            ]
        )

        update = {
            "documents": documents,
            "pseudo_relevance_feedback_top3": prf,
            "prev_node": "incident_solution_matching",
        }

        return update

    def incident_solution_matching_rag(self, state):
        # TODO: Integrate ISM RAG

        # query = state["query"]

        # answer = self.ism_rag_tool.run(query)

        update = {"prev_node": "incident_solution_matching_rag"}

        return update

    def auto_response(self, state):
        update = {"prev_node": "auto_response"}
        return update

    def customer(self, state):
        customer_feedback = interrupt(
            {
                "customer_prompt": "Does the following resolve your case?",
                "agent_output": state["answer"],
                "recommendations": state["documents"],
            }
        )

        update = {
            "customer_feedback": customer_feedback["feedback"],
            "prev_node": "customer",
        }

        return update
