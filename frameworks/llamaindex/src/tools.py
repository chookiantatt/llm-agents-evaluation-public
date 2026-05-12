import ast
import json
import os

import httpx
import requests
from dotenv import load_dotenv
from langchain.callbacks.manager import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

load_dotenv()

CERTIFICATE = (
    "/etc/ssdl-ca-certs/tls.crt"
    if os.path.isfile("/etc/ssdl-ca-certs/tls.crt")
    else False
)

ISM_RAG_USER = os.environ.get("ISM_RAG_USER")
ISM_RAG_PASSWORD = os.environ.get("ISM_RAG_PASSWORD")


class CaseQuery(BaseModel):
    query: str = Field(
        description="customer case query containing title and description"
    )


class IncidentSolutionMatchingRAGTool(BaseTool):
    """
    ISM RAG Tool that makes API request to answer given user query.
    """

    name: str = "incident_solution_matching_rag"
    description: str = (
        "ISM RAG Tool that makes API request to generate answer given user query"
    )
    args_schema: type[BaseModel] = CaseQuery

    ism_rag_svc: str = (
        "https://your-ism-rag-host.example.com/generate"
    )
    model_solution_picking: str = "GPT4o"
    model_answer_generation: str = "GPT4o"
    llm_note_selection: bool = True
    doc_type: str = "note/kba"
    benchmark: bool = (True,)
    threshold: int = (60,)
    custom_prompt_template: dict = {
        "system_content": """
        You are a customer support assistant. Based on the following issue descriptions and SAP Notes Resolution, generate a detailed solution summary.
        """,
        "user_content": """
        Here is the SAP Notes and KBAs: {context}
        """,
        "assistant_content": """
        Now, for the issue, generate a detailed summarization of resolution using the provided SAP Notes and KBAs.
        """,
    }

    def _run(
        self, query: str, run_manager: CallbackManagerForToolRun | None = None
    ) -> str:

        query_json = ast.literal_eval(query)

        if not isinstance(query_json, dict):
            raise TypeError("input query must be a dict")

        if "case_title" not in query_json.keys():
            raise KeyError("case_title not in query")

        if "case_description" not in query_json.keys():
            raise KeyError("case_description not in query")

        if "case_component" not in query_json.keys():
            raise KeyError("case_component not in query")

        query = {
            "query_title": query_json["case_title"],
            "query_description": query_json["case_description"],
            "query_component": query_json["case_component"],
            "doc_type": self.doc_type,
            "model_solution_picking": self.model_solution_picking,
            "model_answer_generation": self.model_answer_generation,
            "llm_note_selection": self.llm_note_selection,
            "custom_prompt_template": self.custom_prompt_template,
            "benchmark": self.benchmark,
            "threshold": self.threshold,
        }

        with requests.post(
            self.ism_rag_svc,
            json=query,
            auth=(ISM_RAG_USER, ISM_RAG_PASSWORD),
            verify=CERTIFICATE,
            timeout=60,
        ) as resp:
            answer = resp.json()

        return answer

    async def _arun(
        self, query: str, run_manager: AsyncCallbackManagerForToolRun | None = None
    ) -> str:

        query_json = ast.literal_eval(query)

        if not isinstance(query_json, dict):
            raise TypeError("input query must be a dict")

        if "case_title" not in query_json.keys():
            raise KeyError("case_title not in query")

        if "case_description" not in query_json.keys():
            raise KeyError("case_description not in query")

        if "case_component" not in query_json.keys():
            raise KeyError("case_component not in query")

        query = {
            "query_title": query_json["case_title"],
            "query_description": query_json["case_description"],
            "query_component": query_json["case_component"],
            "doc_type": self.doc_type,
            "model_solution_picking": self.model_solution_picking,
            "model_answer_generation": self.model_answer_generation,
            "llm_note_selection": self.llm_note_selection,
            "custom_prompt_template": self.custom_prompt_template,
            "benchmark": self.benchmark,
            "threshold": self.threshold,
        }

        async with httpx.AsyncClient(verify=CERTIFICATE, timeout=60) as client:
            resp = await client.post(
                self.ism_rag_svc,
                data=json.dumps(query),
                auth=(ISM_RAG_USER, ISM_RAG_PASSWORD),
            )
            answer = resp.json()

        return answer
