import ast
import json
import os

import httpx
import requests
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_types import CaseQuery, Document

load_dotenv()

CERTIFICATE = (
    "/etc/ssdl-ca-certs/tls.crt"
    if os.path.isfile("/etc/ssdl-ca-certs/tls.crt")
    else False
)


class IncidentSolutionMatchingTool(BaseTool):
    """
    ISM Retriever that makes API requests to ISM-core-ES
    """

    name: str = "ISM"
    description: str = "Recommendation System"
    args_schema: type[BaseModel] = CaseQuery

    ism_svc: str = "http://your-ism-core-host.cluster.local"
    ranking_mode: str = "semantic"
    extra_soln_fields: list = ["resolution"]
    clean_text: str = True
    top_k: int = 10

    def _run(self, query: str, async_run: bool = False) -> list[Document]:

        if async_run:
            return self._arun(query)

        query_json = ast.literal_eval(query)

        if not isinstance(query_json, dict):
            raise TypeError("input query must be a dict")

        if "qid" not in query_json.keys():
            raise KeyError("query id, qid not in query")

        if "case_title" not in query_json.keys():
            raise KeyError("case_title not in query")

        if "case_description" not in query_json.keys():
            raise KeyError("case_description not in query")

        if "case_component" not in query_json.keys():
            raise KeyError("case_component not in query")

        query = {
            "incident_title": query_json["case_title"],
            "problem_description": query_json["case_description"],
            "incident_component": query_json["case_component"],
            "infodocs2skip": [query_json["qid"]],
            "ranking_mode": self.ranking_mode,
            "extra_soln_fields": self.extra_soln_fields,
            "clean_text": self.clean_text,
            "top_k": self.top_k,
        }

        resp = requests.post(self.ism_svc, json=query, verify=CERTIFICATE, timeout=60)
        resp_json = resp.json()

        documents = [
            Document(
                page_content=f"""
                'Title': '{response["title"]}',
                'Summary': '{response["summary"]}',
                'Resolution': '{response["additional_fields"]["resolution"]}'
                """,
                metadata={"solution_nr": response["nr"]},
            )
            for response in resp_json["results"]
        ]

        return documents

    # CrewAI does not have separate abstractmethod for async, it checks if _run is coroutine and executes it async if it is.
    # To run this function, set async_run=True in _run method call.
    async def _arun(self, query: str) -> list[Document]:

        query_json = ast.literal_eval(query)

        if not isinstance(query_json, dict):
            raise TypeError("input query must be a dict")

        if "qid" not in query_json.keys():
            raise KeyError("query id, qid not in query")

        if "case_title" not in query_json.keys():
            raise KeyError("case_title not in query")

        if "case_description" not in query_json.keys():
            raise KeyError("case_description not in query")

        if "case_component" not in query_json.keys():
            raise KeyError("case_component not in query")

        query = {
            "incident_title": query_json["case_title"],
            "problem_description": query_json["case_description"],
            "incident_component": query_json["case_component"],
            "infodocs2skip": [query_json["qid"]],
            "ranking_mode": self.ranking_mode,
            "extra_soln_fields": self.extra_soln_fields,
            "clean_text": self.clean_text,
            "top_k": self.top_k,
        }

        async with httpx.AsyncClient(verify=CERTIFICATE, timeout=None) as client:
            resp = await client.post(self.ism_svc, data=json.dumps(query))
            resp_json = resp.json()

        documents = [
            Document(
                page_content=f"""
                'Title': '{response["title"]}',
                'Summary': '{response["summary"]}',
                'Resolution': '{response["additional_fields"]["resolution"]}'
                """,
                metadata={"solution_nr": response["nr"]},
            )
            for response in resp_json["results"]
        ]

        return documents
