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

AUTO_RESPONSE_USER = os.environ.get("AUTO_RESPONSE_USER")
AUTO_RESPONSE_PASSWORD = os.environ.get("AUTO_RESPONSE_PASSWORD")


class AutoResponseTool(BaseTool):
    """
    Auto Response Retriever that makes API request to ISM-Auto-Response
    """

    name: str = "Auto Response"
    description: str = "Automatically recommend a solution if there is high confidence"
    args_schema: type[BaseModel] = CaseQuery

    auto_response_svc: str = f"""
    https://{AUTO_RESPONSE_USER}:{AUTO_RESPONSE_PASSWORD}@your-auto-response-host.example.com/auto-response
    """
    sf_identifier: str = "SuccessFactors"
    procurement_identifier: tuple = ("BNS-ARI", "SBN", "S2P", "BNS-FG")
    s4h_identifier: tuple = ("X4BC", "S4_1C", "S4_PC")
    confidence_level: int = 50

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

        if "case_product" not in query_json.keys():
            raise KeyError("case_product not in query")

        if self.sf_identifier not in query_json["case_product"] or not query_json[
            "case_component"
        ].startswith(self.procurement_identifier):
            raise AssertionError("case is not supported by auto response")

        query = {
            "queryId": query_json["qid"],
            "title": query_json["case_title"],
            "problemDescription": query_json["case_description"],
            "component": query_json["case_component"],
            "leadingProduct": query_json["case_product"],
            "systemRole": "",
            "confidenceLevel": self.confidence_level,
        }

        resp = requests.post(
            self.auto_response_svc, json=query, verify=CERTIFICATE, timeout=60
        )
        resp_json = resp.json()

        if "high_confidence_recommendations" not in resp_json.keys():
            return []
        else:
            documents = [
                Document(
                    page_content=f"""
                    'Title': '{response["title"]}',
                    'Summary': '{response["summary"]}',
                    'Resolution': '{response["additional_fields"]["resolution"]}'
                    """,
                    metadata={"solution_nr": response["nr"]},
                )
                for response in resp_json["high_confidence_recommendations"]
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

        if "case_product" not in query_json.keys():
            raise KeyError("case_product not in query")

        if self.sf_identifier not in query_json["case_product"] or not query_json[
            "case_component"
        ].startswith(self.procurement_identifier):
            raise AssertionError("case is not supported by auto response")

        query = {
            "queryId": query_json["qid"],
            "title": query_json["case_title"],
            "problemDescription": query_json["case_description"],
            "component": query_json["case_component"],
            "leadingProduct": query_json["case_product"],
            "systemRole": "",
            "confidenceLevel": self.confidence_level,
        }

        async with httpx.AsyncClient(verify=CERTIFICATE, timeout=None) as client:
            resp = await client.post(self.auto_response_svc, data=json.dumps(query))
            resp_json = resp.json()

        if "high_confidence_recommendations" not in resp_json.keys():
            return []
        else:
            documents = [
                Document(
                    page_content=f"""
                    'Title': '{response["title"]}',
                    'Summary': '{response["summary"]}',
                    'Resolution': '{response["additional_fields"]["resolution"]}'
                    """,
                    metadata={"solution_nr": response["nr"]},
                )
                for response in resp_json["high_confidence_recommendations"]
            ]

            return documents
