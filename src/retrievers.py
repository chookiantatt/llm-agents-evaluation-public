import ast
import json
import os

import httpx
import requests
from dotenv import load_dotenv
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

load_dotenv()

CERTIFICATE = (
    "/etc/ssdl-ca-certs/tls.crt"
    if os.path.isfile("/etc/ssdl-ca-certs/tls.crt")
    else False
)

AUTO_RESPONSE_USER = os.environ.get("AUTO_RESPONSE_USER")
AUTO_RESPONSE_PASSWORD = os.environ.get("AUTO_RESPONSE_PASSWORD")


class IncidentSolutionMatchingRetriever(BaseRetriever):
    """
    ISM Retriever that makes API request to ISM-core-ES
    """

    ism_svc: str = "http://your-ism-core-host.cluster.local"
    ranking_mode: str = "semantic"
    extra_soln_fields: list = ["resolution"]
    clean_text: str = True
    top_k: int = 10

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        """
        Get relevant documents using ISM-core-ES service.
        """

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

        resp = requests.post(self.ism_svc, verify=CERTIFICATE, json=query, timeout=60)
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

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        """
        Async version of the _get_relevant_documents method.

        The default implementation by LangChain delegates to the synchronous _call method
        using the run_in_executor method from Runnables config. This method provides a
        true async implementation to override this behaviour and reduce overhead of using
        run_in_executor.
        """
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

        async with httpx.AsyncClient(verify=CERTIFICATE, timeout=60) as client:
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


class AutoResponseRetriever(BaseRetriever):
    """
    Auto Response Retriever that makes API request to ISM-Auto-Response
    """

    auto_response_svc: str = f"""
    https://{AUTO_RESPONSE_USER}:{AUTO_RESPONSE_PASSWORD}@your-auto-response-host.example.com/auto-response
    """
    sf_identifier: str = "SuccessFactors"
    procurement_identifier: tuple = ("BNS-ARI", "SBN", "S2P", "BNS-FG")
    s4h_identifier: tuple = ("X4BC", "S4_1C", "S4_PC")
    confidence_level: int = 50

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:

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

    async def _aget_relevant_document(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:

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

        async with httpx.AsyncClient(verify=CERTIFICATE, timeout=60) as client:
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
