import json
import logging
import os
import secrets
import time
from typing import Any

import httpx
import litellm
import requests
from crewai import BaseLLM
from dotenv import load_dotenv

from ias_client import IASClient

load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
datalake_logger = logging.getLogger("datalake_llm_cls")

# Disable logging from httpx package
logging.getLogger("httpx").setLevel(logging.WARNING)

# Set up service details
K8S = os.environ.get("K8S_ENV", "LOCAL_SETUP")
SERVICE_ENDPOINT = os.environ.get(
    "SERVICE_ENDPOINT", "https://your-llm-proxy-host.example.com/v1/chat/completions"
)
CERTIFICATE = (
    "/etc/ssdl-ca-certs/tls.crt"
    if os.path.isfile("/etc/ssdl-ca-certs/tls.crt")
    else False
)


# Fetch credentials from env
IAS_HOST = os.environ.get("IAS_HOST", "your-ias-host.example.com")
IAS_CLIENT_ID = os.environ.get("IAS_CLIENT_ID", "<YOUR_IAS_CLIENT_ID>")
IAS_USERNAME = os.environ.get("IAS_USERNAME")
IAS_PASSWORD = os.environ.get("IAS_PASSWORD")

# Default LLM arguments
MODEL_PATH = "gpt-4o-mini"
LLM_SERVICE_PLAN = "BTP-gpt-4o-mini"
MAX_TOKENS = 1024
MAX_RETRIES = 10

litellm.client_session = httpx.Client(verify=CERTIFICATE)


class DatalakeLLM(BaseLLM):
    """
    A custom LLM that consumes the SSDL Orchestration Layer service.

    Properties:
        - model_path:
        - llm_service_plan:
        - max_tokens:
        - service_url:
        - certificate:
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        llm_service_plan: str = LLM_SERVICE_PLAN,
        max_tokens: int = MAX_TOKENS,
        max_retries: int = MAX_RETRIES,
        api_base: str = SERVICE_ENDPOINT,
        certificate: str | bool = CERTIFICATE,
    ):
        super().__init__(model=f"hosted_vllm/{model_path}")
        self.model_path = model_path
        self.llm_service_plan = llm_service_plan
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.api_base = api_base
        self.certificate = certificate
        self.logger = logging.getLogger("datalake_llm")

    @staticmethod
    def backoff(func):
        """
        Decorator function to retry Orchestration Layer requests with exponential backoff.
        Handles synchronous case.
        """

        def wrapper(*args, **kwargs):
            n_retries = 0
            delay = 1
            exponential_base = 2

            # loop until successful response or max_retries is hit
            while True:
                result = func(*args, **kwargs)

                if result != "":
                    return result
                else:
                    n_retries += 1
                    if n_retries > MAX_RETRIES:
                        raise Exception("Maximum number of retries exceeded.")

                    # Increment the delay exponentially
                    delay *= exponential_base * (1 + secrets.SystemRandom().random())

                    datalake_logger.info(
                        f"Waiting {round(delay, 1)}s for Retry {n_retries}."
                    )
                    time.sleep(delay)

        return wrapper

    @backoff
    def call(
        self,
        messages: str | list[dict[str, str]],
        tools: list[dict] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
    ) -> str | Any:
        """
        Call the LLM with the given messages.

        Parameters:
            - messages: Input messages for the LLM
            - tools: (Optional) list of tools schemas for function calling
            - callbacks: (Optional) list of callback functions
            - available_functions: (Optional) dict mapping function names to callables

        Returns:
            - Either a text response from the LLM or the result of a tool function call
        """
        self.logger.info("DatalakeLLM Call")

        if not self.certificate and K8S != "LOCAL_SETUP":
            raise Exception("Did not find valid certificate to make a request.")

        access_token = self.__get_access_token()
        if not access_token:
            raise Exception("No access token provided")

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "LLM-Service-Plan": self.llm_service_plan,
        }

        system, human = "", messages
        if isinstance(messages, list):
            system, human = self.__parse_messages(messages)

        data = {
            "model": self.model_path,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": human},
            ],
            "max_tokens": self.max_tokens,
        }

        try:
            response = requests.post(
                self.api_base,
                headers=headers,
                data=json.dumps(data),
                verify=self.certificate,
                timeout=60,
            )
            json_response = response.json()
            return json_response["choices"][0]["message"]["content"]
        except Exception as exc:
            self.logger.error(f"Exception: {exc}")
            return ""

    def supports_function_calling(self) -> bool:
        """
        Check if the lLM supports function calling
        """
        return False

    def supports_stop_words(self) -> bool:
        """
        Check if the lLM supports stop words
        """
        return False

    def get_context_window_size(self) -> int:
        """
        Get the context window size of the LLM
        """
        return 5000

    @staticmethod
    def __parse_messages(messages: list[dict[str, str]]) -> tuple[str, str]:
        """
        Extract system and human prompt strings from messages.
        """

        if not isinstance(messages, list):
            raise TypeError("messages is not a list")

        for item in messages:
            if not isinstance(item, dict):
                raise TypeError("messages is not a list of dictionaries")
            for k, v in item.items():
                if k != "role" and k != "content":
                    raise KeyError(
                        "messages is not a list of dictionaries with 'role' and 'content' keys"
                    )
                if not isinstance(v, str):
                    raise TypeError(
                        "role and content keys must have corresponding string values"
                    )

        system, human = "", ""

        for item in messages:
            if item["role"] == "system":
                system = item["content"]
            elif item["role"] == "human" or item["role"] == "user":
                human = item["content"]

        return system, human

    @staticmethod
    def __get_access_token() -> str:
        """
        Retrieve IAS credentials and access token.
        """
        ias_client = IASClient(
            IAS_HOST, IAS_CLIENT_ID, IAS_USERNAME, IAS_PASSWORD, 3540
        )
        access_token = ias_client.token
        if not access_token:
            datalake_logger.error("Failed to retrieve access token.")
        return access_token
