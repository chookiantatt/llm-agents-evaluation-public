import json
import logging
import os
import secrets
import time
from collections.abc import AsyncIterator, Iterator
from json import JSONDecodeError
from typing import Any

import httpx
import requests
from core.ias_client import IASClient
from dotenv import load_dotenv
from langchain_core.callbacks.manager import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.llms import LLM
from langchain_core.outputs import GenerationChunk
from langchain_core.prompt_values import PromptValue
from requests.exceptions import HTTPError, RequestException

load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
datalake_logger = logging.getLogger("datalake_llm")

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


class DatalakeLLM(LLM):
    """
    A custom LLM that consumes the SSDL Orchestration Layer service.

    Properties:
        - model_path:
        - llm_service_plan:
        - max_tokens:
        - service_url:
        - certificate:
    """

    model_path: str = MODEL_PATH
    llm_service_plan: str = LLM_SERVICE_PLAN
    max_tokens: int = MAX_TOKENS
    max_retries: int = MAX_RETRIES
    service_url: str = SERVICE_ENDPOINT
    certificate: str | bool = CERTIFICATE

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
    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Run the LLM on the given input.
        Takes in a string and some optional stopwords, and returns a string.
        This method is used by LangChain invoke method.

        Parameters:
            - prompt: Prompt in str format as input to LLM.
            - stop: Stopwords to use when generating. Model output is cutoff at the
                first occurence of any of the stop substrings.
            - run_manager: Callback manager for the run.
            - **kwargs: Arbitrary additional keyword arguments. These are passed to
                orchestration layer call.

        Returns:
            - The LLM output as a string.
        """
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

        system, human = "", prompt
        if isinstance(prompt, PromptValue):
            system, human = self.__split_prompt_str(prompt.to_string())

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
                self.service_url,
                headers=headers,
                data=json.dumps(data),
                verify=self.certificate,
                timeout=300,
            )
            json_response = response.json()
            return json_response["choices"][0]["message"]["content"]
        # For any of HTTPRequestError, RateLimitError, JSONDecodeError,
        # return "" and allow backoff method to retry
        except Exception as exc:
            datalake_logger.error(f"Exception: {exc}")
            return ""

    @staticmethod
    def abackoff(func):
        """
        Decorator function to retry Orchestration Layer requests with exponential backoff.
        Handles asynchronous case.
        """

        async def wrapper(*args, **kwargs):
            n_retries = 0
            delay = 1
            exponential_base = 2

            # loop until successful response or max_retries is hit
            while True:
                result = await func(*args, **kwargs)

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

    @abackoff
    async def _acall(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Async version of the _call method.

        The default implementation by LangChain delegates to the synchronous _call method
        using the run_in_executor method from Runnables config. This method provides a
        true async implementation to override this behaviour and reduce overhead of using
        run_in_executor.

        Parameters:
            - prompt: Prompt in str format as input to LLM.
            - stop: Stop words to use when generating. Model output is cut off at the
                first occurrence of any of the stop substrings.
            - run_manager: Callback manager for the run.
            - **kwargs: Arbitrary additional keyword arguments. These are passed to
                orchestration layer call.

        Returns:
            - The LLM output as a string.
        """
        if not self.certificate and K8S != "LOCAL_SETUP":
            raise Exception("Did not find valid certificate to make a request.")

        access_token = self.__get_access_token()
        if not access_token:
            raise Exception("No access token provided.")

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "LLM-Service-Plan": self.llm_service_plan,
        }

        system, human = "", prompt
        if isinstance(prompt, PromptValue):
            system, human = self.__split_prompt_str(prompt.to_string())

        data = {
            "model": self.model_path,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": human},
            ],
            "max_tokens": self.max_tokens,
        }

        async with httpx.AsyncClient(verify=self.certificate, timeout=300) as client:
            try:
                response = await client.post(
                    self.service_url, headers=headers, data=json.dumps(data)
                )
                json_response = response.json()
                return json_response["choices"][0]["message"]["content"]
            # For any of HTTPRequestError, RateLimitError, JSONDecodeError,
            # return "" and allow abackoff method to retry
            except Exception as exc:
                datalake_logger.error(f"Exception: {exc}")
                return ""

    def _stream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        """
        Stream the LLM on the given prompt.

        Parameters:
            - prompt: Prompt in str format as input to LLM.
            - stop: Stopwords to use when generating. Model output is cutoff at the
                    first occurence of any of the stop substrings.
            - run_manager: Callback manager for the run.
            - **kwargs: Arbitrary additional keyword arguments. These are passed to
                        orchestration layer call.

        Returns:
            - An iterator of GenerationChunks.
        """
        if not self.certificate and K8S != "LOCAL_SETUP":
            raise Exception("Did not find valid certificate to make a request.")

        access_token = self.__get_access_token()
        if not access_token:
            raise Exception("No access token provided.")

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "LLM-Service-Plan": self.llm_service_plan,
        }

        system, human = "", prompt
        if isinstance(prompt, PromptValue):
            system, human = self.__split_prompt_str(prompt.to_string())

        data = {
            "model": self.model_path,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": human},
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.max_tokens,
        }

        try:
            response = requests.post(
                self.service_url,
                headers=headers,
                data=json.dumps(data),
                verify=self.certificate,
                timeout=300,
                stream=True,
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    line_str = line.decode("utf-8")
                    if line_str != "data: [DONE]":
                        try:
                            data = json.loads(line_str.strip().lstrip("data: "))
                            if "choices" in data and len(data["choices"]) > 0:
                                result = data["choices"][0]["delta"].get("content", "")
                                yield GenerationChunk(text=result)
                        # JSON decoding errors
                        except JSONDecodeError as exc:
                            datalake_logger.error(f"Error parsing stream line: {exc}")
                            continue
        # Orchestration Layer HTTP request errors
        except RequestException as exc:
            datalake_logger.error(f"HTTP request error: {exc}")
            if response is not None:
                datalake_logger.error(f"Response content: {response.text}")
            raise HTTPError("Too many requests")

    async def _astream(
        self,
        prompt: str,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[GenerationChunk]:
        """
        Async version of the _stream method.

        Parameters:
            - prompt: Prompt in str format as input to LLM.
            - stop: Stop words to use when generating. Model output is cut off at the
                first occurrence of any of the stop substrings.
            - run_manager: Callback manager for the run.
            - **kwargs: Arbitrary additional keyword arguments. These are passed to
                orchestration layer call.

        Returns:
            An iterator of GenerationChunks.
        """
        if not self.certificate and K8S != "LOCAL_SETUP":
            raise Exception("Did not find valid certificate to make a request.")

        access_token = self.__get_access_token()
        if not access_token:
            raise Exception("No access token provided.")

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "LLM-Service-Plan": self.llm_service_plan,
        }

        system, human = "", prompt
        if isinstance(prompt, PromptValue):
            system, human = self.__split_prompt_str(prompt.to_string())

        data = {
            "model": self.model_path,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": human},
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.max_tokens,
        }

        try:
            async with httpx.AsyncClient(
                verify=self.certificate, timeout=300
            ) as client:
                response = await client.post(
                    self.service_url, headers=headers, data=json.dumps(data)
                )
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if line and line != "data: [DONE]":
                        try:
                            data = json.loads(line.strip().lstrip("data: "))
                            if "choices" in data and len(data["choices"]) > 0:
                                result = data["choices"][0]["delta"].get("content", "")
                                yield GenerationChunk(text=result)
                        # JSON decoding errors
                        except JSONDecodeError as exc:
                            datalake_logger.error(f"Error parsing stream line: {exc}")
                            continue
        except RequestException as exc:
            datalake_logger.error(f"HTTP request error: {exc}")
            if response is not None:
                datalake_logger.error(f"Response content: {response.text}")
            raise HTTPError("Too many requests")

    @property
    def _identifying_params(self) -> dict[str, Any]:
        """
        Return a dictionary of identifying parameters.
        """
        identifying_params = {
            "model_path": self.model_path,
            "llm_service_plan": self.llm_service_plan,
            "max_tokens": self.max_tokens,
            "max_retries": self.max_retries,
            "service_url": self.service_url,
            "certificate": self.certificate,
        }
        return identifying_params

    @property
    def _llm_type(self) -> str:
        """
        Get the LLM service plan. Used for logging purposes only.
        """
        return self.llm_service_plan

    @staticmethod
    def __split_prompt_str(prompt: str) -> tuple:
        """
        Split prompt string to extract system and human content.
        """
        parts = prompt.split("Human:")
        system_part = parts[0].split("System:")[1].strip()
        human_part = parts[1].strip()
        return system_part, human_part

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
