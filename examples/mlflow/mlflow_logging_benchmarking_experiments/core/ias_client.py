import json
import logging
import time

import requests
from requests.exceptions import RequestException

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IASClient:
    _token_expiry = (
        0  # default to immediate expiry to ensure token is fetched on first use
    )
    _token = None
    _instance = None

    def __new__(
        cls,
        ias_host: str,
        client_id: str,
        username: str,
        password: str,
        token_expiry_threshold: int,
    ):
        """
        IASClient to retrieve token from IAS.
        Args:
            ias_host: The host of IAS.
            client_id: The client ID for authentication.
            username: The username for authentication.
            password: The password for authentication.
            token_expiry_threshold: Time it takes till token gets expired (in seconds).
        """
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            # initialize token and expiry time
            cls.token = cls.__get_token(ias_host, client_id, username, password)
            cls.token_expiry = time.time() + token_expiry_threshold
        # Token outdated
        elif time.time() > cls.token_expiry:
            # Refresh the token and set the new expiry time
            cls.token = cls.__get_token(ias_host, client_id, username, password)
            cls.token_expiry = time.time() + token_expiry_threshold

        return cls._instance

    @staticmethod
    def __get_token(ias_host: str, client_id: str, username: str, password: str):
        """Retrieve token from IAS."""
        try:
            headers = {
                "Accept": "*/*",
                "Connection": "keep-alive",
                "Content-Type": "application/x-www-form-urlencoded",
            }
            data = {
                "grant_type": "password",
                "client_id": client_id,
                "username": username,
                "password": password,
            }

            response = requests.post(
                f"https://{ias_host}/oauth2/token",
                headers=headers,
                data=data,
                timeout=60,
            )

            if response.status_code == 200:
                token_data = response.json()
                token = token_data.get("access_token")
                if token:
                    return token
                else:
                    logger.error(
                        f"No access token found in the response from {ias_host}"
                    )
            else:
                logger.error(
                    f"Failed to retrieve token from {ias_host}, status code: {response.status_code}"
                )
                logger.error(f"Response content: {response.text}")

        except RequestException as e:
            logger.error(f"Error getting new token from {ias_host}: {e}")
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {e}")

        return None

    @property
    def token(self):
        return self._token
