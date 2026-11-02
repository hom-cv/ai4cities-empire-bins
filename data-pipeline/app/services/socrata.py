"""Client for querying Socrata Open Data APIs."""

import time
from collections.abc import Mapping
from typing import Any

import requests

from app.schemas.socrata import DatasetSchema


class SocrataClient:
    """Make validated Socrata requests with retry handling."""

    RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
    MAX_ATTEMPTS = 6
    REQUEST_TIMEOUT_SECONDS = 180

    def __init__(self, base_url: str, app_token: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

        if app_token:
            self.session.headers["X-App-Token"] = app_token

    def get_json(self, url: str, params: Mapping[str, str | int] | None = None) -> Any:
        """Send a GET request and return JSON, retrying transient failures."""

        for attempt in range(self.MAX_ATTEMPTS):
            wait = 2**attempt * 5

            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.REQUEST_TIMEOUT_SECONDS,
                )
            except (
                requests.Timeout,
                requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
            ) as error:

                print(f"  {type(error).__name__}, retrying in {wait}s")
                time.sleep(wait)

                continue

            if response.status_code in self.RETRYABLE_STATUS_CODES:

                print(f"  HTTP {response.status_code}, retrying in {wait}s")
                time.sleep(wait)

                continue

            response.raise_for_status()

            return response.json()

        raise RuntimeError(f"Gave up after {self.MAX_ATTEMPTS} attempts: {url}")

    def columns_for(self, name: str, schema: DatasetSchema) -> list[str]:
        """Validate a dataset schema and return the requested available columns."""
        metadata = self.get_json(f"{self.base_url}/api/views/{schema.dataset_id}.json")
        try:
            available = {column["fieldName"] for column in metadata["columns"]}
        except (KeyError, TypeError) as error:
            raise RuntimeError(f"[{name}] invalid metadata response") from error
        missing_required = [
            column for column in schema.required_columns if column not in available
        ]

        if missing_required:
            raise RuntimeError(f"[{name}] required columns missing: {missing_required}")

        missing_optional = [
            column for column in schema.optional_columns if column not in available
        ]

        if missing_optional:

            print(f"[{name}] optional columns unavailable: {missing_optional}")

        return [column for column in schema.columns if column in available]

    def count_rows(self, schema: DatasetSchema) -> int:
        """Return the total number of rows in a dataset."""
        rows = self.query(schema, {"$select": "count(*) AS n"})

        if len(rows) != 1 or "n" not in rows[0]:
            raise RuntimeError(f"Invalid count response from {schema.dataset_id}")

        return int(rows[0]["n"])

    def query(
        self,
        schema: DatasetSchema,
        params: Mapping[str, str | int],
    ) -> list[dict[str, Any]]:
        """Query rows from a dataset resource."""
        rows = self.get_json(self.resource_url(schema), params)

        if not isinstance(rows, list):
            raise TypeError(f"Expected a row list from dataset {schema.dataset_id}")

        return rows

    def resource_url(self, schema: DatasetSchema) -> str:
        """Build the API resource URL for a dataset."""

        return f"{self.base_url}/resource/{schema.dataset_id}.json"
