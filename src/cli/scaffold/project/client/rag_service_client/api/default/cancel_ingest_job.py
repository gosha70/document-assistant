from http import HTTPStatus
from typing import Any
from urllib.parse import quote

import httpx2

from ... import errors
from ...client import AuthenticatedClient, Client
from ...models.error_response import ErrorResponse
from ...models.ingest_job import IngestJob
from ...types import UNSET, Response, Unset


def _get_kwargs(
    job_id: str,
    *,
    x_client_id: None | str | Unset = UNSET,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}
    if not isinstance(x_client_id, Unset):
        headers["X-Client-ID"] = x_client_id

    _kwargs: dict[str, Any] = {
        "method": "delete",
        "url": "/ingest/{job_id}".format(
            job_id=quote(str(job_id), safe=""),
        ),
    }

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> ErrorResponse | IngestJob | None:
    if response.status_code == 200:
        response_200 = IngestJob.from_dict(response.json())

        return response_200

    if response.status_code == 404:
        response_404 = ErrorResponse.from_dict(response.json())

        return response_404

    if response.status_code == 409:
        response_409 = ErrorResponse.from_dict(response.json())

        return response_409

    if response.status_code == 422:
        response_422 = ErrorResponse.from_dict(response.json())

        return response_422

    if client.raise_on_unexpected_status:
        raise errors.UnexpectedStatus(response.status_code, response.content)
    else:
        return None


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[ErrorResponse | IngestJob]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    job_id: str,
    *,
    client: AuthenticatedClient | Client,
    x_client_id: None | str | Unset = UNSET,
) -> Response[ErrorResponse | IngestJob]:
    """Cancel Ingest Job

    Args:
        job_id (str):
        x_client_id (None | str | Unset):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[ErrorResponse | IngestJob]
    """

    kwargs = _get_kwargs(
        job_id=job_id,
        x_client_id=x_client_id,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    job_id: str,
    *,
    client: AuthenticatedClient | Client,
    x_client_id: None | str | Unset = UNSET,
) -> ErrorResponse | IngestJob | None:
    """Cancel Ingest Job

    Args:
        job_id (str):
        x_client_id (None | str | Unset):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        ErrorResponse | IngestJob
    """

    return sync_detailed(
        job_id=job_id,
        client=client,
        x_client_id=x_client_id,
    ).parsed


async def asyncio_detailed(
    job_id: str,
    *,
    client: AuthenticatedClient | Client,
    x_client_id: None | str | Unset = UNSET,
) -> Response[ErrorResponse | IngestJob]:
    """Cancel Ingest Job

    Args:
        job_id (str):
        x_client_id (None | str | Unset):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[ErrorResponse | IngestJob]
    """

    kwargs = _get_kwargs(
        job_id=job_id,
        x_client_id=x_client_id,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    job_id: str,
    *,
    client: AuthenticatedClient | Client,
    x_client_id: None | str | Unset = UNSET,
) -> ErrorResponse | IngestJob | None:
    """Cancel Ingest Job

    Args:
        job_id (str):
        x_client_id (None | str | Unset):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        ErrorResponse | IngestJob
    """

    return (
        await asyncio_detailed(
            job_id=job_id,
            client=client,
            x_client_id=x_client_id,
        )
    ).parsed
