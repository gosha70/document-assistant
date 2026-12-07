from http import HTTPStatus
from typing import Any

import httpx2

from ... import errors
from ...client import AuthenticatedClient, Client
from ...models.error_response import ErrorResponse
from ...models.ingest_accepted import IngestAccepted
from ...models.ingest_ingest_upload import IngestIngestUpload
from ...types import UNSET, Response, Unset


def _get_kwargs(
    *,
    body: IngestIngestUpload,
    x_client_id: None | str | Unset = UNSET,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}
    if not isinstance(x_client_id, Unset):
        headers["X-Client-ID"] = x_client_id

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/ingest",
    }

    _kwargs["files"] = body.to_multipart()

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> ErrorResponse | IngestAccepted | None:
    if response.status_code == 202:
        response_202 = IngestAccepted.from_dict(response.json())

        return response_202

    if response.status_code == 408:
        response_408 = ErrorResponse.from_dict(response.json())

        return response_408

    if response.status_code == 413:
        response_413 = ErrorResponse.from_dict(response.json())

        return response_413

    if response.status_code == 415:
        response_415 = ErrorResponse.from_dict(response.json())

        return response_415

    if response.status_code == 422:
        response_422 = ErrorResponse.from_dict(response.json())

        return response_422

    if response.status_code == 429:
        response_429 = ErrorResponse.from_dict(response.json())

        return response_429

    if response.status_code == 503:
        response_503 = ErrorResponse.from_dict(response.json())

        return response_503

    if client.raise_on_unexpected_status:
        raise errors.UnexpectedStatus(response.status_code, response.content)
    else:
        return None


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[ErrorResponse | IngestAccepted]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: IngestIngestUpload,
    x_client_id: None | str | Unset = UNSET,
) -> Response[ErrorResponse | IngestAccepted]:
    """Ingest

    Args:
        x_client_id (None | str | Unset):
        body (IngestIngestUpload):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[ErrorResponse | IngestAccepted]
    """

    kwargs = _get_kwargs(
        body=body,
        x_client_id=x_client_id,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    *,
    client: AuthenticatedClient | Client,
    body: IngestIngestUpload,
    x_client_id: None | str | Unset = UNSET,
) -> ErrorResponse | IngestAccepted | None:
    """Ingest

    Args:
        x_client_id (None | str | Unset):
        body (IngestIngestUpload):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        ErrorResponse | IngestAccepted
    """

    return sync_detailed(
        client=client,
        body=body,
        x_client_id=x_client_id,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: IngestIngestUpload,
    x_client_id: None | str | Unset = UNSET,
) -> Response[ErrorResponse | IngestAccepted]:
    """Ingest

    Args:
        x_client_id (None | str | Unset):
        body (IngestIngestUpload):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[ErrorResponse | IngestAccepted]
    """

    kwargs = _get_kwargs(
        body=body,
        x_client_id=x_client_id,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
    body: IngestIngestUpload,
    x_client_id: None | str | Unset = UNSET,
) -> ErrorResponse | IngestAccepted | None:
    """Ingest

    Args:
        x_client_id (None | str | Unset):
        body (IngestIngestUpload):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        ErrorResponse | IngestAccepted
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
            x_client_id=x_client_id,
        )
    ).parsed
