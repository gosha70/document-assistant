from http import HTTPStatus
from typing import Any

import httpx2

from ... import errors
from ...client import AuthenticatedClient, Client
from ...models.done_event import DoneEvent
from ...models.error_event import ErrorEvent
from ...models.error_response import ErrorResponse
from ...models.query_request import QueryRequest
from ...models.sources_event import SourcesEvent
from ...models.token_event import TokenEvent
from ...types import UNSET, Response, Unset


def _get_kwargs(
    *,
    body: QueryRequest,
    x_client_id: None | str | Unset = UNSET,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}
    if not isinstance(x_client_id, Unset):
        headers["X-Client-ID"] = x_client_id

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/query/stream",
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse | None:
    if response.status_code == 200:

        def _parse_response_200(data: object) -> DoneEvent | ErrorEvent | SourcesEvent | TokenEvent:
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                response_200_type_0 = TokenEvent.from_dict(data)

                return response_200_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                response_200_type_1 = SourcesEvent.from_dict(data)

                return response_200_type_1
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            try:
                if not isinstance(data, dict):
                    raise TypeError()
                response_200_type_2 = DoneEvent.from_dict(data)

                return response_200_type_2
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            if not isinstance(data, dict):
                raise TypeError()
            response_200_type_3 = ErrorEvent.from_dict(data)

            return response_200_type_3

        response_200 = _parse_response_200(response.text)

        return response_200

    if response.status_code == 422:
        response_422 = ErrorResponse.from_dict(response.json())

        return response_422

    if response.status_code == 502:
        response_502 = ErrorResponse.from_dict(response.json())

        return response_502

    if response.status_code == 503:
        response_503 = ErrorResponse.from_dict(response.json())

        return response_503

    if response.status_code == 504:
        response_504 = ErrorResponse.from_dict(response.json())

        return response_504

    if client.raise_on_unexpected_status:
        raise errors.UnexpectedStatus(response.status_code, response.content)
    else:
        return None


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: QueryRequest,
    x_client_id: None | str | Unset = UNSET,
) -> Response[DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse]:
    """Query Stream

    Args:
        x_client_id (None | str | Unset):
        body (QueryRequest): Stateless query: the client sends the history it wants considered
            (spec R4.2).

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse]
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
    body: QueryRequest,
    x_client_id: None | str | Unset = UNSET,
) -> DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse | None:
    """Query Stream

    Args:
        x_client_id (None | str | Unset):
        body (QueryRequest): Stateless query: the client sends the history it wants considered
            (spec R4.2).

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse
    """

    return sync_detailed(
        client=client,
        body=body,
        x_client_id=x_client_id,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: QueryRequest,
    x_client_id: None | str | Unset = UNSET,
) -> Response[DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse]:
    """Query Stream

    Args:
        x_client_id (None | str | Unset):
        body (QueryRequest): Stateless query: the client sends the history it wants considered
            (spec R4.2).

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse]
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
    body: QueryRequest,
    x_client_id: None | str | Unset = UNSET,
) -> DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse | None:
    """Query Stream

    Args:
        x_client_id (None | str | Unset):
        body (QueryRequest): Stateless query: the client sends the history it wants considered
            (spec R4.2).

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        DoneEvent | ErrorEvent | SourcesEvent | TokenEvent | ErrorResponse
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
            x_client_id=x_client_id,
        )
    ).parsed
