from http import HTTPStatus
from typing import Any

import httpx2

from ... import errors
from ...client import AuthenticatedClient, Client
from ...models.error_response import ErrorResponse
from ...models.feedback_request import FeedbackRequest
from ...models.feedback_response import FeedbackResponse
from ...types import UNSET, Response, Unset


def _get_kwargs(
    *,
    body: FeedbackRequest,
    x_client_id: None | str | Unset = UNSET,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}
    if not isinstance(x_client_id, Unset):
        headers["X-Client-ID"] = x_client_id

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/feedback",
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> ErrorResponse | FeedbackResponse | None:
    if response.status_code == 200:
        response_200 = FeedbackResponse.from_dict(response.json())

        return response_200

    if response.status_code == 404:
        response_404 = ErrorResponse.from_dict(response.json())

        return response_404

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
) -> Response[ErrorResponse | FeedbackResponse]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: FeedbackRequest,
    x_client_id: None | str | Unset = UNSET,
) -> Response[ErrorResponse | FeedbackResponse]:
    """Feedback

     Rate an answer by the `query_id` it came with; a later rating of the same answer replaces it.

    Needs query capture on the engine (`feedback.enabled`), otherwise `feedback_disabled`.
    Not a generation, so it is not audited.

    Args:
        x_client_id (None | str | Unset):
        body (FeedbackRequest): A rating of one answer, by the ``query_id`` it came with.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[ErrorResponse | FeedbackResponse]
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
    body: FeedbackRequest,
    x_client_id: None | str | Unset = UNSET,
) -> ErrorResponse | FeedbackResponse | None:
    """Feedback

     Rate an answer by the `query_id` it came with; a later rating of the same answer replaces it.

    Needs query capture on the engine (`feedback.enabled`), otherwise `feedback_disabled`.
    Not a generation, so it is not audited.

    Args:
        x_client_id (None | str | Unset):
        body (FeedbackRequest): A rating of one answer, by the ``query_id`` it came with.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        ErrorResponse | FeedbackResponse
    """

    return sync_detailed(
        client=client,
        body=body,
        x_client_id=x_client_id,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: FeedbackRequest,
    x_client_id: None | str | Unset = UNSET,
) -> Response[ErrorResponse | FeedbackResponse]:
    """Feedback

     Rate an answer by the `query_id` it came with; a later rating of the same answer replaces it.

    Needs query capture on the engine (`feedback.enabled`), otherwise `feedback_disabled`.
    Not a generation, so it is not audited.

    Args:
        x_client_id (None | str | Unset):
        body (FeedbackRequest): A rating of one answer, by the ``query_id`` it came with.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[ErrorResponse | FeedbackResponse]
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
    body: FeedbackRequest,
    x_client_id: None | str | Unset = UNSET,
) -> ErrorResponse | FeedbackResponse | None:
    """Feedback

     Rate an answer by the `query_id` it came with; a later rating of the same answer replaces it.

    Needs query capture on the engine (`feedback.enabled`), otherwise `feedback_disabled`.
    Not a generation, so it is not audited.

    Args:
        x_client_id (None | str | Unset):
        body (FeedbackRequest): A rating of one answer, by the ``query_id`` it came with.

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        ErrorResponse | FeedbackResponse
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
            x_client_id=x_client_id,
        )
    ).parsed
