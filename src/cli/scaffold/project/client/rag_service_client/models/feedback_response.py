from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..models.feedback_response_rating import FeedbackResponseRating

T = TypeVar("T", bound="FeedbackResponse")


@_attrs_define
class FeedbackResponse:
    """
    Attributes:
        outcome (Literal['ok']):
        query_id (str):
        rating (FeedbackResponseRating):
        request_id (str):
    """

    outcome: Literal["ok"]
    query_id: str
    rating: FeedbackResponseRating
    request_id: str
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        outcome = self.outcome

        query_id = self.query_id

        rating = self.rating.value

        request_id = self.request_id

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "outcome": outcome,
                "query_id": query_id,
                "rating": rating,
                "request_id": request_id,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        outcome = cast(Literal["ok"], d.pop("outcome"))
        if outcome != "ok":
            raise ValueError(f"outcome must match const 'ok', got '{outcome}'")

        query_id = d.pop("query_id")

        rating = FeedbackResponseRating(d.pop("rating"))

        request_id = d.pop("request_id")

        feedback_response = cls(
            outcome=outcome,
            query_id=query_id,
            rating=rating,
            request_id=request_id,
        )

        feedback_response.additional_properties = d
        return feedback_response

    @property
    def additional_keys(self) -> list[str]:
        return list(self.additional_properties.keys())

    def __getitem__(self, key: str) -> Any:
        return self.additional_properties[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.additional_properties[key] = value

    def __delitem__(self, key: str) -> None:
        del self.additional_properties[key]

    def __contains__(self, key: str) -> bool:
        return key in self.additional_properties
