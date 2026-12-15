from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar, cast

from attrs import define as _attrs_define

from ..models.feedback_request_rating import FeedbackRequestRating
from ..types import UNSET, Unset

T = TypeVar("T", bound="FeedbackRequest")


@_attrs_define
class FeedbackRequest:
    """A rating of one answer, by the ``query_id`` it came with.

    Attributes:
        query_id (str):
        rating (FeedbackRequestRating):
        comment (None | str | Unset):
    """

    query_id: str
    rating: FeedbackRequestRating
    comment: None | str | Unset = UNSET

    def to_dict(self) -> dict[str, Any]:
        query_id = self.query_id

        rating = self.rating.value

        comment: None | str | Unset
        if isinstance(self.comment, Unset):
            comment = UNSET
        else:
            comment = self.comment

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "query_id": query_id,
                "rating": rating,
            }
        )
        if comment is not UNSET:
            field_dict["comment"] = comment

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        query_id = d.pop("query_id")

        rating = FeedbackRequestRating(d.pop("rating"))

        def _parse_comment(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        comment = _parse_comment(d.pop("comment", UNSET))

        feedback_request = cls(
            query_id=query_id,
            rating=rating,
            comment=comment,
        )

        return feedback_request
