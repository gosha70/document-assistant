from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

from attrs import define as _attrs_define

from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.history_turn import HistoryTurn


T = TypeVar("T", bound="QueryRequest")


@_attrs_define
class QueryRequest:
    """Stateless query: the client sends the history it wants considered (spec R4.2).

    Attributes:
        question (str):
        history (list[HistoryTurn] | Unset):
        min_score (float | None | Unset):
        top_k (int | None | Unset):
    """

    question: str
    history: list[HistoryTurn] | Unset = UNSET
    min_score: float | None | Unset = UNSET
    top_k: int | None | Unset = UNSET

    def to_dict(self) -> dict[str, Any]:
        question = self.question

        history: list[dict[str, Any]] | Unset = UNSET
        if not isinstance(self.history, Unset):
            history = []
            for history_item_data in self.history:
                history_item = history_item_data.to_dict()
                history.append(history_item)

        min_score: float | None | Unset
        if isinstance(self.min_score, Unset):
            min_score = UNSET
        else:
            min_score = self.min_score

        top_k: int | None | Unset
        if isinstance(self.top_k, Unset):
            top_k = UNSET
        else:
            top_k = self.top_k

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "question": question,
            }
        )
        if history is not UNSET:
            field_dict["history"] = history
        if min_score is not UNSET:
            field_dict["min_score"] = min_score
        if top_k is not UNSET:
            field_dict["top_k"] = top_k

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        from ..models.history_turn import HistoryTurn  # noqa: PLC0415

        d = dict(src_dict)
        question = d.pop("question")

        _history = d.pop("history", UNSET)
        history: list[HistoryTurn] | Unset = UNSET
        if _history is not UNSET:
            history = []
            for history_item_data in _history:
                history_item = HistoryTurn.from_dict(history_item_data)

                history.append(history_item)

        def _parse_min_score(data: object) -> float | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(float | None | Unset, data)

        min_score = _parse_min_score(d.pop("min_score", UNSET))

        def _parse_top_k(data: object) -> int | None | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(int | None | Unset, data)

        top_k = _parse_top_k(d.pop("top_k", UNSET))

        query_request = cls(
            question=question,
            history=history,
            min_score=min_score,
            top_k=top_k,
        )

        return query_request
