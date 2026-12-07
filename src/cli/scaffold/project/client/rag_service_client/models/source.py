from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

T = TypeVar("T", bound="Source")


@_attrs_define
class Source:
    """One citation (spec R4.3).

    Attributes:
        chunk_id (None | str):
        document_id (str):
        page (int | None):
        score (float | None):
        score_type (Literal['reranker'] | None):
        snippet (str):
    """

    chunk_id: None | str
    document_id: str
    page: int | None
    score: float | None
    score_type: Literal["reranker"] | None
    snippet: str
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        chunk_id: None | str
        chunk_id = self.chunk_id

        document_id = self.document_id

        page: int | None
        page = self.page

        score: float | None
        score = self.score

        score_type: Literal["reranker"] | None
        score_type = self.score_type

        snippet = self.snippet

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "page": page,
                "score": score,
                "score_type": score_type,
                "snippet": snippet,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)

        def _parse_chunk_id(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        chunk_id = _parse_chunk_id(d.pop("chunk_id"))

        document_id = d.pop("document_id")

        def _parse_page(data: object) -> int | None:
            if data is None:
                return data
            return cast(int | None, data)

        page = _parse_page(d.pop("page"))

        def _parse_score(data: object) -> float | None:
            if data is None:
                return data
            return cast(float | None, data)

        score = _parse_score(d.pop("score"))

        def _parse_score_type(data: object) -> Literal["reranker"] | None:
            if data is None:
                return data
            score_type_type_0 = cast(Literal["reranker"], data)
            if score_type_type_0 != "reranker":
                raise ValueError(f"score_type_type_0 must match const 'reranker', got '{score_type_type_0}'")
            return score_type_type_0
            return cast(Literal["reranker"] | None, data)

        score_type = _parse_score_type(d.pop("score_type"))

        snippet = d.pop("snippet")

        source = cls(
            chunk_id=chunk_id,
            document_id=document_id,
            page=page,
            score=score,
            score_type=score_type,
            snippet=snippet,
        )

        source.additional_properties = d
        return source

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
