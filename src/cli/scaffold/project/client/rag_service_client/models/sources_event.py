from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..types import UNSET, Unset

if TYPE_CHECKING:
    from ..models.source import Source


T = TypeVar("T", bound="SourcesEvent")


@_attrs_define
class SourcesEvent:
    """
    Attributes:
        sources (list[Source]):
        type_ (Literal['sources']):
        query_id (None | str | Unset):
    """

    sources: list[Source]
    type_: Literal["sources"]
    query_id: None | str | Unset = UNSET
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        sources = []
        for sources_item_data in self.sources:
            sources_item = sources_item_data.to_dict()
            sources.append(sources_item)

        type_ = self.type_

        query_id: None | str | Unset
        if isinstance(self.query_id, Unset):
            query_id = UNSET
        else:
            query_id = self.query_id

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "sources": sources,
                "type": type_,
            }
        )
        if query_id is not UNSET:
            field_dict["query_id"] = query_id

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        from ..models.source import Source  # noqa: PLC0415

        d = dict(src_dict)
        sources = []
        _sources = d.pop("sources")
        for sources_item_data in _sources:
            sources_item = Source.from_dict(sources_item_data)

            sources.append(sources_item)

        type_ = cast(Literal["sources"], d.pop("type"))
        if type_ != "sources":
            raise ValueError(f"type must match const 'sources', got '{type_}'")

        def _parse_query_id(data: object) -> None | str | Unset:
            if data is None:
                return data
            if isinstance(data, Unset):
                return data
            return cast(None | str | Unset, data)

        query_id = _parse_query_id(d.pop("query_id", UNSET))

        sources_event = cls(
            sources=sources,
            type_=type_,
            query_id=query_id,
        )

        sources_event.additional_properties = d
        return sources_event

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
