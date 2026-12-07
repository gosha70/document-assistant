from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from attrs import define as _attrs_define

from ..models.history_turn_role import HistoryTurnRole

T = TypeVar("T", bound="HistoryTurn")


@_attrs_define
class HistoryTurn:
    """
    Attributes:
        content (str):
        role (HistoryTurnRole):
    """

    content: str
    role: HistoryTurnRole

    def to_dict(self) -> dict[str, Any]:
        content = self.content

        role = self.role.value

        field_dict: dict[str, Any] = {}

        field_dict.update(
            {
                "content": content,
                "role": role,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        content = d.pop("content")

        role = HistoryTurnRole(d.pop("role"))

        history_turn = cls(
            content=content,
            role=role,
        )

        return history_turn
