from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

T = TypeVar("T", bound="AuditDropped")


@_attrs_define
class AuditDropped:
    """
    Attributes:
        queue_full (int):
        shutdown (int):
        write_failed (int):
    """

    queue_full: int
    shutdown: int
    write_failed: int
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        queue_full = self.queue_full

        shutdown = self.shutdown

        write_failed = self.write_failed

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "queue_full": queue_full,
                "shutdown": shutdown,
                "write_failed": write_failed,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        queue_full = d.pop("queue_full")

        shutdown = d.pop("shutdown")

        write_failed = d.pop("write_failed")

        audit_dropped = cls(
            queue_full=queue_full,
            shutdown=shutdown,
            write_failed=write_failed,
        )

        audit_dropped.additional_properties = d
        return audit_dropped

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
