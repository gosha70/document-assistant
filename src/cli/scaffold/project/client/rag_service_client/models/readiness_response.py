from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..models.readiness_response_code_type_0 import ReadinessResponseCodeType0
from ..models.readiness_response_status import ReadinessResponseStatus

if TYPE_CHECKING:
    from ..models.audit_dropped import AuditDropped


T = TypeVar("T", bound="ReadinessResponse")


@_attrs_define
class ReadinessResponse:
    """
    Attributes:
        audit_dropped (AuditDropped):
        code (None | ReadinessResponseCodeType0):
        ingest_accepting (bool):
        request_id (str):
        status (ReadinessResponseStatus):
    """

    audit_dropped: AuditDropped
    code: None | ReadinessResponseCodeType0
    ingest_accepting: bool
    request_id: str
    status: ReadinessResponseStatus
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        audit_dropped = self.audit_dropped.to_dict()

        code: None | str
        if isinstance(self.code, ReadinessResponseCodeType0):
            code = self.code.value
        else:
            code = self.code

        ingest_accepting = self.ingest_accepting

        request_id = self.request_id

        status = self.status.value

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "audit_dropped": audit_dropped,
                "code": code,
                "ingest_accepting": ingest_accepting,
                "request_id": request_id,
                "status": status,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        from ..models.audit_dropped import AuditDropped  # noqa: PLC0415

        d = dict(src_dict)
        audit_dropped = AuditDropped.from_dict(d.pop("audit_dropped"))

        def _parse_code(data: object) -> None | ReadinessResponseCodeType0:
            if data is None:
                return data
            try:
                if not isinstance(data, str):
                    raise TypeError()
                code_type_0 = ReadinessResponseCodeType0(data)

                return code_type_0
            except (TypeError, ValueError, AttributeError, KeyError):
                pass
            return cast(None | ReadinessResponseCodeType0, data)

        code = _parse_code(d.pop("code"))

        ingest_accepting = d.pop("ingest_accepting")

        request_id = d.pop("request_id")

        status = ReadinessResponseStatus(d.pop("status"))

        readiness_response = cls(
            audit_dropped=audit_dropped,
            code=code,
            ingest_accepting=ingest_accepting,
            request_id=request_id,
            status=status,
        )

        readiness_response.additional_properties = d
        return readiness_response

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
