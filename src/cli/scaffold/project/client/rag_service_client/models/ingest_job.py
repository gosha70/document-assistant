from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar, cast

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..models.ingest_job_status import IngestJobStatus

T = TypeVar("T", bound="IngestJob")


@_attrs_define
class IngestJob:
    """
    Attributes:
        created_at (str):
        document_count (int | None):
        duplicate_filenames (list[str]):
        error_code (None | str):
        file_count (int):
        job_id (str):
        status (IngestJobStatus):
        updated_at (str):
    """

    created_at: str
    document_count: int | None
    duplicate_filenames: list[str]
    error_code: None | str
    file_count: int
    job_id: str
    status: IngestJobStatus
    updated_at: str
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        created_at = self.created_at

        document_count: int | None
        document_count = self.document_count

        duplicate_filenames = self.duplicate_filenames

        error_code: None | str
        error_code = self.error_code

        file_count = self.file_count

        job_id = self.job_id

        status = self.status.value

        updated_at = self.updated_at

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "created_at": created_at,
                "document_count": document_count,
                "duplicate_filenames": duplicate_filenames,
                "error_code": error_code,
                "file_count": file_count,
                "job_id": job_id,
                "status": status,
                "updated_at": updated_at,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        created_at = d.pop("created_at")

        def _parse_document_count(data: object) -> int | None:
            if data is None:
                return data
            return cast(int | None, data)

        document_count = _parse_document_count(d.pop("document_count"))

        duplicate_filenames = cast(list[str], d.pop("duplicate_filenames"))

        def _parse_error_code(data: object) -> None | str:
            if data is None:
                return data
            return cast(None | str, data)

        error_code = _parse_error_code(d.pop("error_code"))

        file_count = d.pop("file_count")

        job_id = d.pop("job_id")

        status = IngestJobStatus(d.pop("status"))

        updated_at = d.pop("updated_at")

        ingest_job = cls(
            created_at=created_at,
            document_count=document_count,
            duplicate_filenames=duplicate_filenames,
            error_code=error_code,
            file_count=file_count,
            job_id=job_id,
            status=status,
            updated_at=updated_at,
        )

        ingest_job.additional_properties = d
        return ingest_job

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
