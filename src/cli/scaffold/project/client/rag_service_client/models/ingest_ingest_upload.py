from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
from typing import Any, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from .. import types
from ..models.ingest_ingest_upload_duplicate_strategy import IngestIngestUploadDuplicateStrategy
from ..types import UNSET, File, Unset

T = TypeVar("T", bound="IngestIngestUpload")


@_attrs_define
class IngestIngestUpload:
    """
    Attributes:
        files (list[File]):
        duplicate_strategy (IngestIngestUploadDuplicateStrategy | Unset):
    """

    files: list[File]
    duplicate_strategy: IngestIngestUploadDuplicateStrategy | Unset = UNSET
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        files = []
        for files_item_data in self.files:
            files_item = files_item_data.to_tuple()

            files.append(files_item)

        duplicate_strategy: str | Unset = UNSET
        if not isinstance(self.duplicate_strategy, Unset):
            duplicate_strategy = self.duplicate_strategy.value

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "files": files,
            }
        )
        if duplicate_strategy is not UNSET:
            field_dict["duplicate_strategy"] = duplicate_strategy

        return field_dict

    def to_multipart(self) -> types.RequestFiles:
        files: types.RequestFiles = []

        for files_item_element in self.files:
            files.append(("files", files_item_element.to_tuple()))

        if not isinstance(self.duplicate_strategy, Unset):
            files.append(("duplicate_strategy", (None, str(self.duplicate_strategy.value).encode(), "text/plain")))

        for prop_name, prop in self.additional_properties.items():
            files.append((prop_name, (None, str(prop).encode(), "text/plain")))

        return files

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        files = []
        _files = d.pop("files")
        for files_item_data in _files:
            files_item = File(payload=BytesIO(files_item_data))

            files.append(files_item)

        _duplicate_strategy = d.pop("duplicate_strategy", UNSET)
        duplicate_strategy: IngestIngestUploadDuplicateStrategy | Unset
        if isinstance(_duplicate_strategy, Unset):
            duplicate_strategy = UNSET
        else:
            duplicate_strategy = IngestIngestUploadDuplicateStrategy(_duplicate_strategy)

        ingest_ingest_upload = cls(
            files=files,
            duplicate_strategy=duplicate_strategy,
        )

        ingest_ingest_upload.additional_properties = d
        return ingest_ingest_upload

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
