from enum import StrEnum


class IngestIngestUploadDuplicateStrategy(StrEnum):
    ADD = "add"
    CHECK = "check"
    REPLACE = "replace"
    SKIP = "skip"

    def __str__(self) -> str:
        return str(self.value)
