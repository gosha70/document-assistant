from enum import StrEnum


class QueryResponseOutcome(StrEnum):
    EMPTY_RETRIEVAL = "empty_retrieval"
    OK = "ok"

    def __str__(self) -> str:
        return str(self.value)
