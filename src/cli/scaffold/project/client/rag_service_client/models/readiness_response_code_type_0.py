from enum import StrEnum


class ReadinessResponseCodeType0(StrEnum):
    ENGINE_INCOMPATIBLE = "engine_incompatible"
    ENGINE_UNAVAILABLE = "engine_unavailable"
    SHUTTING_DOWN = "shutting_down"

    def __str__(self) -> str:
        return str(self.value)
