"""Dataset configuration models."""

from pydantic import BaseModel, ConfigDict, Field


class DatasetSchema(BaseModel):
    """Columns requested from one Socrata dataset."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str = Field(pattern=r"^[a-z0-9]{4}-[a-z0-9]{4}$")
    required_columns: tuple[str, ...]
    optional_columns: tuple[str, ...] = ()

    @property
    def columns(self) -> tuple[str, ...]:

        return self.required_columns + self.optional_columns
