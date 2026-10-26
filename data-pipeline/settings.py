"""Validated, environment-aware settings for the data pipeline."""

from pathlib import Path

from pydantic import (
    AnyHttpUrl,
    Field,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas.socrata import DatasetSchema


def default_datasets():
    return {
        "pluto": DatasetSchema(
            dataset_id="64uk-42ks",
            required_columns=(
                "landuse", "bldgclass", "unitsres", "unitstotal", "bldgarea", "builtfar", "numfloors",
                "yearbuilt", "borough", "block", "lot", "bbl", "borocode", "address", "zipcode", "latitude",
                "longitude", "cd", "bct2020", "version",
            ),
        ),
        "311": DatasetSchema(
            dataset_id="erm2-nwe9",
            required_columns=(
                "unique_key", "created_date", "closed_date", "agency", "complaint_type", "descriptor",
                "descriptor_2", "location_type", "address_type", "status", "resolution_description", "borough",
                "bbl", "incident_address", "incident_zip", "community_board", "latitude", "longitude",
            ),
        ),
        "rodent": DatasetSchema(
            dataset_id="p937-wjvj",
            required_columns=(
                "job_id", "inspection_type", "inspection_date", "result", "observations", "boro_code", "block",
                "lot", "bbl", "bin", "house_number", "street_name", "zip_code", "borough", "latitude",
                "longitude",
            ),
            optional_columns=("job_ticket_or_work_order_id", "approved_date"),
        ),
    }


def default_complaint_patterns():
    return (
        "RODENT",
        "DIRTY",
        "SANITATION",
        "MISSED COLLECTION",
        "DUMPING",
        "LITTER",
        "DISPOSAL",
        "DUMPSTER",
    )


def default_core_311_types():
    return frozenset(
        {
            "Dirty Condition",
            "Missed Collection",
            "Illegal Dumping",
            "Rodent",
            "Residential Disposal Complaint",
            "Litter Basket Complaint",
            "Dumpster Complaint",
        }
    )


class PipelineSettings(BaseSettings):
    """Pipeline settings loaded from defaults, environment variables, and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        env_prefix="PIPELINE_",
        extra="ignore",
        frozen=True,
    )

    api_base_url: AnyHttpUrl = AnyHttpUrl("https://data.cityofnewyork.us")
    socrata_app_token: SecretStr | None = Field(default=None, validation_alias="SOCRATA_APP_TOKEN")
    page_size: PositiveInt = 50_000
    data_dir: Path = Path("data")
    snap_meters: PositiveFloat = 50
    nyc_latitude_bounds: tuple[float, float] = (40.45, 40.95)
    nyc_longitude_bounds: tuple[float, float] = (-74.30, -73.65)
    complaint_patterns: tuple[str, ...] = Field(default_factory=default_complaint_patterns)
    types_311: tuple[str, ...] = ()
    core_311_types: frozenset[str] = Field(default_factory=default_core_311_types)
    datasets: dict[str, DatasetSchema] = Field(default_factory=default_datasets)

    @model_validator(mode="after")
    def validate_configuration(self):
        if self.nyc_latitude_bounds[0] >= self.nyc_latitude_bounds[1]:
            raise ValueError("latitude bounds must be ordered from minimum to maximum")
        if self.nyc_longitude_bounds[0] >= self.nyc_longitude_bounds[1]:
            raise ValueError("longitude bounds must be ordered from minimum to maximum")
        missing = {"pluto", "311", "rodent"} - self.datasets.keys()
        if missing:
            raise ValueError(f"missing dataset settings: {sorted(missing)}")
        return self

    @property
    def api_base(self):
        return str(self.api_base_url).rstrip("/")

    @property
    def extract_data_dir(self):
        return self.data_dir / "extract"

    @property
    def transform_data_dir(self):
        return self.data_dir / "transform"

    @property
    def build_data_dir(self):
        return self.data_dir / "build"


SETTINGS = PipelineSettings()
