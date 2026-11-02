"""Environment-aware settings for the data pipeline."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded from defaults, environment variables, and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    api_base_url: str = "https://data.cityofnewyork.us"
    socrata_app_token: str | None = None
    page_size: int = 50_000
    data_dir: Path = Path("data")
    snap_meters: float = 50
    nyc_latitude_bounds: tuple[float, float] = (40.45, 40.95)
    nyc_longitude_bounds: tuple[float, float] = (-74.30, -73.65)
    types_311: tuple[str, ...] = ()

    @property
    def extract_data_dir(self) -> Path:

        return self.data_dir / "extract"

    @property
    def transform_data_dir(self) -> Path:

        return self.data_dir / "transform"

    @property
    def build_data_dir(self) -> Path:

        return self.data_dir / "build"


settings = Settings()
