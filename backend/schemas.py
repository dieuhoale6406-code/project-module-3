"""Pydantic schema cho /predict. Sửa danh sách field nếu nhóm đổi đề tài/feature."""
from datetime import date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CarInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, str_min_length=1)

    brand: str = Field(..., examples=["toyota"])
    model: str = Field(..., examples=["Vios"])
    year: int = Field(..., ge=1990)
    km: int = Field(..., ge=0, le=1_000_000)
    origin: str | None = Field(None, examples=["Lắp ráp trong nước"])
    transmission: str = Field(..., examples=["Số tự động"])
    fuel: str = Field(..., examples=["xăng"])
    engine_l: Optional[float] = Field(None, ge=0, le=10)
    seats: int | None = Field(None, ge=2, le=9)
    city: str | None = Field(None, examples=["Đà Nẵng"])
    body_type: str | None = Field(None, examples=["Sedan"])

    @field_validator("year")
    @classmethod
    def valid_year(cls, year: int) -> int:
        if year > date.today().year:
            raise ValueError("Năm sản xuất không được vượt quá năm hiện tại.")
        return year


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionOutput(BaseModel):
    prediction: float = Field(..., description="Giá dự đoán (VND)")
    confidence: Optional[float] = Field(None, description="Độ tin cậy / khoảng dự đoán (nếu có)")
    top_features: list[FeatureContribution] = []
