from datetime import date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CarInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, str_min_length=1)

    brand: str = Field(..., examples=["toyota"])
    model: str = Field(..., examples=["Vios"])
    year: int = Field(..., ge=1980)
    km: int | None = Field(None, ge=0, le=1_000_000)
    origin: str | None = Field(None, examples=["Lắp ráp trong nước"])
    transmission: str | None = Field(None, examples=["Số tự động"])
    fuel: str = Field(..., examples=["xăng"])
    engine_l: Optional[float] = Field(None, gt=0, le=10)
    seats: int | None = Field(None, ge=2, le=9)
    city: str | None = Field(None, examples=["Đà Nẵng"])
    body_type: str | None = Field(None, examples=["Sedan"])
    drivetrain: str | None = Field(None, examples=["FWD"])
    color: str | None = Field(None, examples=["trắng"])
    posted_at: date | None = Field(None, description="Ngày đăng tin; nếu thiếu, pipeline dùng năm hiện tại để tính tuổi xe.")

    @field_validator("year")
    @classmethod
    def valid_year(cls, year: int) -> int:
        if year > date.today().year + 1:
            raise ValueError("Năm xe không thể vượt quá năm hiện tại quá một năm.")
        return year


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionOutput(BaseModel):
    prediction: float = Field(..., description="Giá dự đoán (VND)")
    confidence: Optional[float] = Field(None, description="Độ tin cậy / khoảng dự đoán (nếu có)")
    top_features: list[FeatureContribution] = []
