"""Pydantic schema cho /predict. Sửa danh sách field nếu nhóm đổi đề tài/feature."""
from typing import Optional

from pydantic import BaseModel, Field


class CarInput(BaseModel):
    brand: str = Field(..., examples=["toyota"])
    model: str = Field(..., examples=["Vios"])
    year: int = Field(..., ge=1990, le=2030)
    km: int = Field(..., ge=0, le=2_000_000)
    origin: str = Field(..., examples=["Lắp ráp trong nước"])
    transmission: str = Field(..., examples=["Số tự động"])
    fuel: str = Field(..., examples=["xăng"])
    engine_l: Optional[float] = Field(None, ge=0, le=10)
    seats: int = Field(..., ge=2, le=50)
    city: str = Field(..., examples=["Đà Nẵng"])


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionOutput(BaseModel):
    prediction: float = Field(..., description="Giá dự đoán (VND)")
    confidence: Optional[float] = Field(None, description="Độ tin cậy / khoảng dự đoán (nếu có)")
    top_features: list[FeatureContribution] = []
