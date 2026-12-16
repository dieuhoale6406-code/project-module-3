"""Pydantic schema cho /health và /predict. Sửa danh sách field nếu nhóm đổi đề tài/feature."""
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool = Field(..., description="True nếu đã nạp được mô hình (thật hoặc giả)")


class CarInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, str_min_length=1)

    brand: str = Field(..., examples=["toyota"])
    model: str = Field(..., examples=["Vios"])
    year: int = Field(..., ge=1990, le=2030)
    km: int = Field(..., ge=0, le=2_000_000)
    origin: str | None = Field(None, examples=["Lắp ráp trong nước"])
    transmission: str = Field(..., examples=["Số tự động"])
    fuel: str = Field(..., examples=["xăng"])
    engine_l: Optional[float] = Field(None, ge=0, le=10)
    seats: int | None = Field(None, ge=2, le=50)
    city: str | None = Field(None, examples=["Đà Nẵng"])
    body_type: str | None = Field(None, examples=["Sedan"])

    @field_validator("brand", "fuel")
    @classmethod
    def _normalize_lowercase(cls, value: str) -> str:
        return value.lower()

    @model_validator(mode="after")
    def _clear_engine_for_ev(self) -> "CarInput":
        if self.fuel == "điện":
            self.engine_l = None
        return self


class PriceInterval(BaseModel):
    low: float = Field(..., ge=0, description="Giá thấp nhất trong khoảng tham khảo (VND)")
    high: float = Field(..., ge=0, description="Giá cao nhất trong khoảng tham khảo (VND)")
    margin_pct: Optional[float] = Field(
        None, ge=0, description="Biên độ sai số tương đối theo MAPE (ví dụ 0.15 = ±15%)"
    )
    method: str = Field(
        "mape", description="Phương pháp tính khoảng giá (mape, quantile, default_mape)"
    )


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionOutput(BaseModel):
    prediction: float = Field(..., ge=0, description="Giá dự đoán (VND)")
    confidence: Optional[PriceInterval] = Field(
        None, description="Khoảng giá tham khảo (± MAPE CV hoặc quantile model)"
    )
    top_features: list[FeatureContribution] = Field(
        default_factory=list, description="Top đặc trưng ảnh hưởng lớn nhất (SHAP)"
    )
