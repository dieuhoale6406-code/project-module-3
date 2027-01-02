"""Pydantic schema cho /health và /predict, đồng bộ miền giá trị với data/merge_sources.py."""
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ModelSource = Literal["best_model", "dummy_model"]


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool = Field(..., description="True nếu đã nạp được mô hình (thật hoặc dummy)")
    model_source: Optional[ModelSource] = Field(
        None, description="Nguồn mô hình đang nạp: 'best_model', 'dummy_model', hoặc None"
    )
    is_dummy: bool = Field(
        False, description="True nếu API đang dùng mô hình giả (DummyRegressor)"
    )


class CarInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, str_min_length=1)

    brand: str = Field(..., examples=["toyota"])
    model: str = Field(..., examples=["Vios"])
    year: int = Field(..., ge=1990)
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

    @field_validator("year")
    @classmethod
    def valid_year(cls, year: int) -> int:
        if year > date.today().year:
            raise ValueError("Năm sản xuất không được vượt quá năm hiện tại.")
        return year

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
        "cv_mape",
        description="Nguồn tính khoảng giá: test_mape, cv_mape, quantile, hoặc demo_default",
    )


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionOutput(BaseModel):
    prediction: float = Field(..., description="Giá dự đoán (VND)")
    confidence: Optional[PriceInterval] = Field(
        None, description="Khoảng giá tham khảo (± MAPE hoặc quantile model)"
    )
    top_features: list[FeatureContribution] = Field(
        default_factory=list, description="Top đặc trưng ảnh hưởng lớn nhất (SHAP)"
    )
    model_source: Optional[ModelSource] = Field(
        None, description="Nguồn mô hình đã dự đoán: 'best_model' hoặc 'dummy_model'"
    )
    is_dummy: bool = Field(
        False, description="True nếu kết quả đến từ mô hình giả (DummyRegressor)"
    )
