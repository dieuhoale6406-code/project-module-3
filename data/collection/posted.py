"""Chuẩn hóa ngày đăng tuyệt đối từ trường đăng tin, theo giờ Việt Nam."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

VIETNAM = timezone(timedelta(hours=7))


def parse_posted_at(value: str | None) -> str | None:
    """Trả YYYY-MM-DD. Crawler phải xác nhận ngữ nghĩa trường trước khi gọi."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    try:
        if re.match(r"^\d{4}-\d{2}-\d{2}", text):
            stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if stamp.tzinfo is not None:
                stamp = stamp.astimezone(VIETNAM)
            return stamp.date().isoformat()
        match = re.search(r"(?<!\d)(\d{1,2})([./-])(\d{1,2})\2(\d{4})(?!\d)", text)
        if match:
            day, _, month, year = match.groups()
            return datetime(int(year), int(month), int(day)).date().isoformat()
    except (ValueError, OverflowError):
        return None
    return None
