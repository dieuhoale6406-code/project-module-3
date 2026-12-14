# Data dictionary · Ô tô cũ Việt Nam

Mỗi dòng là một tin rao. [CSV v1](processed/cars_merged.csv) có 3454 tin và 24 cột. Các ví dụ nhằm giải thích định dạng. Kiểu dữ liệu mô tả ý nghĩa của cột trong nghiệp vụ.

| Cột | Kiểu | Ý nghĩa | Ví dụ | Vai trò | Quy tắc | Thiếu | Nguồn có giá trị |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | Chuỗi | Nguồn tin | bonbanh | Đối chiếu | Ghép với listing_id làm khóa tin. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `listing_id` | Chuỗi | Mã tin trong nguồn | 00123 | Định danh | Giữ số 0 đầu mã. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `url` | Chuỗi | Liên kết tin | example.org/xe/123 | Đối chiếu | Loại khỏi đầu vào mô hình. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `title` | Chuỗi | Tiêu đề tin | Toyota Vios 2020 | Kiểm tra | Dùng để lọc xe ngoài phạm vi, tránh đưa giá trong tiêu đề vào X. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `brand` | Chuỗi | Hãng xe | toyota | Đặc trưng | Chuẩn hóa tên và bí danh. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `model` | Chuỗi | Dòng xe | vios | Đặc trưng | Chuẩn hóa tên, bỏ dấu nối khi so khớp. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `year` | Số nguyên | Năm sản xuất | 2020 | Đặc trưng | Loại tin thiếu năm hoặc ngoài khoảng 1980 đến năm quan sát. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `price_vnd` | Số | Giá rao (VND) | 450000000 | Biến đích | Loại nếu thiếu hoặc ngoài 50 triệu đến 20 tỷ đồng. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `km` | Số | Quãng đường đã đi (km) | 50000 | Đặc trưng | Đánh dấu thiếu nếu âm, trên một triệu hoặc bằng 0 khi xe trên một năm tuổi. | 8,28% | bonbanh, carpla, muaban, otocomvn |
| `fuel` | Phân loại | Nhiên liệu | xăng | Đặc trưng | Quy về xăng, dầu, điện, hybrid. Để trống nếu chưa rõ. | 0,35% | bonbanh, carpla, muaban, otocomvn |
| `transmission` | Phân loại | Hộp số | tự động | Đặc trưng | Chuẩn hóa số tay và tự động. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `city` | Chuỗi | Tỉnh hoặc thành phố | Hà Nội | Đặc trưng | Chuẩn hóa tiền tố và tên viết tắt. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `origin` | Phân loại | Xuất xứ | trong nước | Đặc trưng | Quy về trong nước hoặc nhập khẩu. | 9,44% | bonbanh, carpla, muaban, otocomvn |
| `body_type` | Phân loại | Kiểu dáng | sedan | Đặc trưng | Chuẩn hóa nhãn. Giữ thiếu nếu chưa rõ. | 8,16% | bonbanh, carpla, muaban, otocomvn |
| `seats` | Số nguyên | Số chỗ ngồi (chỗ) | 5 | Đặc trưng | Loại xe trên 9 chỗ. Giữ giá trị thiếu. | 25,39% | bonbanh, carpla, muaban |
| `engine_l` | Số thực | Dung tích động cơ (lít) | 1.5 | Đặc trưng | Không suy từ tên dòng xe. | 59,35% | bonbanh, carpla, otocomvn |
| `color` | Chuỗi | Màu ngoại thất | den | Mô tả | Chuyển chữ thường, bỏ dấu. | 45,72% | bonbanh, carpla |
| `drivetrain` | Chuỗi | Hệ dẫn động | FWD | Mô tả | Giữ giá trị nguồn cung cấp. | 71,16% | bonbanh |
| `interior_color` | Chuỗi | Màu nội thất | kem | Mô tả | Chuyển chữ thường, bỏ dấu. | 71,40% | bonbanh |
| `doors` | Số nguyên | Số cửa (cửa) | 4 | Mô tả | Chuyển sang số, giữ thiếu. | 71,16% | bonbanh |
| `crawled_at` | Ngày | Ngày thu thập | 2026-12-09 | Thời điểm | Dùng năm quan sát để tính tuổi xe. | 0,00% | bonbanh, carpla, muaban, otocomvn |
| `new_price_vnd` | Số | Giá xe mới (VND) | Trống | Dự phòng | V1 không dùng bảng giá mới. Loại khỏi X. | 100,00% | Không có |
| `new_price_level` | Phân loại | Cấp ghép giá mới | none | Dự phòng | V1 dùng none. Loại khỏi X. | 0,00% | Tạo khi gộp |
| `group_id` | Chuỗi | Nhóm tin nghi cùng xe | bonbanh:00123 | Chia nhóm | Chỉ dùng khi chia tập và fold, loại khỏi X. | 0,00% | Tạo khi gộp |

Tỷ lệ thiếu tính trên tất cả tin sau làm sạch. Một nguồn được liệt kê khi có ít nhất một giá trị. Xem [báo cáo chất lượng](data_quality_report.md) để đối chiếu theo nguồn.
