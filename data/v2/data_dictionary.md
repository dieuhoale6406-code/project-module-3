# Data dictionary · Ô tô cũ Việt Nam

Mỗi dòng là một tin rao. [CSV v2](processed/cars_merged.csv) có 6063 tin và 25 cột. Các ví dụ nhằm giải thích định dạng. Kiểu dữ liệu mô tả ý nghĩa của cột trong nghiệp vụ.

| Cột | Kiểu | Ý nghĩa | Ví dụ | Vai trò | Quy tắc | Thiếu | Nguồn có giá trị |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `source` | Chuỗi | Nguồn tin | bonbanh | Đối chiếu | Ghép với listing_id làm khóa tin. | 0,00% | bonbanh, carpla, muaban |
| `listing_id` | Chuỗi | Mã tin trong nguồn | 00123 | Định danh | Giữ số 0 đầu mã. | 0,00% | bonbanh, carpla, muaban |
| `url` | Chuỗi | Liên kết tin | example.org/xe/123 | Đối chiếu | Loại khỏi đầu vào mô hình. | 0,00% | bonbanh, carpla, muaban |
| `title` | Chuỗi | Tiêu đề tin | Toyota Vios 2020 | Kiểm tra | Dùng để lọc xe ngoài phạm vi, tránh đưa giá trong tiêu đề vào X. | 0,00% | bonbanh, carpla, muaban |
| `brand` | Chuỗi | Hãng xe | toyota | Đặc trưng | Chuẩn hóa tên và bí danh. | 0,00% | bonbanh, carpla, muaban |
| `model` | Chuỗi | Dòng xe | vios | Đặc trưng | Chuẩn hóa tên, bỏ dấu nối khi so khớp. | 0,02% | bonbanh, carpla, muaban |
| `year` | Số nguyên | Năm sản xuất | 2020 | Đặc trưng | Loại tin thiếu năm hoặc ngoài khoảng 1980 đến năm quan sát. | 0,00% | bonbanh, carpla, muaban |
| `price_vnd` | Số | Giá rao (VND) | 450000000 | Biến đích | Loại nếu thiếu hoặc ngoài 50 triệu đến 20 tỷ đồng. | 0,00% | bonbanh, carpla, muaban |
| `km` | Số | Quãng đường đã đi (km) | 50000 | Đặc trưng | Đánh dấu thiếu nếu âm, trên một triệu hoặc bằng 0 khi xe trên một năm tuổi. | 6,27% | bonbanh, carpla, muaban |
| `fuel` | Phân loại | Nhiên liệu | xăng | Đặc trưng | Quy về xăng, dầu, điện, hybrid. Để trống nếu chưa rõ. | 0,81% | bonbanh, carpla, muaban |
| `transmission` | Phân loại | Hộp số | tự động | Đặc trưng | Chuẩn hóa số tay và tự động. | 0,74% | bonbanh, carpla, muaban |
| `city` | Chuỗi | Tỉnh hoặc thành phố | Hà Nội | Đặc trưng | Chuẩn hóa tiền tố và tên viết tắt. | 0,02% | bonbanh, carpla, muaban |
| `origin` | Phân loại | Xuất xứ | trong nước | Đặc trưng | Quy về trong nước hoặc nhập khẩu. | 13,49% | bonbanh, carpla, muaban |
| `body_type` | Phân loại | Kiểu dáng | sedan | Đặc trưng | Chuẩn hóa nhãn. Giữ thiếu nếu chưa rõ. | 9,40% | bonbanh, carpla, muaban |
| `seats` | Số nguyên | Số chỗ ngồi (chỗ) | 5 | Đặc trưng | Loại xe trên 9 chỗ. Giữ giá trị thiếu. | 4,37% | bonbanh, carpla, muaban |
| `engine_l` | Số thực | Dung tích động cơ (lít) | 1.5 | Đặc trưng | Không suy từ tên dòng xe. | 63,01% | bonbanh, carpla |
| `color` | Chuỗi | Màu ngoại thất | den | Mô tả | Chuyển chữ thường, bỏ dấu. | 34,03% | bonbanh, carpla |
| `drivetrain` | Chuỗi | Hệ dẫn động | FWD | Mô tả | Giữ giá trị nguồn cung cấp. | 66,75% | bonbanh |
| `interior_color` | Chuỗi | Màu nội thất | kem | Mô tả | Chuyển chữ thường, bỏ dấu. | 67,06% | bonbanh |
| `doors` | Số nguyên | Số cửa (cửa) | 4 | Mô tả | Chuyển sang số, giữ thiếu. | 66,75% | bonbanh |
| `posted_at` | Ngày | Ngày đăng do nguồn công bố | 2026-12-09 | Thời điểm | Giờ Việt Nam. Bỏ trống nếu thiếu, sai ngày, trước năm sản xuất hoặc sau ngày thu thập. | 13,87% | bonbanh, carpla, muaban |
| `crawled_at` | Ngày | Ngày thu thập | 2026-12-09 | Thời điểm | Kiểm tra thời điểm thu thập. Không điền thay ngày đăng. | 0,00% | bonbanh, carpla, muaban |
| `new_price_vnd` | Số | Giá xe mới (VND) | Trống | Dự phòng | V2 không dùng bảng giá mới. Loại khỏi X. | 100,00% | Không có |
| `new_price_level` | Phân loại | Cấp ghép giá mới | none | Dự phòng | V2 dùng none. Loại khỏi X. | 0,00% | Tạo khi gộp |
| `group_id` | Chuỗi | Nhóm tin nghi cùng xe | bonbanh:00123 | Chia nhóm | Chỉ dùng khi chia tập và fold, loại khỏi X. | 0,00% | Tạo khi gộp |

Tỷ lệ thiếu tính trên tất cả tin sau làm sạch. Một nguồn được liệt kê khi có ít nhất một giá trị. Xem [báo cáo chất lượng](data_quality_report.md) để đối chiếu theo nguồn.
