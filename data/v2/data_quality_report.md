# Chất lượng dữ liệu · Ô tô cũ Việt Nam

## Từ tin thô đến dữ liệu v2

| Nguồn | Tin thô | Loại khi lọc | Loại trùng | Giữ lại |
| --- | --- | --- | --- | --- |
| bonbanh | 2034 | 18 | 0 | 2016 |
| carpla | 2000 | 1 | 0 | 1999 |
| muaban | 2150 | 102 | 0 | 2048 |
| **Tổng** | 6184 | 121 | 0 | 6063 |

Mỗi tin bị lọc được tính một lần theo lý do đầu tiên trong mã gộp. Bước loại trùng tiếp theo chỉ xét cặp `source` và `listing_id`.

| Lý do lọc | Số tin |
| --- | --- |
| Thiếu giá | 6 |
| Thiếu năm hoặc năm ngoài phạm vi | 38 |
| Xe đời năm quan sát và 0 km | 3 |
| Giá ngoài 50 triệu đến 20 tỷ đồng | 64 |
| Xe tải, xe khách hoặc trên 9 chỗ | 10 |

## Các tin nghi cùng xe

6063 tin thuộc 5297 nhóm. Có 604 nhóm từ hai tin trở lên. Chênh lệch 766 tin so với số nhóm vẫn được giữ trong CSV.

Nhóm dựa trên hãng, dòng, năm, số km chênh tối đa 1.000 và giá chênh tối đa 5% theo từng cặp. Các cặp có thể nối bắc cầu. Đây là ước lượng, có thể gộp nhầm hoặc bỏ sót tin đăng lại. Luôn giữ mỗi nhóm ở cùng một phía khi chia train/test hoặc chia fold.

## Tỷ lệ thiếu sau khi làm sạch

Mỗi cột phần trăm dùng số tin giữ lại của chính nguồn đó làm mẫu số. Một tin có thể thiếu nhiều thuộc tính và vẫn được giữ. Xem [data dictionary](data_dictionary.md) để tra quy tắc cho từng trường.

| Trường | Toàn bộ | bonbanh | carpla | muaban |
| --- | --- | --- | --- | --- |
| `source` | 0,00% | 0,00% | 0,00% | 0,00% |
| `listing_id` | 0,00% | 0,00% | 0,00% | 0,00% |
| `url` | 0,00% | 0,00% | 0,00% | 0,00% |
| `title` | 0,00% | 0,00% | 0,00% | 0,00% |
| `brand` | 0,00% | 0,00% | 0,00% | 0,00% |
| `model` | 0,02% | 0,00% | 0,00% | 0,05% |
| `year` | 0,00% | 0,00% | 0,00% | 0,00% |
| `price_vnd` | 0,00% | 0,00% | 0,00% | 0,00% |
| `km` | 6,27% | 7,19% | 0,15% | 11,33% |
| `fuel` | 0,81% | 0,00% | 0,00% | 2,39% |
| `transmission` | 0,74% | 0,00% | 0,00% | 2,20% |
| `city` | 0,02% | 0,00% | 0,05% | 0,00% |
| `origin` | 13,49% | 0,00% | 1,15% | 38,82% |
| `body_type` | 9,40% | 0,00% | 0,75% | 27,10% |
| `seats` | 4,37% | 0,00% | 0,50% | 12,45% |
| `engine_l` | 63,01% | 4,76% | 83,84% | 100,00% |
| `color` | 34,03% | 0,25% | 0,50% | 100,00% |
| `drivetrain` | 66,75% | 0,00% | 100,00% | 100,00% |
| `interior_color` | 67,06% | 0,94% | 100,00% | 100,00% |
| `doors` | 66,75% | 0,00% | 100,00% | 100,00% |
| `posted_at` | 13,87% | 0,00% | 42,07% | 0,00% |
| `crawled_at` | 0,00% | 0,00% | 0,00% | 0,00% |
| `new_price_vnd` | 100,00% | 100,00% | 100,00% | 100,00% |
| `new_price_level` | 0,00% | 0,00% | 0,00% | 0,00% |
| `group_id` | 0,00% | 0,00% | 0,00% | 0,00% |

## Độ phủ sau lọc và loại trùng

| Nguồn | Tin | Nhóm xe | Hãng | Cặp hãng–dòng | Có ngày đăng | Độ phủ |
| --- | --- | --- | --- | --- | --- | --- |
| bonbanh | 2016 | 1835 | 43 | 246 | 2016 | 100,00% |
| carpla | 1999 | 1733 | 24 | 119 | 1158 | 57,93% |
| muaban | 2048 | 1891 | 30 | 204 | 2048 | 100,00% |
| **Tổng** | 6063 | 5297 | 47 | 316 | 5222 | 86,13% |

Tổng đếm lại trên toàn bộ dữ liệu vì nhiều nguồn có thể cùng một nhóm xe, hãng hoặc dòng. Độ phủ là tỷ lệ tin có ngày đăng hợp lệ trong từng nguồn.

Các mốc P10 / P50 / P90 dưới đây chỉ dùng để kiểm tra phạm vi mẫu. Tính trên giá trị có dữ liệu và làm tròn đến số nguyên. Dấu — chỉ cột thiếu hoàn toàn.

| Nguồn | Năm sản xuất | Giá rao (triệu VND) | Số km |
| --- | --- | --- | --- |
| bonbanh | 2014 / 2021 / 2025 | 296 / 690 / 2878 | 10000 / 52000 / 120000 |
| carpla | 2018 / 2022 / 2024 | 398 / 595 / 1060 | 12973 / 45000 / 92000 |
| muaban | 2011 / 2021 / 2025 | 170 / 435 / 1000 | 4534 / 65000 / 145000 |
| **Tổng** | 2015 / 2021 / 2024 | 260 / 569 / 1489 | 9800 / 51000 / 120000 |

## Giới hạn sử dụng

Giá rao có thể khác giá giao dịch. Carpla lọc URL có năm 2005–2024. Năm sản xuất ở trang chi tiết có thể khác. Độ phủ thuộc tính khác nhau theo nguồn. V2 chưa ghép bảng giá mới. Các thống kê này phục vụ kiểm tra dữ liệu. Chỉ dùng tập train để phân tích và chọn mô hình.
