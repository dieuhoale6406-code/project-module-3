# Chất lượng dữ liệu · Ô tô cũ Việt Nam

## Từ tin thô đến dữ liệu v1

| Nguồn | Tin thô | Loại khi lọc | Loại trùng | Giữ lại |
| --- | --- | --- | --- | --- |
| bonbanh | 1043 | 11 | 0 | 1032 |
| carpla | 850 | 1 | 0 | 849 |
| muaban | 800 | 15 | 0 | 785 |
| otocomvn | 800 | 12 | 0 | 788 |
| **Tổng** | 3493 | 39 | 0 | 3454 |

Mỗi tin bị lọc được tính một lần theo lý do đầu tiên trong mã gộp. Bước loại trùng tiếp theo chỉ xét cặp `source` và `listing_id`.

| Lý do lọc | Số tin |
| --- | --- |
| Thiếu giá | 0 |
| Thiếu năm hoặc năm ngoài phạm vi | 4 |
| Xe đời năm quan sát và 0 km | 4 |
| Giá ngoài 50 triệu đến 20 tỷ đồng | 20 |
| Xe tải, xe khách hoặc trên 9 chỗ | 11 |

## Các tin nghi cùng xe

3454 tin thuộc 3165 nhóm. Có 226 nhóm từ hai tin trở lên. Chênh lệch 289 tin so với số nhóm vẫn được giữ trong CSV.

Nhóm dựa trên hãng, dòng, năm, số km chênh tối đa 1.000 và giá chênh tối đa 5% theo từng cặp. Các cặp có thể nối bắc cầu. Đây là ước lượng, có thể gộp nhầm hoặc bỏ sót tin đăng lại. Luôn giữ mỗi nhóm ở cùng một phía khi chia train/test hoặc chia fold.

## Tỷ lệ thiếu sau khi làm sạch

Mỗi cột phần trăm dùng số tin giữ lại của chính nguồn đó làm mẫu số. Một tin có thể thiếu nhiều thuộc tính và vẫn được giữ. Xem [data dictionary](data_dictionary.md) để tra quy tắc cho từng trường.

| Trường | Toàn bộ | bonbanh | carpla | muaban | otocomvn |
| --- | --- | --- | --- | --- | --- |
| `source` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `listing_id` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `url` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `title` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `brand` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `model` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `year` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `price_vnd` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `km` | 8,28% | 10,17% | 0,12% | 3,57% | 19,29% |
| `fuel` | 0,35% | 0,10% | 0,00% | 1,40% | 0,00% |
| `transmission` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `city` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `origin` | 9,44% | 0,00% | 0,94% | 36,43% | 4,06% |
| `body_type` | 8,16% | 3,49% | 0,71% | 23,44% | 7,11% |
| `seats` | 25,39% | 0,00% | 0,35% | 10,96% | 100,00% |
| `engine_l` | 59,35% | 5,04% | 85,75% | 100,00% | 61,55% |
| `color` | 45,72% | 0,10% | 0,59% | 100,00% | 100,00% |
| `drivetrain` | 71,16% | 3,49% | 100,00% | 100,00% | 100,00% |
| `interior_color` | 71,40% | 4,26% | 100,00% | 100,00% | 100,00% |
| `doors` | 71,16% | 3,49% | 100,00% | 100,00% | 100,00% |
| `crawled_at` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `new_price_vnd` | 100,00% | 100,00% | 100,00% | 100,00% | 100,00% |
| `new_price_level` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |
| `group_id` | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |

## Giới hạn sử dụng

Giá rao có thể khác giá giao dịch. Crawler Carpla chỉ lấy xe đến đời 2024. Độ phủ thuộc tính khác nhau theo nguồn. V1 chưa ghép bảng giá mới. Các thống kê này phục vụ kiểm tra dữ liệu. Chỉ dùng tập train để phân tích và chọn mô hình.
