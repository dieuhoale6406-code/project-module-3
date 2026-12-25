# Dữ liệu v2 · Ngày đăng tin

Thu thập lại từ đầu ngày 24/12/2026 theo giờ Việt Nam. Bản này có **3/4 nguồn**. Oto.com.vn ngắt kết nối khi kiểm tra `robots.txt` trước khi nhận được phản hồi HTTP. Bộ đọc ngày của nguồn này mới được kiểm thử bằng mẫu HTML. Không ghép lại 800 tin Oto.com.vn của v1.

Xem [CSV đã gộp](processed/cars_merged.csv), [từ điển dữ liệu](data_dictionary.md) và [báo cáo chất lượng](data_quality_report.md).

| Nguồn | Tin thô | Sau lọc | Có ngày đăng |
|---|---:|---:|---:|
| Bonbanh | 2.034 | 2.016 | 2.016 |
| Carpla | 2.000 | 1.999 | 1.158 |
| Muaban | 2.150 | 2.048 | 2.048 |
| **Tổng** | **6.184** | **6.063** | **5.222** |

Đã loại 121 tin theo quy tắc làm sạch. Không còn khóa `(source, listing_id)` hay URL trùng. Tin nghi đăng lại được giữ chung `group_id`. Có **5.297 nhóm ước tính**, 47 hãng và 316 cặp hãng–dòng. Không thể xác nhận số xe vật lý chỉ từ tin rao.

Độ phủ ngày đăng là **86,13%**. Cả 841 tin thiếu ngày đăng đều từ Carpla. Một tin Carpla ghi năm sản xuất 2025 ở trang chi tiết dù URL lọt bộ lọc 2005–2024. Giữ năm theo thông số chi tiết. Toàn bộ dữ liệu có năm sản xuất, 380 tin thiếu km và một tin thiếu dòng xe. Chưa ghép bảng giá xe mới.

## Hiểu đúng ngày đăng

| Nguồn | Trường dùng để xác định ngày |
|---|---|
| Bonbanh | Nhãn “Đăng ngày” ở trang chi tiết |
| Muaban | `publish_at` ở chi tiết, dùng giá trị ở danh sách nếu chi tiết thiếu |
| Carpla | Lần đăng gần nhất có giá trị hợp lệ trong `postedAt`, đổi từ giây Unix sang ngày Việt Nam |
| Oto.com.vn | Nhãn ngày đăng hoặc trường công bố của chính tin xe, chờ xác nhận trên dữ liệu thực |

`posted_at` lưu ngày theo dạng YYYY-MM-DD. Nguồn có thể làm mới hoặc đăng lại tin. Giá đi kèm là giá rao quan sát lúc crawl. Không thể suy ra chắc chắn ngày đầu tiên rao bán hoặc giá giao dịch.

Tính tuổi xe bằng năm đăng trừ `year`. Tin không có ngày đăng hợp lệ dùng năm của `crawled_at`. Nếu ngày đăng thiếu, sai định dạng, trước năm sản xuất hoặc sau `crawled_at`, giữ tin và để trống ngày trong bảng gộp. Không suy ngày đăng từ ngày cập nhật, ngày tạo ảnh hoặc ngày thu thập.

## Tái tạo từ CSV đã lưu

Từ thư mục gốc dự án, sau khi cài `requirements.txt`, chạy lần lượt

```powershell
python -m data.merge_sources --raw-dir data/v2/raw --out data/v2/processed/cars_merged.csv
python -m data.profile_dataset --data-dir data/v2
python -m pytest -q
```

Đọc CSV với `dtype={"listing_id": "string"}` và dùng `split_by_car` trước khi phân tích phục vụ mô hình. Với mỗi lần thay đổi dữ liệu, gộp lại toàn bộ, chia lại theo nhóm và chạy lại tất cả các mô hình. Tin từng gặp ở v1 có thể xuất hiện lại ở v2. Kiểm tra cả khóa nguồn và mã tin lẫn URL trước khi đánh giá cuối.

## Thu thập bổ sung

Kiểm tra `robots.txt` của từng nguồn trước khi chạy. Dừng khi trang từ chối truy cập. Khi Oto.com.vn truy cập được và cho phép thu thập, chỉ chạy lệnh sau rồi tái tạo cả bảng gộp và báo cáo.

```powershell
python -m data.collection.crawl_otocomvn --pages 100 --target 800 --out data/v2/raw/otocomvn_raw.csv
```

### Chạy tiếp và kiểm soát số lượng

- Bonbanh đếm **số tin mới** và ghi hết trang cuối. Khi chạy tiếp, trừ số tin đã lưu khỏi mục tiêu thô. Muaban, Carpla và Oto.com.vn đếm tổng số tin trong tệp. Nếu đổi nguồn hoặc phiên bản, dùng tệp riêng.
- Bonbanh và Muaban nhận `--start-page` để tiếp tục từ trang gần nhất và `--pages` là số trang tối đa của lượt mới. Các mã đã lưu được bỏ qua. Carpla bỏ qua URL đã lưu trong sitemap. Khi ghi, cả bốn kiểm tra khóa nguồn và mã tin.
- Lượt này Bonbanh kết thúc ở trang 102. Muaban có 789 tin sau 100 trang danh sách chung. Từ trang 52, các tin đủ điều kiện đều đã có. Lượt bổ sung luân phiên các mục bán xe theo hãng và địa phương, dùng chung tệp tới 2.150 tin thô. Cách lấy mẫu làm thay đổi tỷ trọng hãng và nguồn. Không diễn giải tỷ trọng này thành thị phần.
- Biến động tin, thứ tự trang và việc xáo trộn sitemap Carpla khiến lượt thu thập mới có thể khác CSV đã lưu. Để tái tạo đúng bảng gộp, dùng CSV đi kèm.

Ví dụ cho một lượt mới với ba nguồn hoạt động, dùng thư mục trống riêng. Chạy lần lượt hai lệnh Muaban.

```powershell
python -m data.collection.crawl_bonbanh --pages 300 --target 2020 --out data/next/raw/bonbanh_raw.csv
python -m data.collection.crawl_muaban --pages 100 --target 800 --out data/next/raw/muaban_raw.csv
python -m data.collection.crawl_muaban --pages 22 --target 2150 --category bmw --category daewoo --category mazda --category honda --category mitsubishi --category vinfast --category ford --category mercedes --category hyundai --category kia --category toyota --category ha-noi --category ho-chi-minh --out data/next/raw/muaban_raw.csv
python -m data.collection.crawl_carpla --target 2000 --out data/next/raw/carpla_raw.csv
```
