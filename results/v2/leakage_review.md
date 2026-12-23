# Rà soát rò rỉ dữ liệu v2

Chạy `python -m src.leakage_review` tại thư mục dự án.

| Tập | Số tin | Nhóm xe | Tin có khóa hoặc URL trong dữ liệu thô v1 |
|---|---:|---:|---:|
| Train | 4856 | 4237 | 737 |
| Test để riêng | 1207 | 1060 | 167 |

## Đã kiểm tra

- Khóa (nguồn, mã tin) duy nhất. Không trùng URL hay nhóm xe giữa train và test hoặc hai phía của mỗi fold. Mỗi tin trong 4856 tin train tham gia validation đúng một lần.
- Tách bằng `split_by_car` trước khi chạy GroupKFold 5 fold. Mỗi lần fit dùng bản sao pipeline mới. Giá là nhãn. Mã nhóm chỉ phục vụ chia tập. Tiêu đề, URL, nguồn, mã tin và giá xe mới không vào mô hình.
- Có 682 tin train thiếu ngày đăng. Tuổi thiếu được điền bằng trung vị của phần học trong từng fold. Random Forest có thêm cờ thiếu tuổi. Không dùng ngày crawl thay ngày đăng.
- Bảng so sánh kiểm tra cùng dữ liệu train, mã fold và các chỉ số tổng hợp. Chưa chấm test v2.

## Rủi ro còn lại

- Có 161 nhóm test chứa ít nhất một tin đã gặp ở v1. Đối chiếu theo hai tập đã gộp của v1, 137 tin đã ở train và 30 tin đã ở test. Test v1 từng được chấm thăm dò.
- Nếu để riêng toàn bộ nhóm có tin trùng với v1, còn 1002 tin test thuộc 899 nhóm chưa thấy khóa hoặc URL cũ. Chưa tách lại hoặc chấm điểm. Nên khóa cấu hình trước và báo cáo riêng phần này khi đánh giá cuối. Đổi mã tin và URL vẫn có thể che mất xe đăng lại.
- Quy tắc nhóm có dùng giá rao để nhận diện tin trùng nên cách chia phụ thuộc một phần vào nhãn. Đây là khóa gần đúng. Trên train có 113 nhóm mâu thuẫn thông số, 26 nhóm nối bắc cầu vượt ngưỡng và 306 tin đơn thiếu km. Các cờ có thể chồng nhau. Cần đối chiếu trước khi kết luận các xe hoàn toàn độc lập.
- Báo cáo áp dụng cho baseline, các thử nghiệm tuyến tính và Random Forest trên phiên bản này. Khi thay pipeline, chọn đặc trưng hoặc thêm mô hình, cần chạy lại và đảm bảo mọi bước học thống kê chỉ fit trên phần học của từng fold.
