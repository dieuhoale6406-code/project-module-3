EDA -- Insight từ dữ liệu ô tô cũ
1. Tổng quan dữ liệu
Theo kết quả EDA trong notebook, bộ dữ liệu có 3.454 bản ghi và 24
thuộc tính. Dữ liệu được thu thập từ nhiều nguồn tin đăng ô tô cũ.

EDA ở giai đoạn này được thực hiện trên dữ liệu ban đầu nhằm khám phá
đặc điểm dữ liệu và tìm hiểu các yếu tố có thể liên quan đến giá xe. Các
nhận xét dưới đây mang tính mô tả, không khẳng định quan hệ nhân quả.
2. Insight về chất lượng dữ liệu
- Không ghi nhận dòng trùng lặp hoàn toàn.
- Không ghi nhận bản ghi trùng theo khóa (source, listing_id).
- Có 16.248 giá trị thiếu, tương đương khoảng 19,60% tổng số ô
  dữ liệu.
Một số thuộc tính có tỷ lệ thiếu đáng chú ý:

Thuộc tính           Số lượng thiếu   Tỷ lệ thiếu
interior_color              2.466        71,40%
doors                       2.458        71,17%
drivetrain                  2.458        71,17%
engine_l                    2.050        59,35%
color                       1.579        45,71%
seats                         877        25,39%
km                            286         8,28%
origin                        326         9,44%
body_type                     282         8,16%

Insight: Mức độ thiếu dữ liệu không đồng đều giữa các thuộc tính.
Các thông tin như màu nội thất, số cửa, hệ dẫn động và dung tích động cơ
bị thiếu nhiều. Vì vậy, cần cân nhắc cách xử lý theo từng loại thuộc
tính; không nên mặc định xóa toàn bộ các cột có tỷ lệ thiếu cao.
3. Insight về cơ cấu hãng xe
Các hãng có số tin đăng nhiều nhất:

  Hãng xe           Số tin đăng
  Toyota                    753
Ford                      475
Mercedes-Benz             282
Mitsubishi                282
Kia                       280
Hyundai                   269
Mazda                     182
VinFast                   174
Honda                     156

Insight:
- Toyota có số tin đăng cao nhất: 753 bản ghi, chiếm khoảng 21,8%
  tổng số dữ liệu.
- Ford đứng thứ hai với 475 bản ghi.
- Số lượng mẫu giữa các hãng không đồng đều. Một số hãng xuất hiện
  thường xuyên, trong khi các hãng khác có rất ít bản ghi.
Ý nghĩa đối với mô hình: Khi đánh giá mô hình, cần lưu ý khả năng mô
hình học tốt hơn ở các hãng có nhiều dữ liệu và kém ổn định hơn ở các
hãng ít mẫu. Có thể cân nhắc Frequency Encoding hoặc phương pháp mã hóa
phù hợp với số lượng nhóm của brand.
4. Insight về dòng xe
Dataset ghi nhận 329 dòng xe khác nhau. Những dòng có nhiều tin đăng
nhất gồm:

  Dòng xe     Số tin đăng
  Ranger              207
Everest             139
Xpander             127
Vios                115
Innova              103

Insight: Dữ liệu tập trung vào một số dòng xe phổ biến, trong khi
nhiều dòng xe khác có số lượng bản ghi thấp. Đây là đặc điểm cần lưu ý
khi mã hóa model; những dòng xe hiếm có thể không đủ mẫu để mô hình
học được quy luật ổn định.
5. Insight về giá và các yếu tố liên quan
Notebook có khảo sát phân phối giá và mối quan hệ giữa giá với năm sản
xuất, số kilomet đã đi và xuất xứ xe.

Các hướng nhận xét nghiệp vụ cần kiểm tra trực tiếp trên biểu đồ:
- Năm sản xuất: xe đời mới có xu hướng giá cao hơn xe đời cũ.
- Số kilomet (km): xe đã đi nhiều kilomet có xu
  hướng có giá thấp hơn 
- Xuất xứ (origin): xe nhập khẩu có giá cao hơn xe sản xuất trong nước.

7. Kết luận EDA
Từ dữ liệu hiện tại, có thể rút ra ba nhận định chính:
1. Chất lượng dữ liệu: Bộ dữ liệu có tỷ lệ thiếu khoảng 19,60%, tập
   trung nhiều ở một số thuộc tính kỹ thuật và màu sắc. Cần xử lý
   Missing Values có chọn lọc.
2. Cơ cấu dữ liệu: Số lượng tin đăng tập trung ở một số hãng và
   dòng xe phổ biến như Toyota, Ford, Ranger và Everest. Dữ liệu giữa
   các nhóm không cân bằng.
3. Định hướng xây dựng mô hình: Năm sản xuất, số kilomet đã đi,
   hãng xe, dòng xe và xuất xứ là những thuộc tính đáng được khảo sát
   sâu hơn về mối liên hệ với giá. Có thể tiếp tục đánh giá chúng bằng
   Feature Engineering, Feature Importance và các phương pháp giải
   thích mô hình.