# Báo cáo Day 18

Mã số: 2A202603221
Link fork GitHub: https://github.com/Ngunhcho7654/K5-L2-DAY18-HaKhanh-2A202603221-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Windows, Python 3.12, Ultralytics 8.4.214), thiết bị CPU (AMD Ryzen 9 5900X 12-Core Processor)

## 1. Dữ liệu và rà nhãn

Sau khi rà soát thủ công toàn bộ 24 ảnh tập `test_real` (`results/test_labels.xml`) và 30 ảnh tập `real_train` (`results/train_labels.xml`) ở độ phóng đại và kiểm tra lại bằng `results/test_labels.jpg`, `results/train_labels.jpg`, kết quả từ lệnh `python scripts/lab.py labels` như sau:

- Tập `test_real` (24 ảnh): **105 `car`, 25 `person`** — so với nhãn gán sẵn: **giữ nguyên 109, chỉnh 12, thêm 9, xóa 22**.
- Tập `real_train` (30 ảnh): **143 `car`, 15 `person`** — so với nhãn gán sẵn: **giữ nguyên 145, chỉnh 2, thêm 11, xóa 30**.

Các nhóm lỗi phổ biến của nhãn gán sẵn (YOLO26x) đã được xử lý:

1. **Gán nhầm người đang đi xe đạp thành `person` (xóa theo quy tắc):** xuất hiện dày đặc trên tập test, gồm 2 người đi xe đạp vàng ở `r011.jpg`, người đạp xe ở `r012.jpg`, `r018.jpg`, `r025.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg` và `r034.jpg`.
2. **Gán nhầm mui/capo của chính xe gắn camera thành `car`:** dải bóng phản chiếu kính lái và capo sát cạnh dưới (`y ≈ 268–300`) bị YOLO26x gán thành 1–2 box `car` lớn trên 16/30 ảnh tập train (như `r045.jpg`, `r047.jpg`, `r050.jpg`, `r058.jpg`, `r061.jpg`, `r068.jpg`) và trên `r019.jpg`, `r030.jpg` của tập test.
3. **Gán nhầm vật thể nền không phải phương tiện/người:** biển hiệu nhà thờ màu xanh ở `r031.jpg`, bụi cây tối sát lề phải ở `r077.jpg`, vật trang trí/biển nhỏ ở `r014.jpg`, chân biển báo ở mép trái `r027.jpg` và vật thể ven đường ở `r030.jpg`.
4. **Cắt cụt đầu hoặc bỏ sót người đi bộ bị che ô vuông ẩn danh khuôn mặt:** vì phần mặt bị phủ khối chữ nhật xám/nâu, model chỉ đóng khung từ vai trở xuống trên `r024.jpg` (2 người băng qua đường), `r025.jpg`, `r026.jpg`, và ở `r058.jpg` model vừa cắt cụt 1 người vừa bỏ sót hoàn toàn 3 người đi bộ khác cùng nhóm. Ngoài ra, đã bổ sung người đi bộ nhỏ trong bóng râm bị sót (`r015.jpg`, `r011.jpg`, `r068.jpg`) và xe bị sót như xe tải thùng trắng lớn bị cột đèn chia đôi ở `r053.jpg`, xe van/tải trắng ở `r016.jpg`, xe đỗ ở `r029.jpg` và `r034.jpg`.
5. **Box trùng lặp và ôm vùng bị che khuất:** xóa box chồng lấn trên cùng một xe (`r029.jpg`, `r032.jpg`, `r058.jpg`), xóa mảnh xe bị che khuất có diện tích nhìn thấy nhỏ hơn 144 px² (`r019.jpg`, `r020.jpg`), và siết sát phần nhìn thấy ở `r015.jpg`, `r028.jpg`, `r064.jpg`.

**Trường hợp khó quyết định:** ở `r028.jpg`, phương tiện màu trắng sát mép trái bị thân cây lớn che gần hết nửa trái và có kiểu cửa gập đứng khá giống xe trung chuyển (giữa `van` và `xe buýt`), lại bị gán sẵn hai box lồng nhau (một box ôm luôn cả thân cây, một box chỉ ôm phần lộ ra bên phải thân cây). Sau khi phóng to đối chiếu chiều cao xe với người đứng ngay cạnh, tôi xóa box ôm vùng che qua thân cây và chỉ giữ box sát phần nhìn thấy. Một ca tương tự là người đang ngồi trên xe đạp chống chân bên lề phải `r029.jpg` và người đạp xe trong vùng tối sát cột đèn phải của `r021.jpg`: khi phóng to và tăng sáng đều thấy rõ khung và bánh xe đạp nên cả hai được loại khỏi lớp `person` để nhất quán quy tắc.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 66.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.9 | 69.1 | 26.8 | 76.8 |
| synth_only | 33.8 | 50.3 | 17.3 | 99.8 |

Kết quả hai baseline cho thấy khoảng cách miền rất lớn: `synth_only` đạt gần tuyệt đối trên ảnh mô phỏng (**99.8 AP50**) nhưng tụt xuống chỉ còn **33.8 AP50** trên ảnh thật (chênh **66.0 điểm AP50**, `Recall` chỉ đạt `31.5%`). Trong khi đó `real_only` dù chỉ có 30 ảnh train vẫn đạt **47.9 AP50** trên ảnh thật (`car = 69.1`), nhưng `person` rất yếu (**26.8**) vì tập `real_train` chỉ có đúng 15 nhãn `person` (chủ yếu ở xa, kích thước nhỏ).

Quan sát ảnh bỏ sót `results/synth_only_misses.jpg` (6 ảnh sót nhiều nhất gồm `r028.jpg`, `r015.jpg`, `r011.jpg`, `r020.jpg`, `r032.jpg`, `r026.jpg`) kết hợp kiểm tra batch huấn luyện `results/synth_only_batch.jpg`:

- Trong `r015.jpg`, `synth_only` bỏ sót cả hai ô tô trắng cỡ lớn đỗ sát lề phải và toàn bộ 5 người đi bộ đứng trong vùng bóng râm vỉa hè trái.
- Trong `r011.jpg`, model bỏ sót chiếc xe tải thùng Penske màu trắng nổi bật giữa khung hình cùng cả 3 người đi bộ cỡ nhỏ phía sau; tương tự ở `r028.jpg` và `r026.jpg`, hầu hết dãy xe đỗ san sát và nhóm người đi bộ dưới tán cây tối đều bị bỏ lọt.

Nguyên nhân cốt lõi của domain gap đến từ ba khác biệt rõ rệt giữa ảnh thật và ảnh mô phỏng CARLA:

1. **Ánh sáng, thời tiết và kết cấu bề mặt:** 224/448 ảnh synthetic là cảnh ban đêm kèm mưa bóng loáng hoặc sương mù dày, bề mặt CGI mịn và đồng nhất; ngược lại toàn bộ ảnh thật đều là ban ngày nắng hoặc râm với bóng cây tương phản gắt, lóa nắng và phản chiếu kính lái.
2. **Mật độ vật thể, kích thước và che khuất:** ảnh synthetic rất thưa (thường chỉ 1 người đi bộ và 0–1 xe đứng tách biệt giữa đường trống), còn ảnh thật có hàng xe đỗ nối đuôi che khuất nhau, nhiều loại xe đa dạng (bán tải, van, xe tải thùng) và nhiều vật thể ở xa rất nhỏ (`12–25 px`).
3. **Thiên lệch nền từ xe buýt CARLA không gán nhãn:** gần một nửa tập synthetic (107/108 ảnh ban ngày không có ô tô và nhiều ảnh có khe nhỏ lộ ra dưới gầm) có một chiếc xe buýt CARLA trắng–xanh cỡ lớn chắn ngang đường làm nền âm. Điều này vô tình dạy `synth_only` bỏ qua các phương tiện màu trắng dáng hộp cỡ lớn ngoài đời thực như xe tải Penske ở `r011.jpg` hay ô tô trắng ở `r015.jpg`.

## 3. Quá trình thử nghiệm

Trước khi lọc dữ liệu, tôi khảo sát toàn bộ 448 ảnh synthetic (`data/synth.csv` và lưới ảnh trực quan) và phát hiện: 224 ảnh là ban đêm (`night=1`), 108 ảnh ban ngày có `n_car=0` thì 107 ảnh bị xe buýt CARLA chắn ngang đường và 1 ảnh lỗi tường (`train-s-04-0041`), còn trong 116 ảnh ban ngày có `n_car >= 1` vẫn có 17 ảnh bị xe buýt chắn (box `car` chỉ là dải hẹp 4–7 px dưới gầm như `m045`, `train-s-03-0011`) và 2 ảnh lỗi box capo/đâm sát camera (`mix-s-04-0023`, `train-s-03-0054`). Tôi lập danh sách loại 34 ảnh lỗi (19 ảnh ban ngày + 15 ảnh đêm tương tự) vào `experiments/synth_exclude.txt`. Khi kết hợp lọc `night: 0`, `min_car: 1` và `exclude: "experiments/synth_exclude.txt"`, tập mô phỏng còn đúng **97 ảnh ban ngày sạch** (119 `car`, 103 `person`). Toàn bộ các thử nghiệm đều giữ nguyên `scripts/augment.py` gốc (không chỉnh sửa mã nguồn) để đảm bảo tái lập chuẩn.

Diễn biến 12 thử nghiệm có kiểm soát (thay đổi từng yếu tố một trước khi kết hợp):

1. **`mix_s200`** (30 thật + 200 synthetic chưa lọc, 400 bước, 480, freeze 10):
   - *Giả thuyết:* Bổ sung 200 ảnh synthetic giàu `person` sẽ nâng AP50 ảnh thật so với `real_only` (`47.9`).
   - *Kết quả:* Giảm xuống **45.4** (`car = 69.2`, `person = 21.5`, `AP50 synth = 99.8`). Xem `results/mix_s200_batch.jpg`, cả 8/8 ảnh trong batch đầu đều là synthetic (nhiều cảnh đêm, sương và xe buýt chắn ngang) khiến tỷ lệ ảnh thật chỉ còn 13% và bị miền mô phỏng lấn át.
   - *Quyết định:* Giảm mạnh số lượng synthetic xuống `100` để giữ ảnh hưởng của tập ảnh thật.

2. **`mix_s100`** (30 thật + 100 synthetic chưa lọc):
   - *Giả thuyết:* Giảm `synth.count` từ `200` xuống `100` sẽ tránh lấn át ảnh thật và tăng AP50.
   - *Kết quả:* Tăng lên **49.5** (`+4.1` so với `mix_s200`, `+1.6` so với `real_only`), trong đó `person` tăng từ `26.8` lên `31.9` nhưng `car` giảm về `67.0`. Soát `results/mix_s100_batch.jpg` thấy cả 6/6 ảnh synthetic trong batch vẫn dính xe buýt CARLA chắn đường hoặc cảnh tối/hầm.
   - *Quyết định:* Giữ gần nguyên lượng synthetic (`97`) nhưng áp dụng bộ lọc sạch ban ngày và `synth_exclude.txt`.

3. **`mix_s97_clean`** (30 thật + 97 synthetic ban ngày sạch, `night=0, min_car=1, exclude`):
   - *Giả thuyết:* Loại bỏ ảnh đêm/sương và xe buýt chắn ngang sẽ giảm nhiễu miền và tăng độ chính xác nhận diện `car`.
   - *Kết quả:* Đạt **49.8**, trong đó **`car` tăng vọt +7.7 điểm từ `67.0` lên `74.7`** và `Precision` tăng lên `75.7%`, dù `person` tụt về `24.8`. Quan sát `results/mix_s97_clean_batch.jpg` xác nhận toàn bộ 8 ảnh trong batch đều là đường phố ban ngày thông thoáng, khung nhãn khớp sát xe và người.
   - *Quyết định:* Giữ tập dữ liệu sạch `30+97` làm nền tảng và bật riêng nhóm augmentation đơn giản để đa dạng hóa kích thước và độ sáng bóng râm cho `person`.

4. **`aug_simple`** (chỉ bật augmentation đơn giản: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.6`, `hsv_v=0.4`, `scale=0.5`, `translate=0.1`):
   - *Giả thuyết:* Lật ngang, biến đổi màu/độ sáng HSV và co giãn tỷ lệ sẽ thu hẹp chênh lệch ánh sáng–bóng râm và mở rộng phổ kích thước người đi bộ từ nhỏ đến cận cảnh.
   - *Kết quả:* Bước nhảy mạnh lên **57.5** (`+7.7` so với `mix_s97_clean`, `+9.6` so với `real_only`), **`person` tăng vọt +14.2 điểm lên `39.0`** và `car` lên `76.1`. Soát `results/aug_simple_batch.jpg` cho thấy vật thể vẫn rõ nét sau thu phóng và đổi sáng, các box khớp chính xác; trong `results/aug_simple_misses.jpg`, model lần đầu bắt trọn cả hai người đi bộ cỡ lớn ở `r024.jpg`.
   - *Quyết định:* Giữ bộ augmentation đơn giản và bổ sung thêm augmentation nâng cao `mosaic`.

5. **`aug_mosaic`** (thêm duy nhất `mosaic=0.8` lên trên `aug_simple`):
   - *Giả thuyết:* Ghép 4 khung hình thật và synthetic trong cùng ảnh huấn luyện sẽ phá vỡ thói quen dựa vào nền simulator và bổ sung nhiều vật thể nhỏ hơn.
   - *Kết quả:* Tăng lên **58.8** (`car = 73.5`, **`person = 44.1`** tăng `+5.1`, `Recall = 60.8%`). Kiểm tra `results/aug_mosaic_batch.jpg` cho thấy các mảnh ảnh thật (`r077`, `r046`) và CARLA (`train-s-03-0052`) ghép tự nhiên, box cắt theo biên mảnh hoàn toàn chính xác; `r026.jpg` và `r032.jpg` rời khỏi nhóm 6 ảnh sót nhiều nhất.
   - *Quyết định:* Thử bổ sung augmentation offline nâng cao gồm chuyển phong cách miền `FDA` và dán vật thể nhỏ.

6. **`aug_offline_fda_paste`** (từ `aug_mosaic`, thêm `offline`: `copies=1, apply_to="all", style="fda", paste_car=4, paste_person=3, blur=0.6, noise=6, jpeg=20`, 400 bước):
   - *Giả thuyết:* Mượn biên độ tần số thấp từ ảnh thật bằng FDA kết hợp dán thêm xe/người nhỏ sẽ giảm domain gap màu sắc và tăng mật độ vật thể.
   - *Kết quả:* Giảm xuống **51.0** (`car = 69.3`, `person = 32.7`). Kiểm tra trực quan `results/aug_offline_fda_paste_augmented.jpg` lập tức chỉ ra nguyên nhân: phép `FDA` tạo vệt loang màu và quầng xanh/hồng (FFT ringing) rất rõ trên cả bầu trời lẫn mặt đường (kể cả trên ảnh thật `r045.jpg`), dù vị trí và tỷ lệ các xe/người dán thêm lại khá hợp lý. Đồng thời, tập ảnh tăng lên 254 khiến 400 bước chỉ chạy 13 epoch (chưa hội tụ, `box_loss = 1.081`) và tỷ lệ ảnh thật sạch bị loãng xuống 12%.
   - *Quyết định:* Loại bỏ FDA; quay lại nhánh tốt nhất `aug_mosaic` (`58.8`) để kiểm tra riêng việc tăng trọng số ảnh thật (`real=3`) và tăng số bước lên `1000`.

7. **`bal_real3_iter1000`** (từ `aug_mosaic`, tăng `real=3` và `iterations=1000` → 90 thật + 97 synthetic, 42 epoch):
   - *Giả thuyết:* Cân bằng số lượt ảnh thật với synthetic và tăng số bước sẽ giúp model hội tụ tốt hơn dưới augmentation mạnh.
   - *Kết quả:* Đạt **53.3** (`car = 74.0`, `person = 32.6`, `Recall` tăng lên `63.1%` nhưng `Precision` giảm còn `71.9%`). Phân tích lỗi cho thấy lặp nguyên bản 30 ảnh thật 3 lần qua 42 epoch làm model khớp quá mức vào 15 mẫu `person` ít ỏi của tập train (mAP50 train lên `0.962`) và tăng vọt dự đoán thừa `person` (`fp` từ 14 lên 21 trên cột đèn, thùng rác và người đạp xe).
   - *Quyết định:* Không lặp nguyên bản ảnh thật quá nhiều; quay lại `aug_mosaic` (`58.8`) và nâng độ phân giải đầu vào `imgsz` lên `640`.

8. **`aug_mosaic_640`** (từ `aug_mosaic`, chỉ đổi duy nhất `imgsz` từ `480` lên `640`):
   - *Giả thuyết:* Tăng `imgsz` lên `640` cung cấp thêm ~78% diện tích đặc trưng cho ô tô ở xa (`12–20 px`) và giúp phân biệt rõ người đi bộ với cột/biển báo.
   - *Kết quả:* Đột phá lên **65.7** (`+6.9` so với bản 480 và `+17.8` so với `real_only`): **`car` nhảy lên `81.5` (+8.0)**, **`person` đạt `49.9` (+5.8)**, `Recall = 70.8%`, `Precision = 80.7%`. Trên `results/aug_mosaic_640_misses.jpg`, nhiễu giả trên cột đèn/thùng rác ở `r032.jpg` gần như biến mất và `r011.jpg` thoát khỏi top 6 ảnh bỏ sót.
   - *Quyết định:* Kiểm tra xem việc mở khóa toàn bộ backbone (`freeze=0`) ở độ phân giải 640 có giúp thích nghi miền sâu hơn không.

9. **`aug_mosaic_640_unfreeze`** (từ `aug_mosaic_640`, chỉ đổi duy nhất `freeze` từ `10` xuống `0`):
   - *Giả thuyết:* Fine-tune cả 10 tầng backbone đầu sẽ giúp đặc trưng cấp thấp thích nghi hơn với góc camera hành trình ở `imgsz=640`.
   - *Kết quả:* Giảm mạnh về **59.3** (`-6.4`, `car = 78.2`, `person = 40.4`, `Recall` tụt từ `70.8%` xuống `58.5%`). Với dữ liệu thật ít (30 ảnh), mở khóa backbone làm quên đặc trưng tổng quát của pretrained COCO và khớp quá mức vào kết cấu CARLA.
   - *Quyết định:* Khóa cố định `freeze=10` và quay lại áp dụng dán vật thể offline theo cách khắc phục triệt để lỗi của lượt 6: bỏ FDA, chỉ dán trực tiếp lên nền ảnh thật (`apply_to="real"`).

10. **`aug_640_real_paste`** (từ `aug_mosaic_640`, thêm `offline`: `copies=1, apply_to="real", paste_car=3, paste_person=3, blur=0.4, noise=4, jpeg=15`, tăng `iterations=500` để giữ đúng 25 epoch cho 157 ảnh):
    - *Giả thuyết:* Dán thêm người đi bộ và xe nhỏ trực tiếp lên nền đường California thật (không dùng FDA, làm mềm viền nhẹ bằng `blur/noise/jpeg`) sẽ bổ sung hàng chục mẫu `person` trên đúng bối cảnh thật mà không gây học thuộc.
    - *Kết quả:* Tăng lên **68.2** (`+2.5` so với `aug_mosaic_640`, `+20.3` so với `real_only`), **`person` tăng mạnh +5.5 điểm lên `55.4`** và `car` giữ vững `80.9`. Quan sát `results/aug_640_real_paste_augmented.jpg` xác nhận ảnh hoàn toàn sạch vệt loang màu, vật thể dán bám tự nhiên theo đường chân trời và viền ghép hòa vào mặt đường rất mượt.
    - *Quyết định:* Tăng `offline.copies` lên `2` (`60` bản dán đa dạng) kết hợp `iterations=600` (giữ đúng 25 epoch) để cân bằng ~50/50 giữa 90 ảnh nền thật đa dạng và 97 ảnh synthetic sạch.

11. **`aug_640_real_paste2`** (từ `aug_640_real_paste`, tăng `copies=2`, `paste_car=4`, `iterations=600` → `30+97+60 = 187` ảnh, 25 epoch):
    - *Giả thuyết:* Tăng lên 2 bản sao dán đa dạng trên nền thật giúp cân bằng miền (~48% nền thật / 52% synthetic sạch) mà mỗi bản có vị trí và kích thước vật thể khác nhau nên tránh overfitting như `bal_real3_iter1000`.
    - *Kết quả:* Đạt đỉnh **68.8** (`+20.9` so với `real_only`): `car = 80.8`, **`person = 56.7` (`+29.9` so với `real_only`)**, **`Recall` đạt cao nhất `73.1%`**, `AP50 synth = 100.0`. Kiểm tra `results/aug_640_real_paste2_augmented.jpg` và `results/aug_640_real_paste2_batch.jpg` cho thấy ảnh dán (ví dụ `r055`, `r053_c2`) rõ nét, box khít vật thể; trên `results/aug_640_real_paste2_misses.jpg`, cả `r024.jpg` và `r026.jpg` thoát khỏi top 6 bỏ sót và model lần đầu phát hiện được 2/5 người đi bộ nhỏ trong bóng râm vỉa hè trái `r015.jpg`.
    - *Quyết định:* Thử thêm `mixup=0.15` để xem có nâng `Precision` (`74.8%`) lên nữa hay không.

12. **`aug_640_real_paste2_mixup`** (từ `aug_640_real_paste2`, chỉ thêm duy nhất `mixup=0.15`):
    - *Giả thuyết:* Pha trộn ảnh mềm `mixup` giúp điều chuẩn phân loại và giảm dự đoán thừa.
    - *Kết quả:* `Precision` tăng nhẹ từ `74.8%` lên `76.1%`, nhưng tổng AP50 giảm xuống **65.7** (`car = 79.6`, `person = 51.8`, `Recall` giảm từ `73.1%` về `68.5%`). Soát `results/aug_640_real_paste2_mixup_batch.jpg` (ví dụ `r065.jpg`) thấy hiệu ứng chồng ảnh bán trong suốt làm mờ các vật thể nhỏ và xa, gây giảm khả năng phát hiện.
    - *Quyết định:* Dừng thử nghiệm và chốt **`aug_640_real_paste2`** làm cấu hình tốt nhất.

## 4. Kết quả và kết luận

Bảng tổng hợp từ lệnh `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.9 | 69.1 | 26.8 | 58.5 | 71.7 | 76.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.8 | 50.3 | 17.3 | 31.5 | 87.2 | 99.8 |
| aug_640_real_paste2 | 30+97+60 | 600 | 640 | 10 | 68.8 | 80.8 | 56.7 | 73.1 | 74.8 | 100.0 |
| aug_640_real_paste | 30+97+30 | 500 | 640 | 10 | 68.2 | 80.9 | 55.4 | 68.5 | 78.8 | 99.4 |
| aug_640_real_paste2_mixup | 30+97+60 | 600 | 640 | 10 | 65.7 | 79.6 | 51.8 | 68.5 | 76.1 | 99.7 |
| aug_mosaic_640 | 30+97+0 | 400 | 640 | 10 | 65.7 | 81.5 | 49.9 | 70.8 | 80.7 | 99.5 |
| aug_mosaic_640_unfreeze | 30+97+0 | 400 | 640 | 0 | 59.3 | 78.2 | 40.4 | 58.5 | 71.0 | 99.0 |
| aug_mosaic | 30+97+0 | 400 | 480 | 10 | 58.8 | 73.5 | 44.1 | 60.8 | 73.8 | 98.8 |
| aug_simple | 30+97+0 | 400 | 480 | 10 | 57.5 | 76.1 | 39.0 | 60.0 | 74.3 | 98.8 |
| bal_real3_iter1000 | 90+97+0 | 1000 | 480 | 10 | 53.3 | 74.0 | 32.6 | 63.1 | 71.9 | 99.7 |
| aug_offline_fda_paste | 30+97+127 | 400 | 480 | 10 | 51.0 | 69.3 | 32.7 | 60.8 | 70.5 | 99.8 |
| mix_s97_clean | 30+97+0 | 400 | 480 | 10 | 49.8 | 74.7 | 24.8 | 60.0 | 75.7 | 99.5 |
| mix_s100 | 30+100+0 | 400 | 480 | 10 | 49.5 | 67.0 | 31.9 | 58.5 | 73.1 | 99.8 |
| mix_s200 | 30+200+0 | 400 | 480 | 10 | 45.4 | 69.2 | 21.5 | 55.4 | 70.6 | 99.8 |

**Cấu hình đã chọn:** **`aug_640_real_paste2`** (`experiments/aug_640_real_paste2.json`). So với baseline `real_only` (`47.9`), cấu hình đã chọn cải thiện **+20.9 điểm AP50** trên tập 24 ảnh thật (đạt **68.8 AP50**), với `car` tăng **+11.7 điểm** (`69.1 → 80.8`), `person` tăng **+29.9 điểm** (`26.8 → 56.7`) và `Recall` tăng **+14.6 điểm phần trăm** (`58.5% → 73.1%`). Các yếu tố đóng góp lớn nhất và ổn định nhất là: (1) lọc bỏ ảnh synthetic ban đêm và xe buýt chắn ngang (`night=0, min_car=1, synth_exclude.txt`), (2) kết hợp augmentation đơn giản (`fliplr`, `hsv`, `scale`, `translate`) với `mosaic=0.8`, (3) tăng độ phân giải `imgsz=640` đồng thời giữ `freeze=10` để bảo toàn backbone pretrained, và (4) dán vật thể nhỏ (`paste_car=4, paste_person=3`, 2 bản sao có làm mềm biên nhẹ) trực tiếp lên nền ảnh thật để bổ sung đa dạng `person` và `car` ở tỷ lệ miền cân bằng ~50/50.

**Giới hạn của bằng chứng:** việc so sánh và chọn cấu hình tốt nhất qua 12 thử nghiệm liên tiếp trên **cùng một tập 24 ảnh thật (`test_real`)** có nguy cơ gây sai lệch chọn lọc (selection bias / khớp ngầm vào tập so sánh). Tập `test_real` có kích thước nhỏ — đặc biệt lớp `person` chỉ gồm đúng **25 box** — nên thay đổi 1–2 dự đoán đúng/sai đã có thể làm dao động AP50 của `person` từ 3–4 điểm và tổng AP50 gần 2 điểm; ngoài ra, cả 12 thử nghiệm đều chạy với một `seed=0` duy nhất nên chưa định lượng phương sai theo seed. Một giới hạn khác là dữ liệu thật hiện có đều chụp ban ngày và cấu hình đã lọc bỏ ảnh synthetic ban đêm (`night=0`), vì vậy dù các cải tiến lớn đều có cơ sở nhất quán (cả 4 cấu hình 640px với `freeze=10` đều vượt `real_only` từ `+17.8` đến `+20.9` điểm), hiệu năng thực sự cần được xác nhận trên tập chấm độc lập của Coach và sẽ khó tổng quát tốt nếu triển khai sang điều kiện lái xe ban đêm hoặc mưa lớn.
