# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, trọng số COCO), dùng chung cho baseline và mọi vòng. Cấu hình train cố định: 50 epoch, `imgsz=640`, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, chốt ở commit `f7ff3de` (có `labels/test.sha256`), trước mọi kết quả train. Số box: `car` 76, `truck` 14, `pedestrian` 8. `pedestrian` là lớp hiếm nhất.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**
  - *Điểm xuất phát:* danh sách gợi ý của `al.py init --seed 42`. Danh sách này đã trải đều 7 đoạn ghi (R01, R02, R03, R07, R08, R09: 3 ảnh mỗi đoạn; R10: 2 ảnh) và có nhiều tình huống: đường cao tốc vắng, ngã tư có đèn, đường phố trung tâm, đường khu dân cư có hàng cây, nắng chiều ngược sáng hoặc chói lens, công trường có cọc tiêu, xe tải và xe chở hàng.
  - *Vấn đề:* xem từng ảnh thì gần như không có người đi bộ. Chỉ có vài người rất nhỏ ở `d19_137`, `d19_180`, `d19_249`. Trong khi đó `pedestrian` chỉ có 8 box trong test, nên nếu tập train đầu thiếu người đi bộ thì AP50 của lớp này gần như chắc chắn thấp. Ngoài ra có vài ảnh ít giá trị: `d19_047` gần như trùng `d19_007` (cùng xe tải ở R07, cách nhau 3,25 giây), còn `d19_165` tối và gần như trống.
  - *Tôi đổi 4 ảnh, giữ nguyên số đoạn ghi* (vẫn đủ 7 đoạn: R08 4, R01/R02/R03/R09 3, R07/R10 2):
    | Bỏ                                                 | Thêm                      | Lý do                                                 |
    | --------------------------------------------------- | -------------------------- | ------------------------------------------------------ |
    | `d19_165` (R07, đường tối, gần trống)       | `d19_230` (R07, 27,00 s) | người đi bộ bên trái đường, có xe bán tải  |
    | `d19_047` (R07, gần trùng `d19_007`)          | `d19_085` (R08, 35,75 s) | người đi bộ lớn, rõ, đang qua vạch ở ngã tư |
    | `d19_002` (R08, đường vắng 3 xe nhỏ)         | `d19_206` (R08, 54,25 s) | 2 người đi bộ lớn trên vỉa hè, ngược sáng   |
    | `d19_155` (R03, vạch qua đường nhưng trống) | `d19_015` (R03, 42,50 s) | 2 người đi bộ ở xa, nắng chiều                  |
  - *Cách tìm ảnh thay:* tôi chạy model COCO có sẵn (`yolo26n.pt`) trên pool chỉ để lọc ảnh có khả năng chứa người, rồi tự xem từng ảnh để xác nhận. Nhãn vòng 0 vẫn gán tay từ đầu. Số người đi bộ ước tính trong 20 ảnh tăng từ khoảng 4 lên khoảng 10.
  - *Giữ lại có chủ đích:* `d19_039` (đường cao tốc gần như không có xe) là cảnh cao tốc duy nhất và là ví dụ âm, giúp model bớt báo nhầm.
  - *Kiểm tra:* 20 ID khác nhau, đều thuộc `data/pool/images/`. Hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây (đã chạy `check_selection` của `tools/al.py`).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
  - *Xe đen có khung lưới nhìn từ phía sau* (`d19_007`, `d19_047`, `d19_051`, `d19_060`, `d19_191`, `d19_228`): coi là rơ-moóc che xe kéo theo bảng "Trường hợp khó", nên không gán. Xe kéo phía trước không thấy đủ để nhận ra lớp, nên cũng bỏ. Áp dụng như nhau ở mọi ảnh của chuỗi này.
  - *Xe nhà di động (RV/camper) và xe thùng trắng cỡ lớn* (`d19_272`): guideline không nhắc tới. Tôi gán `truck` vì thân xe cao, kín như box truck, không phải xe con chở người.
  - *Pickup lắp mui thùng (camper shell) cao hơn cabin* (`d19_088`): gán `truck` theo dòng "thùng kín lắp thêm".
  - *Van nhỏ chỉ có kính ở cửa trước, thân sau kín và có logo công ty* (`d19_008`, `d19_024`): coi là van chở hàng, gán `truck`.
  - *Xe tải sàn phẳng đứng sau một xe con* (`d19_192`): gán hai box riêng, `car` cho xe con và `truck` cho xe tải, không gộp chung.
  - *Hai xe bị thân cây chia ra nhưng khác màu, khác dáng* (`d19_210`): gán thành hai box. Quy tắc "một box bao cả hai phần" chỉ dùng khi chắc đó là cùng một vật.
  - *Dáng người rất mờ ở xa, cùng một cảnh* (`d19_228`, `d19_047`): giữ hoặc bỏ giống nhau ở cả hai ảnh để nhãn nhất quán. Quyết định cuối: **giữ** ở cả hai ảnh, gán `pedestrian`. Phóng to thì thấy một dáng đứng thẳng có tỉ lệ đầu và thân của người, đứng ở vạch qua đường, cao khoảng 18 px nên đạt ngưỡng 16 px. Nó không phải một chấm tối không rõ hình.
  - *Vệt lóa sáng, bụi cây, tấm biển, ngôi nhà mà model gợi ý là xe* (`d19_210`, `d19_277`, `d19_008`, `d19_234`): xóa, theo dòng "Box thừa".

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model    | Ảnh train | mAP50 | Precision | Recall |    F1 | AP50 car | AP50 truck | AP50 pedestrian |
| -------- | ---------: | ----: | --------: | -----: | ----: | -------: | ---------: | --------------: |
| baseline |          0 | 0.798 |     0.816 |  0.816 | 0.816 |    0.916 |      0.602 |           0.875 |
| round0   |         20 | 0.869 |     0.866 |  0.857 | 0.862 |    0.933 |      0.725 |           0.950 |
| round1   |         35 | 0.869 |     0.791 |  0.888 | 0.837 |    0.914 |      0.736 |           0.958 |
| round2   |         50 | 0.810 |     0.775 |  0.878 | 0.823 |    0.913 |      0.605 |           0.910 |

TP / FP / FN theo lớp, lấy từ `results/*/metrics.json` (ở conf 0,25):

| Model    | car         | truck     | pedestrian |
| -------- | ----------- | --------- | ---------- |
| baseline | 66 / 9 / 10 | 8 / 7 / 6 | 6 / 2 / 2  |
| round0   | 69 / 8 / 7  | 9 / 3 / 5 | 6 / 2 / 2  |
| round1   | 71 / 16 / 5 | 9 / 3 / 5 | 7 / 4 / 1  |
| round2   | 71 / 18 / 5 | 8 / 5 / 6 | 7 / 2 / 1  |

Ghi chú: baseline, round0 và round1 chạy trên GPU Colab. Round2 chạy bằng `tools/train.py` trên máy Mac (GPU `mps`, Ultralytics 8.4.215) vì Colab bị lỗi, với cùng weight, cấu hình và bộ test.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng  | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân                                                                                                                                                                                                                                                                                                                                                                                                          |
| ------ | --------------------------------------------: | ------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| round1 |                                       15 / 15 | 63 / 0 / 0 / 6 / 6                                | `d19_060`, `d19_093`: model vẽ cả box `car` lẫn box `truck` lên cùng một xe (pickup, SUV). Model phân vân giữa hai lớp vì pickup và SUV có dáng gần với xe tải nhỏ. `d19_051`, `d19_191`, `d19_228`: xe khung lưới nhìn từ sau bị gán `truck`, vì model chưa thấy rơ-moóc dạng này trong tập train. `d19_093`: xe buýt bị gán `truck`, vì lớp gần nhất với một xe to, cao là `truck`.                 |
| round2 |                                       15 / 15 | 45 / 1 / 1 / 4 / 7                                | `d19_122`, `d19_140`, `d19_192`: lại có box `car` và `truck` chồng lên nhau trên minivan, pickup và chỗ một xe con đứng trước xe tải sàn phẳng. `d19_210`: vệt lóa sáng ngược nắng bị nhận là `car`. `d19_277`: bụi cây tối bị nhận là `car`. Trong cả hai ảnh, vùng tối hoặc chói không có hình dạng rõ nên model không chắc chắn. `d19_133`: bỏ sót xe tải thùng nằm trong bóng râm đậm. |

*Số box lấy từ `labels/round1.edits.json` và `labels/round2.edits.json`.*

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 tăng từ 0,798 (baseline) lên 0,869 ở round0 và round1, rồi giảm còn 0,810 ở round2. So với baseline, AP50 theo lớp: `car` 0,916 → 0,933 (round0) → 0,913 (round2); `truck` 0,602 → 0,736 (round1, cao nhất) → 0,605 (round2); `pedestrian` 0,875 → 0,958 (round1, cao nhất) → 0,910 (round2). Recall tăng từ 0,816 lên 0,857–0,888, còn precision giảm từ 0,866 (round0) xuống 0,775 (round2), chủ yếu vì số FP của `car` tăng từ 8 lên 18.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Số liệu: `truck` tăng nhiều nhất ở round1 (+0,134 so với baseline) nhưng cũng là lớp kém nhất và dao động nhất (0,605 ở round2, chỉ 14 box test). `pedestrian` tăng +0,083 ở round1 và +0,035 ở round2. `car` gần như không đổi (±0,02). Nhận xét của tôi: lớp tốt nhất là `car` (AP50 luôn trên 0,91), lớp cải thiện nhiều nhất ở round1 và cũng kém nhất là `truck`. Giả thuyết ban đầu của tôi (trước khi có số liệu) là `pedestrian` khó cải thiện nhất, vì chỉ có 8 box test. **Giả thuyết này sai.** `pedestrian` tăng từ 0,875 lên 0,910–0,958, vì tôi đã chủ động thêm ảnh có người đi bộ ở vòng 0 (tập train có khoảng 19 box `pedestrian`), và người đi bộ trong test phần lớn to, rõ, ít bị che. Lớp yếu là `truck`, vì hai lý do. (1) Ít mẫu: trong 50 ảnh train chỉ có khoảng 23 box `truck` so với khoảng 141 box `car` (tỉ lệ khoảng 1 : 6), và trong test chỉ có 14 box, nên mỗi box sai làm AP50 thay đổi nhiều. (2) Ranh giới giữa `car` và `truck` (pickup, van, RV, xe buýt) là chỗ khó nhất của guideline. Như phân tích lỗi bên dưới, cả 6 FN `truck` của round2 đều rơi vào đúng nhóm này.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi). Lấy từ `results/round2/test_predictions.csv`, so với `labels/test.xml`:
  - *Bỏ sót:* `d19_084` có 2 `truck` lớn (box cao 164 px và 125 px) nhưng model không có dự đoán `truck` nào trùng. Box `car` cao 42 px trong cùng ảnh bị đoán thành `pedestrian` (conf 0,27, IoU 0,16). Ngoài ra, `d19_035` và `d19_068` sót `car` cao 16–17 px, sát ngưỡng kích thước. Giả thuyết: mở ảnh `d19_084` ra thì thấy hai "truck" này thật ra là **xe buýt**: bên trái là xe shuttle trắng có dãy cửa kính dọc thân, ở giữa là xe khách lớn nhìn từ phía sau. Guideline ghi rõ "Xe buýt, xe shuttle cỡ lớn: bỏ, không đổi thành `truck`", và nhãn train cũng làm đúng như vậy (ví dụ box xe buýt ở `d19_093` round1 đã bị xóa). Vậy model không đoán `truck` cho hai xe này là đúng theo guideline. Lỗi nằm ở **nhãn test**, được gán trước khi tôi áp dụng đầy đủ guideline. Box `car` cao 42 px bị đoán thành `pedestrian` là một chiếc xe trắng bị che phần lớn, phía trước có vài người đứng sát, nên đặc trưng của người lấn át đặc trưng của xe. Hai xe ở `d19_035` và `d19_068` chỉ cao 16–17 px, mà tập train có ít xe nhỏ cỡ này. Với `freeze=23`, chỉ phần head được học, nên khó cải thiện vật rất nhỏ.
  - *Nhận nhầm:* `d19_037` có một `truck` (box cao 87 px) bị đoán là `car` (conf 0,85). Vị trí box gần đúng (IoU 0,94) nhưng sai lớp, nên tính là 1 FP `car` và 1 FN `truck`. Kiểu lỗi đổi `truck` thành `car` này lặp lại ở `d19_184` (conf 0,90, IoU 0,96), `d19_220` (0,65; 0,94) và `d19_272` (0,54; 0,87): 4 trong 6 FN `truck` của round2. Ngoài ra còn FP không trùng nhãn nào, ví dụ `d19_170` (box `car` conf 0,77). Giả thuyết: box đặt đúng chỗ (IoU khoảng 0,9) nhưng sai lớp, nên model không lỗi vị trí mà lỗi phân lớp. Có hai nguyên nhân. (1) Mất cân bằng lớp: tập train có khoảng 141 box `car` và chỉ khoảng 23 box `truck`, nên với những xe nằm giữa hai lớp, model nghiêng về `car`. (2) Quan trọng hơn là **nhãn test không khớp guideline**. `d19_037` là pickup có giá chở thang, `d19_184` là pickup Ram, `d19_220` là pickup kéo rơ-moóc. Cả ba đều là pickup thùng thấp chuẩn, mà guideline gán `car` ("kể cả có giá"). Nhãn train ở round1 và round2 cũng gán pickup là `car` (ví dụ `d19_060`, `d19_097`, `d19_129`). Model đang làm đúng theo guideline, còn nhãn test thì không. `d19_272` là xe nhà di động (RV), một ca guideline không nhắc tới, và trong train có rất ít RV. Cộng thêm hai xe buýt ở `d19_084`, **cả 6 FN `truck` của round2 đều do nhãn test lệch guideline hoặc rơi vào ca mơ hồ**, không do model thật sự kém. Điều này cũng giải thích vì sao AP50 `truck` giảm ở round2: nhãn round2 sửa thêm các box pickup và minivan thành `car`, nên model càng học theo guideline thì càng lệch với nhãn test. Bộ test đã chốt ở commit `f7ff3de` trước khi train nên tôi không sửa lại, để kết quả các vòng vẫn so sánh được với nhau. Tôi ghi rõ ở đây rằng AP50 `truck` đang bị đánh giá thấp hơn thực tế. Còn FP ở `d19_170`, giả thuyết là một chiếc xe bị bụi cây che phần lớn: nhãn test có thể không có box cho xe này, hoặc box test và box dự đoán ôm hai phần khác nhau của xe nên IoU dưới 0,5.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Ở vòng 0, tôi chọn ảnh để phủ đều đoạn ghi và có thêm người đi bộ. Ảnh model chọn ở round1 và round2 lại dồn vào những ca model không chắc chắn: pickup, minivan và van mà model lẫn giữa `car` và `truck` (`d19_060`, `d19_122`, `d19_140`), xe khung lưới hoặc rơ-moóc (`d19_051`, `d19_191`), xe buýt (`d19_093`), ảnh ngược sáng hoặc lóa (`d19_210`, `d19_101`), bóng râm đậm (`d19_133`, `d19_277`). Nhóm ảnh này ít người đi bộ, nên active learning chủ yếu giúp tách `car` với `truck` và giảm báo nhầm, còn ít giúp lớp `pedestrian`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test nhỏ, với 98 box, trong đó `pedestrian` có 8 box và `truck` có 14 box. Vì vậy chênh lệch AP50 giữa các vòng ở hai lớp này có thể chỉ do 1–2 box và không đủ để kết luận model tốt hơn. Ba đoạn ghi cũng chỉ là vài con đường trong cùng khu vực, với điều kiện ánh sáng tương tự. Các khung hình liên tiếp trong một đoạn ghi lại rất giống nhau. Nên kết quả chỉ nói được model chạy thế nào trên những cảnh này, không suy rộng được cho đường cao tốc, ban đêm, mưa hay thành phố khác. Ngoài ra, các ca khó như RV, xe khung lưới hay dáng người mờ phụ thuộc vào quy ước tôi tự đặt, nên một phần lỗi có thể do cách gán nhãn chứ không do model.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2 vì ba lý do. (1) Kết quả không còn tăng: mAP50 giảm từ 0,869 (round0 và round1) xuống 0,810, precision giảm liên tục từ 0,866 xuống 0,775. (2) Phân tích lỗi cho thấy chỗ cần sửa tiếp là sự không nhất quán giữa nhãn test và guideline ở nhóm pickup, xe buýt và RV, chứ không phải thiếu ảnh train. Nếu làm thêm round3 mà không xử lý chuyện này thì kết quả vẫn khó diễn giải. (3) Colab bị lỗi ở round2, tôi phải chuyển sang train trên máy Mac nên tốn thêm thời gian. Model đã chọn sẵn 15 ảnh cho round3 trong `selections/round3.txt`. Nếu có thêm hai giờ, tôi sẽ: (1) làm round3 và ưu tiên thêm ảnh có người đi bộ, vì đây là lớp hiếm nhất; (2) phóng to và kéo lại cạnh các box tôi tự thêm cho lệch không quá 2 px; (3) xem lại các box còn phân vân (`d19_094`, `d19_101`, `d19_129`, `d19_237`, `d19_241`, `d19_271`); (4) chạy lại train với vài seed để biết chênh lệch AP50 giữa các vòng có thật hay chỉ là nhiễu; (5) tạo một bản nhãn test sửa theo guideline ở commit riêng (xe buýt ở `d19_084` bỏ, pickup ở `d19_037`, `d19_184`, `d19_220` đổi thành `car`), đánh giá lại mọi model trên cả hai bản và báo cáo song song, không ghi đè bản đã chốt.