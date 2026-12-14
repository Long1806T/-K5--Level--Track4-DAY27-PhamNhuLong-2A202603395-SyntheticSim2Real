# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603395
- **Họ và tên:** Phạm Như Long
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ **tăng ảo** (dự đoán +15 đến +30 điểm %). Các khung liền kề của cùng một cảnh gần như giống hệt nhau (cùng nền tĩnh), nên model chỉ cần nhớ cảnh đã thấy ở train là đoán đúng khung ở val; chia theo cảnh mới đo đúng khả năng tổng quát sang cảnh mới. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa tăng ít hoặc không tăng, có thể còn giảm, vì khoảng 1/3 mẫu mang nhãn sai (thiếu vật bị gán y=1, vật ma bị gán y=0) kéo ranh giới quyết định sai hướng; ban ngày có thể tụt nhẹ F1/precision. Tôi đoán trộn bừa kém hơn rõ so với trộn đã lọc. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. 24 khung chỉ đến từ vài cảnh, lặp ×15 không thêm thông tin mới; ESS (Kish) của cả tập sẽ thấp hơn nhiều so với tổng lượt danh nghĩa, và model dễ học thuộc nền của vài cảnh đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê log thật (Targeted DR) tốt hơn. Nhiễu quá rộng (rớt 78 %, biên độ ±340 %) phá tín hiệu phân lớp trong kênh đêm mưa, model gần như không học được gì từ sim; Targeted DR đưa sim về đúng thang đo + đúng tỷ lệ rớt tín hiệu của dữ liệu thật. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` (và precision ban ngày) sẽ tụt trước, có thể trước cả recall ban ngày: model nghiêng về kênh đêm mưa và báo động giả nhiều hơn ở ban ngày. Recall đêm mưa có thể vẫn tăng nên chỉ nhìn recall sẽ không thấy vấn đề. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0,972, đêm mưa `night_rain` = 0,617, `macro_recall` = 0,890 (overall recall = 0,905).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0,864, độ thổi phồng `optimism_gap` = +0,247 (+24,7 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): night_rain chỉ chiếm 120/612 khung val (~20 %), nên overall recall 0,905 bị `day_clear` (360 khung, recall 0,972) kéo lên và che lỗ hổng 0,617 ở đêm mưa. Bản chia theo khung tệ hơn nữa: mỗi cảnh có 2 khung ở val và 4 khung ở train (`leaky_leakage_check`: 216 cảnh dùng chung, 100 % khung val bị rò). Các khung cùng cảnh có chung 10 kênh nền tĩnh (22..31), nên model nhận ra cảnh đã thấy thay vì nhận ra người/xe trong mưa; recall đêm mưa nhảy lên 0,864 và che mất sự cố. Bản chia theo cảnh (`honest` và `group_scene_split`) đều có `shared_scene_count = 0`.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Khoảng 1/3 mẫu lỗi nhãn, kèm mẫu trùng và mẫu rò rỉ từ val. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | 205 bị loại (68 thiếu vật / 68 lệch hộp / 69 vật ma), còn 435 (giữ 68,0 %) | Precision mẫu sạch trên tập kiểm tay = 1,00 (41 mẫu giữ trong 60 mẫu kiểm tay, `dirty_rejection_recall` = 1,00) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | 129 bị loại (25 rò rỉ val + 104 trùng gần), còn 306 | Lọc rò rỉ chạy trước khử trùng; nếu để 25 mẫu gần như chép lại từ val night_rain, điểm val bị thổi phồng giống CP1. Bước ngân sách bất định sau đó chọn 140/306 mẫu. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215,3 | So với số lượt danh nghĩa = 852 (672 khung khác + 12 khung đêm mưa × 15); 852 mẫu mới độc lập cho ESS = 852 |

Ghi chú: dữ liệu MSHV của tôi chỉ có 12 khung đêm mưa thật trong train (2 cảnh × 6 khung), không phải 24. Oversample không tạo thông tin mới, chỉ dồn trọng số vào 12 khung đó nên ESS bị trần ở 215 (~25 % danh nghĩa). Tuy vậy, trên val của tôi, oversample ×15 cùng ngân sách vẫn đạt recall đêm mưa 0,850 với F1 ban ngày 0,970 (`baselines_same_budget`), không tệ. Vì chỉ có 2 cảnh nguồn, tôi không tin kết quả này tổng quát được sang cảnh đêm mưa khác (nền, góc máy khác).

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0,231, khoảng cách chuẩn L2 `mean_l2_gap` = 9,80. Sim làm sạch: bỏ 9 khung NaN/Inf + 4 khung gai nhiễu, giữ 407/420.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
|---|---|---|---|
| `real_only` | 0,617 | 0,972 | 0,980 |
| `raw_sim` | 0,517 | 0,450 | 0,523 |
| `wide_dr` (rớt 78 %, jitter 3,4) | 0,583 | 0,950 | 0,950 |
| `targeted_dr` | **0,900** | 0,911 | 0,937 |

  `raw_sim` thất bại cả hai phía. Kênh đêm mưa trong sim bị phóng đại biên độ và dịch tâm (L2 gap 9,8), kênh ban ngày bị dịch theo hướng `W_DAY`, và sim không có rớt tín hiệu. Model học ngưỡng theo thang đo sim nên khi gặp dữ liệu thật thì đặt sai ngưỡng: recall đêm mưa còn thấp hơn `real_only`, còn F1 ban ngày sập xuống 0,52. `wide_dr` có nhiễu quá rộng (rớt 78 % phần tử, biên độ ×(1±3,4)) nên tín hiệu lớp trong sim gần như mất hết; model học được rất ít từ sim nên kết quả gần `real_only` (0,583). `targeted_dr` chuẩn hoá theo kênh về đúng mean/std của các phần tử còn tín hiệu trong log thật, rồi rớt đúng 23 % như log thật, nên đặc trưng sim nằm đúng miền thật: recall đêm mưa +38 điểm % so với `raw_sim`. Đổi lại, F1 ban ngày tụt 4,3 điểm ở trọng số cố định 30 % sim; CP5 xử lý việc này bằng rào bảo vệ ban ngày.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0,10; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0,20; 0,30; 0,45; 0,65; 0,85. Ghi chú: α = 0,20 còn F1 ban ngày 0,949 (trên mức sàn 0,940) nhưng bị loại vì recall ban ngày 0,928 < 0,932; các α từ 0,30 trở lên vi phạm cả F1 lẫn recall (nếu không có tỷ lệ nào bị loại, ghi `không có` và đối chiếu thêm `precision` ban ngày trong `candidate_v2.json`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0,35 (FPR ban ngày = 0,033), sai số hiệu chuẩn `ECE` = 0,037. Ở ngưỡng 0,35: F1 đêm mưa = 0,894 (recall 0,917), F1 ban ngày = 0,972.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0,617, F1 ban ngày = 0,980.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0,467, F1 ban ngày = 0,747.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 0,833, F1 ban ngày = 0,961 (ngưỡng 0,5); sau hiệu chuẩn ngưỡng 0,35: recall đêm mưa 0,917, F1 ban ngày 0,972.
  - Thử thách mở `build_v2_recipe` trên dữ liệu của tôi (chấm trên chính val nên là số lạc quan): ngưỡng 0,35, F1 đêm mưa 0,942, F1 ban ngày 0,964, ECE 0,013. Công thức: Label Trust (siết ngưỡng nếu precision kiểm tay < 0,97) → khử rò rỉ/trùng → sanitize + Targeted DR → quét nguồn {gen, sim, gen+sim} × α ∈ [0,05; 0,70] cùng ngân sách → Platt scaling 1 chiều trên val để hạ ECE → chọn ngưỡng tối đa F1 đêm mưa với phạt khi F1 ban ngày tụt quá 1,8 điểm. Tôi tự kiểm tra trên 18 gói khó hơn sinh bằng `data/generate.py` (nhiễu nhãn tới 48 %, dropout tới 38 %, sim lệch nặng hơn), chấm trên tập test tách riêng; điểm phân bậc trung bình ~93 %.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập test bẫy có 240/300 mẫu lấy từ chính dữ liệu tổng hợp đã dùng để train, nên điểm trên đó đo độ khớp với phân phối tổng hợp chứ không đo hiệu năng thật. Đường này tăng gần như đơn điệu theo α (0,74 ở α=0 → 0,947 ở α=0,45 → vẫn 0,93 ở α=0,85), trong khi F1 ban ngày trên val thật rơi từ 0,980 xuống 0,857. Nếu chọn α theo nó, ta sẽ phát hành mô hình α cao: báo động giả ban ngày nhiều hơn và tụt recall ban ngày, đúng kiểu quên nhóm cũ. Thước đo phát hành phải là tập thật chia theo cảnh, không chứa ảnh sinh, có rào bảo vệ theo lát cắt.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`audit.optimism_gap`): trả `honest - leaky` nên dấu bị ngược, độ thổi phồng ra -0,247 thay vì +0,247; báo cáo sẽ nói bản chia theo khung bi quan hơn, tức che mất rò rỉ cảnh.
  - `B2` (`label_trust.box_area`): nhân `(x2-x1)*(y2-y1)` không chặn 0, nên hộp ngược (x2<x1, y2<y1) cho diện tích dương. Hộp giao của hai hộp rời nhau vì thế có diện tích dương, làm IoU dương giả; hộp rỗng [-1,-1,-1,-1] cũng không bị coi là thiếu vật. Sửa bằng `clip(w, 0) * clip(h, 0)`.
  - `B3` (`sim_adapt.channel_mean_std`): tính một mean/std chung cho cả ma trận thay vì theo từng kênh (`axis=0`). Chuẩn hoá trong Targeted DR khi đó không sửa được lệch thang đo theo kênh của sim (kênh 16..21 phóng đại gấp ~3,2–4,4 lần, kênh 0..9 co 0,35), nên DR mất tác dụng.
  - `B4` (`mixing.expected_calibration_error`): lấy trung bình đều qua các bin thay vì trọng số `n_b/N`, nên một bin thưa có sai số lớn bị phóng đại (ví dụ test: 0,55 thay vì 0,23). Hậu quả là đánh giá sai mức hiệu chuẩn và có thể loại nhầm model tốt.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Đúng.** Dự đoán tăng ảo +15 đến +30 điểm %; đo được +24,7 điểm % (0,617 → 0,864), do 10 kênh nền tĩnh dùng chung giữa các khung cùng cảnh.
  2. **Đúng một phần.** Recall đêm mưa của trộn bừa giảm thật (0,617 → 0,467), như tôi đã nêu là có thể xảy ra. Nhưng tôi đoán sai mức hại ban ngày: F1 ban ngày không tụt nhẹ mà sập từ 0,980 xuống 0,747. Lý do là "trộn bừa" gồm cả sim chưa qua DR, mà riêng `raw_sim` ở CP4 đã đẩy F1 ban ngày xuống 0,523 vì kênh ban ngày của sim bị dịch tâm. Tôi chỉ tính đến nhiễu nhãn, chưa tính lệch miền của sim.
  3. **Đúng về ESS, nhưng hiệu năng thì khác dự đoán.** ESS = 215 so với 852 lượt danh nghĩa. Tuy vậy oversample ×15 trên val vẫn cho recall đêm mưa 0,850 và F1 ban ngày 0,970, cao hơn tôi nghĩ. Tôi giải thích là val đêm mưa cùng phân phối sinh với 2 cảnh train; số lượng cảnh quá ít nên đây là bằng chứng yếu, không phải lý do để bỏ dữ liệu mới.
  4. **Đúng.** Targeted DR 0,900 so với `wide_dr` 0,583 và `raw_sim` 0,517.
  5. **Đúng phần chính, sai phần chi tiết.** Ở α = 0,85, F1 ban ngày tụt từ 0,980 xuống 0,857 trong khi recall đêm mưa lên 0,983. Nhưng tôi đoán F1 sẽ tụt trước recall ban ngày; thực tế ở dữ liệu của tôi, recall ban ngày tụt nhanh hơn (α = 0,20 bị loại vì recall 0,928 trong khi F1 0,949 vẫn qua rào). Cần bảo vệ cả hai chỉ số đúng như `select_mix_ratio` làm.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  - Phát lại log thật đêm mưa từ **cảnh mới** (không thuộc 22 cảnh đêm mưa đang có), chia theo `scene_id`, để kiểm tra 0,917 recall có giữ được không. Val hiện chỉ có 20 cảnh đêm mưa và đã được dùng để chọn α lẫn ngưỡng, nên số này đang lạc quan.
  - Cổng phát hành theo lát cắt: F1/recall `day_clear` không tụt quá 2–4 điểm, FPR ban ngày ≤ 5 % ở ngưỡng 0,35, ECE ≤ 0,06; báo cáo riêng `night_clear` (precision ở ngưỡng 0,35 chỉ còn 0,882, thấp hơn các lát khác).
  - Kiểm thử vòng kín: shadow-mode `det-v2` song song `det-v1`, đo báo động giả trên hành trình ban ngày và phanh hụt trong mưa trước khi bật thật; không dùng bất kỳ tập test nào có ảnh sinh làm thước đo phát hành.
