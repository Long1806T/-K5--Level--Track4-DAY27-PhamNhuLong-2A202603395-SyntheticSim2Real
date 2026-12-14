# Phần mở rộng (Stretch) · Lab Day 27

- **MSHV:** 2A202603395 · **Họ và tên:** Phạm Như Long · **Lớp:** L3
- Mã nằm trong `stretch/` (`common.py`, `tune_trust.py`, `hard_mining.py`), kết quả nằm trong `stretch/results/`. Chạy từ thư mục gốc lab:

```bash
python stretch/tune_trust.py      # ST1 -> stretch/results/st1_tune_trust.json
python stretch/hard_mining.py     # ST2 -> stretch/results/st2_hard_mining.json + fig_st2_hard_mining_*.png
```

- Cả hai script chạy trên 3 gói: `my` (dữ liệu MSHV của tôi, `data/my_data`) và hai fixture công khai `P1`, `P2`. Phần CP5 dùng lại đúng thiết lập của `python run.py all`: chia theo cảnh (`honest_val_mask`), Targeted DR với seed 12, lưới α `0; 0,10; 0,20; 0,30; 0,45; 0,65; 0,85`, chọn α* bằng `select_mix_ratio(max_day_drop=0.04)`.

## ST1 · Hiệu chỉnh ngưỡng Label Trust từ 60 mẫu kiểm tay

**Cách làm.** Quét lưới `min_iou × min_score` trong `[0,05; 0,95]`, bước 0,05 (361 cặp, `max_ghosts = 0`). Chỉ giữ các cặp đạt `clean_precision_kept >= 0,98` trên tập kiểm tay. Trong số đó chọn cặp giữ được nhiều mẫu `gen_pool` nhất. Tôi so sánh hai cách phá hoà:

- **naive:** giữ nhiều mẫu nhất; hoà thì chọn cặp có margin lớn hơn.
- **safe:** chỉ xét cặp có margin ≥ 0,10, rồi mới giữ nhiều mẫu nhất. Margin là khoảng cách nhỏ nhất từ ngưỡng tới `verifier_score` hoặc IoU của các mẫu kiểm tay.

Kết quả ST1 chính thức là quy tắc **safe**.

**Quan sát 1: mẫu sạch và mẫu bẩn tách nhau rất xa, nên lưới gần như phẳng.** Trên tập kiểm tay của tôi:

- `verifier_score` của mẫu sạch thấp nhất là 0,724, còn mẫu thiếu vật cao nhất là 0,299.
- IoU của mẫu sạch thấp nhất là 0,783, còn mẫu lệch hộp nằm ở 0,000–0,038.
- Các mẫu vật ma có IoU cao (0,87–0,98) nhưng bị cổng `ghost_count` chặn.

Vì vậy 357/361 cặp đạt precision ≥ 0,98 (P1: 342/361, P2: 358/361). Ngưỡng mặc định (0,60; 0,55) vốn đã nằm trong khe hở.

| Gói | Cặp | (min_iou, min_score) | margin | Giữ sau Label Trust | IoU < 0,6 trong mẫu giữ | Sau dedup | α* | Recall đêm mưa | F1 ban ngày |
|---|---|---|---|---|---|---|---|---|---|
| my | mặc định | (0,60; 0,55) | 0,174 | 435 | 0 | 306 | 0,10 | 0,833 | 0,961 |
| my | naive | (0,05; 0,70) | 0,012 | 436 | **1** | 307 | 0,10 | **0,800** | 0,964 |
| my | **safe** | (0,55; 0,50) | 0,201 | 435 | 0 | 306 | 0,10 | 0,833 | 0,961 |
| P1 | mặc định | (0,60; 0,55) | 0,177 | 417 | 0 | 311 | 0,20 | 0,950 | 0,951 |
| P1 | naive | (0,05; 0,70) | 0,026 | 418 | **1** | 312 | 0,20 | 0,950 | 0,951 |
| P1 | **safe** | (0,60; 0,50) | 0,182 | 417 | 0 | 311 | 0,20 | 0,950 | 0,951 |
| P2 | mặc định | (0,60; 0,55) | 0,145 | 444 | 0 | 323 | 0,20 | 0,967 | 0,952 |
| P2 | naive = **safe** | (0,45; 0,45) | 0,272 | 444 | 0 | 323 | 0,20 | 0,967 | 0,952 |

**Quan sát 2: tối đa hoá số mẫu giữ dựa trên 60 mẫu kiểm tay là quá khớp.** Trên dữ liệu của tôi, quy tắc naive hạ `min_iou` xuống 0,05 để giữ thêm đúng 1 mẫu. Mẫu đó có IoU 0,059 và nhãn y = 1. Trong cả 3 gói, các mẫu không bị loại vì thiếu vật chia thành hai cụm rời nhau: IoU ≤ 0,065 (toàn mẫu y = 1, ghost = 0, đúng dạng lệch hộp) và IoU ≥ 0,69. Không có mẫu nào nằm giữa hai cụm. Mẫu này nằm trong cụm IoU ≈ 0 của các mẫu lệch hộp, nên gần như chắc chắn là mẫu bẩn mà tập kiểm tay không chứa. Trên tập kiểm tay, precision vẫn bằng 1,00 vì mẫu này không thuộc tập kiểm tay. Chỉ 1 mẫu bẩn đã làm recall đêm mưa ở α* tụt từ 0,833 xuống 0,800 (−3,3 điểm). Với P1, naive cũng giữ thêm 1 mẫu IoU 0,065, nhưng lần này recall không đổi.

**Kết luận ST1.** Với quy tắc safe, thay đổi recall đêm mưa ở CP5 so với ngưỡng mặc định là **0,0 điểm %** trên cả 3 gói (my 0,833; P1 0,950; P2 0,967). Ngưỡng mặc định đã nằm trong khe hở rộng nên không còn gì để cải thiện. Bài học chính là cách đặt ràng buộc: precision ≥ 0,98 trên 60 mẫu là ràng buộc rất yếu (1 mẫu bẩn trong khoảng 40 mẫu giữ đã là 2,5 %). Ngưỡng cần đặt **giữa khe hở** (max-margin) chứ không sát điểm của một mẫu kiểm tay. Nếu dữ liệu thật có khe hở hẹp hơn, nên kiểm tay thêm mẫu ở vùng IoU/score gần ngưỡng thay vì nới ngưỡng.

## ST2 · Hard-mining 50 % so với chọn ngẫu nhiên 50 % ở cùng ngân sách

**Cách làm.** Kho tổng hợp sạch = `gen_pool` sau Label Trust + khử rò rỉ/trùng, cộng `sim_pool` sau sanitize + Targeted DR (giống CP5). Kho có 713 mẫu với `my` (P1: 718, P2: 730).

- det-v1 = head huấn luyện chỉ trên real train.
- **hard-mining:** giữ ⌊N/2⌋ mẫu có `|p − 0,5|` nhỏ nhất.
- **random:** giữ ⌊N/2⌋ mẫu ngẫu nhiên, lặp 10 seed, báo trung bình ± độ lệch chuẩn.
- Cả hai quét cùng lưới α với cùng tổng trọng số `len(real_train)`. Đường "100 % kho sạch" chính là CP5 gốc, dùng làm tham chiếu.

Tập hard không bị lệch lớp hay lệch nguồn: tỷ lệ dương 0,48 so với 0,51 của cả kho, tỷ lệ mẫu sim 0,55 so với 0,57. Mức `|p − 0,5|` trung bình giảm từ 0,290 xuống 0,160.

Đường cong trên dữ liệu `my` (biểu đồ `stretch/results/fig_st2_hard_mining_my.png`):

| α | Recall đêm mưa: 100 % / hard / random | F1 ban ngày: 100 % / hard / random |
|---|---|---|
| 0,00 | 0,617 / 0,617 / 0,617 | 0,980 / 0,980 / 0,980 |
| 0,10 | 0,833 / 0,817 / 0,817 ± 0,017 | 0,961 / 0,961 / 0,962 |
| 0,20 | 0,883 / 0,867 / 0,873 ± 0,013 | 0,949 / 0,952 / 0,950 |
| 0,30 | 0,900 / 0,867 / 0,897 ± 0,007 | 0,940 / 0,949 / 0,940 |
| 0,45 | 0,917 / 0,900 / 0,923 ± 0,008 | 0,931 / 0,934 / 0,933 |
| 0,65 | 0,967 / 0,917 / 0,960 ± 0,015 | 0,910 / **0,931** / 0,909 |
| 0,85 | 0,983 / 0,967 / 0,975 ± 0,011 | 0,857 / **0,886** / 0,858 |

α* do `select_mix_ratio` chọn và recall đêm mưa tại α*:

| Gói | 100 % kho sạch | hard-mining 50 % | random 50 % (10 seed) |
|---|---|---|---|
| my | α* = 0,10 → 0,833 | α* = 0,20 → **0,867** | α* ∈ {0,10; 0,20} → 0,842 ± 0,035 |
| P1 | α* = 0,20 → 0,950 | α* = 0,45 → **0,967** | α* ∈ {0,20; 0,30} → 0,948 ± 0,012 |
| P2 | α* = 0,20 → 0,967 | α* = 0,45 → **0,983** | α* ∈ {0,20; 0,30} → 0,970 ± 0,007 |

**Nhận xét.**

1. **Ở cùng α, hard-mining không tăng recall đêm mưa.** Recall của hard thường bằng hoặc thấp hơn random 1–4 điểm (ví dụ `my` ở α = 0,65: 0,917 so với 0,960). Mẫu "dễ" (det-v1 đã đoán chắc) vẫn mang tín hiệu kênh đêm mưa mạnh và đẩy trọng số kênh mưa lên nhanh hơn.
2. **Lợi ích thật nằm ở phía ban ngày.** Ở α cao, hard-mining giữ F1 ban ngày tốt hơn hẳn: `my` α = 0,65 cho 0,931 so với 0,909; α = 0,85 cho 0,886 so với 0,858; P1 và P2 cho kết quả tương tự (+3 đến +5,5 điểm ở α 0,65 và 0,85). Tôi giải thích như sau, đây là giả thuyết chưa kiểm chứng riêng: mẫu tổng hợp dễ có biên độ lớn ở các kênh mà det-v1 đã tin. Đặt nhiều trọng số lên chúng làm lệch hệ số (bias) và các kênh ban ngày (mẫu tổng hợp đêm mưa có nhiễu ngược dấu ở kênh 0..6). Mẫu gần biên kéo ranh giới ít hơn.
3. **Vì phía ban ngày bị hại ít hơn, rào bảo vệ cho phép α lớn hơn,** và recall đêm mưa tại α* của hard cao hơn: +3,3 điểm so với 100 % ở `my`; +1,7 / +1,6 điểm ở P1 / P2. So với random 50 %: hard cao hơn trung bình +2,5 (my), +1,9 (P1), +1,3 (P2) điểm. Với `my`, mức chênh này nhỏ hơn 1 độ lệch chuẩn của random (0,035), nên chưa phải bằng chứng chắc. Ngoài ra α = 0,20 của hard trên `my` chỉ vượt rào recall ban ngày với biên 0,001 (0,933 so với sàn 0,932), nên kết quả này mong manh.
4. **Ngân sách.** Hard-mining dùng một nửa số mẫu tổng hợp mà vẫn bằng hoặc hơn kho đầy đủ tại α*. Nếu chi phí là gán nhãn hoặc kiểm tay từng mẫu sinh, đây là cách giảm một nửa chi phí mà không mất hiệu năng trên val. Trên P1 và P2, val night_rain đã gần trần (0,95–0,98), nên khó tách được khác biệt.

**Giới hạn.** Mọi số đo đều trên val thật dùng chung với bước chọn α, và val chỉ có 20 cảnh đêm mưa (120 khung), nên mỗi bước recall là 1/60 ≈ 1,7 điểm. Muốn kết luận hard-mining tốt hơn random cần thêm cảnh đêm mưa mới hoặc chấm trên tập test tách riêng (Buổi 13).
