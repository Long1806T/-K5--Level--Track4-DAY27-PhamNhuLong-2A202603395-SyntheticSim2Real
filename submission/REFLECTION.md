# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Có dùng một trợ lý AI lập trình.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): hỗ trợ viết các hàm NumPy trong `starter/`, tìm 4 lỗi B1–B4 qua test, và thiết kế/thử công thức `build_v2_recipe`. Tôi đọc lại từng hàm theo docstring và tự chạy test/evaluate để kiểm chứng.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - Toàn bộ `pytest` (25 test) đạt, mọi `run.py check CP1..CP5` đều ĐẠT, `evaluate.py` preview 70/70.
  - Phiên bản đầu của `build_v2_recipe` dùng rào ban ngày rất chặt (chỉ cho F1 ban ngày tụt 1,2 điểm). Trên fixture P2, baseline có F1 ban ngày 0,981 và mọi α > 0 đều tụt hơn 1,2 điểm, nên recipe giữ model chỉ-dữ-liệu-thật và F1 đêm mưa chỉ 0,67 (điểm preview 32 %). Tôi phát hiện bằng cách in bảng quét α × ngưỡng trên P2: α = 0,15 cho F1 đêm mưa 0,96 với F1 ban ngày 0,964, vẫn trong ngưỡng cho phép 2,5 điểm. Tôi đổi sang hàm mục tiêu có phạt và quét α mịn hơn.
  - Preview của `evaluate.py` chấm trên chính val mà recipe dùng để chọn, nên lạc quan. Tôi tự sinh 18 gói khó hơn bằng `data/generate.py` (không sửa file này, chỉ gọi hàm `generate` với tham số khác), mỗi gói chấm trên tập test sinh từ seed khác. Kết quả trung bình ~93 %. Tôi cũng thử biên rào ban ngày 0,010 / 0,014 / 0,018 / 0,022 (trung bình 88 % / 91 % / 93 % / 94 %) và chọn 0,018 vì an toàn hơn khi nhóm ban ngày nhạy, chênh lệch với 0,022 nằm trong mức nhiễu.
