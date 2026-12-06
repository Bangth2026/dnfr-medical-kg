# Hướng dẫn chạy BioPathNet và TxGNN trên Google Colab

1. Mở https://colab.research.google.com, chọn `File > Upload notebook` và tải lên tệp
   `DNFR_external_baselines_colab.ipynb` (hoặc mở thẳng từ GitHub: nhánh `tfs`, thư mục `external/`).
2. Chọn `Runtime > Change runtime type > GPU`. Nên dùng A100 hoặc L4 (Colab Pro). Với T4, đặt `BATCH = 2` ở ô 3.
3. Chạy lần lượt các ô 1 đến 8 (phần A, BioPathNet):
   - Ô 2 xin quyền Google Drive; kết quả lưu ở `MyDrive/dnfr_external_results`, nên nếu Colab ngắt giữa chừng thì chạy
     lại từ đầu, các split đã xong sẽ được bỏ qua.
   - Ô 4 tải Hetionet và PrimeKG (vài phút) và dựng đồ thị.
   - Ô 5 cài thư viện; lần đầu có thể mất 20–40 phút nếu phải biên dịch torch_scatter.
   - Ô 6 chạy thử 1 epoch trên một split nhỏ. Nếu ô này lỗi, dừng lại và gửi em ảnh chụp lỗi.
   - Ô 7 chạy toàn bộ 32 split (10 + 10 + 10 + 2). Ước tính vài giờ trên A100; Hetionet tốn thời gian nhất.
   - Ô 8 in MRR trung bình theo tác vụ.
4. Phần B (TxGNN, chỉ PrimeKG, 2 split) là tùy chọn, chạy sau phần A: ô B1, rồi `Runtime > Restart session`, rồi ô B2.
   Phần này em chưa chạy thử được, nên nếu lỗi thầy gửi em tệp `ERROR_txgnn_*.txt`.
5. Chạy ô 11 để tải về `dnfr_external_results.zip`, rồi gửi tệp này cho em. Em sẽ đưa số liệu vào Table III và
   Limitations của bài, cùng kiểm định theo đúng quy tắc quyết định của bài.

Ghi chú: mọi script chấm điểm dùng đúng split và đúng cách xếp hạng của bài, nên số liệu so sánh trực tiếp được với DNFR
và các baseline khác. Nếu một split báo lỗi hết bộ nhớ GPU, giảm `BATCH` ở ô 3 rồi chạy lại ô 7.
