# DS201 - Lab 5: Transformer Encoder cho phân loại và gán nhãn chuỗi

Bài làm nằm trong một notebook: `Lab5_24520253.ipynb` (đã chạy xong, giữ nguyên output). Báo cáo ngắn: `BaoCao_Lab5_24520253.pdf`.

| Bài | Nội dung | Vị trí trong notebook |
|---|---|---|
| 1 | Transformer Encoder 3 lớp, phân loại domain UIT-ViOCD | B.5, mục "Kết quả Phần C" |
| 2 | Transformer Encoder 3 lớp, NER trên PhoNER_COVID19 | B.5, mục "Kết quả Phần C" |
| 3* | Hướng (a): bỏ positional encoding, làm cho cả hai bài | mục "Bài 3*" ở B.6 và cuối notebook |

Phần B có thêm một ô kiểm tra residual của encoder block (TODO 4), vì các ô kiểm tra có sẵn không bắt được lỗi thiếu residual. Cuối notebook có mục "Phân tích thêm" và "Kết luận".

## Dữ liệu

Dữ liệu không đưa lên repo. Notebook tự tải về thư mục `data/` và kiểm tra SHA-256.

- UIT-ViOCD: https://drive.google.com/drive/folders/1Lu9axyLkw7dMx80uLRgvCnZsmNzhJWAa (4,387 train, 548 dev, 549 test). Chỉ dùng `review` và `domain`, không dùng nhãn complaint.
- PhoNER_COVID19, bản syllable: https://github.com/VinAIResearch/PhoNER_COVID19 (5,027 train, 2,000 dev, 3,000 test).

Có 42/549 review test và 37/548 review dev trùng nguyên văn với train (chủ yếu câu ngắn như "sản phẩm tốt"); PhoNER có 9/3000 câu test trùng. Bộ chia giữ nguyên, notebook có thêm điểm test trên phần không trùng.

## Chạy

```bash
pip install torch numpy pandas matplotlib scikit-learn seqeval jupyter
jupyter nbconvert --to notebook --execute Lab5_24520253.ipynb
```

Hoặc mở notebook và chọn Restart Kernel, Run All. Cấu hình ở ô `cfg`: d_model 256, 8 head, d_ff 1024, 3 lớp, post-norm, PE hình sin, dropout 0.1, AdamW lr 3e-4, weight_decay 0.01, batch 32, tối đa 15 epoch, dừng sớm sau 3 epoch F1 dev không tăng, seed 42. Notebook được chạy trên Kaggle (GPU T4), cả notebook khoảng 4 phút. Một số phép tính CUDA không tất định nên chạy lại có thể lệch nhẹ ở chữ số thập phân thứ ba.

## Kết quả

Chọn epoch theo F1 dev, tập test chấm một lần ở cuối cho cả bốn mô hình.

| Mô hình | Độ đo | F1 dev | F1 test | Tham số | Giây/epoch |
|---|---|---|---|---|---|
| Bài 1. Phân loại domain | macro-F1 | 0.8530 (epoch 7) | 0.8736 | 3,076,612 | 3.1 |
| Bài 2. NER | F1 thực thể | 0.6697 (epoch 13) | 0.6521 | 2,985,493 | 3.3 |
| Bài 3*. Phân loại domain, không PE | macro-F1 | 0.8628 (epoch 5) | 0.8768 | 3,076,612 | 3.6 |
| Bài 3*. NER, không PE | F1 thực thể | 0.6798 (epoch 14) | 0.6681 | 2,985,493 | 3.5 |

Bài 1: accuracy test 0.9107. Bài 2: precision 0.6701, recall 0.6349 (seqeval, strict IOB2).

Bỏ PE không làm điểm giảm vì PE chỉ bằng khoảng 4.4% norm của embedding sau khi nhân √d_model. Chi tiết trong notebook và báo cáo.

Các hình và bảng số nằm trong `artifacts/`. Checkpoint `.pt` và `metadata.json` không đưa lên repo.
