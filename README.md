# Phân Loại Bệnh Lá Táo (Apple Leaf Disease Classification)

Hệ thống nhận diện và phân loại bệnh trên lá táo dựa trên xử lý ảnh số và học máy cổ điển, kết hợp trích xuất đặc trưng màu sắc **HSV**, kết cấu bề mặt **Local Binary Pattern (LBP)**, giảm chiều dữ liệu **PCA** và bộ phân loại **Support Vector Machine (SVM)** tối ưu bằng **GridSearchCV**. Dự án đi kèm ứng dụng web tương tác xây dựng bằng **Streamlit**.

---

## 📋 Tổng Quan Dự Án

* **Bộ dữ liệu:** [Apple Leaf Diseases Dataset (Kaggle)](https://www.kaggle.com/datasets/mhantor/apple-leaf-diseases)
* **Các lớp phân loại:** `Black Rot`, `Cedar Apple Rust`, `Apple Scab`
* **Kích thước ảnh chuẩn hóa:** `128 × 128` pixels
* **Vector đặc trưng trích xuất (32 chiều):**
  * **Màu sắc (HSV):** 6 đặc trưng (`mean` và `std` trên 3 kênh H, S, V)
  * **Kết cấu (LBP):** 26 đặc trưng (Histogram chuẩn hóa với `P = 24`, `R = 3`, `method = 'uniform'`)
* **Giảm chiều dữ liệu:** `StandardScaler` + `PCA` (giữ lại **95%** phương sai)
* **Mô hình phân loại:** `SVC` với nhân `RBF`, tối ưu siêu tham số qua `GridSearchCV`

---

## Cấu Trúc Thư Mục

```text
apple-leaf-disease-svm-pca/
├── app.py                        # Ứng dụng web Streamlit chẩn đoán trực quan
├── main.py                       # Pipeline chạy toàn bộ quá trình huấn luyện & đánh giá
├── config.py                     # Cấu hình đường dẫn, tham số trích xuất đặc trưng & GridSearch
├── requirements.txt              # Danh sách thư viện cần thiết
├── .gitignore                    # Loại trừ file tạm, môi trường ảo và dữ liệu nặng
├── modules/
│   ├── __init__.py
│   ├── xu_ly_du_lieu.py          # Tải ảnh, trích xuất đặc trưng HSV + LBP, chuẩn hóa & PCA
│   └── huan_luyen_svm.py         # Huấn luyện GridSearchCV, đánh giá & lưu trữ mô hình
└── mo_hinh_da_huan_luyen/
    ├── svm_model.pkl             # Mô hình SVM đã huấn luyện
    ├── scaler.pkl                # Bộ chuẩn hóa StandardScaler
    ├── pca_model.pkl             # Mô hình giảm chiều PCA
    ├── class_names.pkl           # Danh sách nhãn lớp bệnh
    ├── training_history.pkl      # Lịch sử huấn luyện & siêu tham số tối ưu
    └── bao_cao_danh_gia.txt      # Báo cáo các chỉ số đánh giá mô hình
```

---

## ⚙️ Cài Đặt Môi Trường

1. **Clone repository:**
   ```bash
   git clone https://github.com/Khai17635/apple-leaf-disease-svm-pca.git
   cd apple-leaf-disease-svm-pca
   ```

2. **Tạo môi trường ảo và cài đặt thư viện:**
   ```bash
   python -m venv .venv

   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

---

## 🚀 Hướng Dẫn Sử Dụng

### 1. Chạy ứng dụng Web Demo (Streamlit)
Repository đã kèm sẵn các file mô hình đã huấn luyện trong thư mục `mo_hinh_da_huan_luyen/`, bạn có thể khởi chạy ứng dụng web ngay lập tức:
```bash
streamlit run app.py
```
Ứng dụng cho phép tải lên ảnh lá táo (`.jpg`, `.jpeg`, `.png`), xem kết quả chẩn đoán, biểu đồ phân bố điểm dự đoán theo từng loại bệnh, thông tin triệu chứng, biện pháp xử lý và lưu lịch sử kiểm tra trong phiên làm việc.

### 2. Huấn luyện lại mô hình từ đầu
1. Tải bộ dữ liệu từ Kaggle và giải nén vào thư mục `dataset/` ở thư mục gốc của dự án theo cấu trúc:
   ```text
   dataset/
   ├── black_rot/
   ├── cedar_rust/
   └── scab/
   ```
2. Kiểm tra đường dẫn `DATA_DIR` và các tham số trong `config.py`.
3. Chạy pipeline huấn luyện:
   ```bash
   python main.py
   ```
   Sau khi chạy xong, toàn bộ mô hình mới (`.pkl`) và file báo cáo đánh giá sẽ tự động được cập nhật vào thư mục `mo_hinh_da_huan_luyen/`.
