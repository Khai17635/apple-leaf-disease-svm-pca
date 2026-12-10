# Phân Loại Bệnh Lá Táo (Apple Leaf Disease Classification)

Hệ thống nhận diện và phân loại bệnh trên lá táo dựa trên xử lý ảnh số và học máy cổ điển, kết hợp trích xuất đặc trưng màu sắc **HSV**, kết cấu bề mặt **Local Binary Pattern (LBP)**, giảm chiều dữ liệu **PCA** và bộ phân loại **Support Vector Machine (SVM)** tối ưu bằng **GridSearchCV**. Dự án đi kèm ứng dụng web tương tác xây dựng bằng **Streamlit**.

---

## 📋 Tổng Quan & Kết Quả Thực Nghiệm

* **Bộ dữ liệu:** [Apple Leaf Diseases Dataset (Kaggle)](https://www.kaggle.com/datasets/mhantor/apple-leaf-diseases)
* **Kích thước ảnh chuẩn hóa:** `128 × 128` pixels
* **Vector đặc trưng trích xuất (32 chiều):**
  * **Màu sắc (HSV):** 6 đặc trưng (`mean` và `std` trên 3 kênh H, S, V)
  * **Kết cấu (LBP):** 26 đặc trưng (Histogram chuẩn hóa với `P = 24`, `R = 3`, `method = 'uniform'`)
* **Giảm chiều dữ liệu:** `StandardScaler` + `PCA` (giữ lại **95%** phương sai)
* **Mô hình tối ưu:** `SVC(C=10, gamma=0.01, kernel='rbf')`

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
├── mo_hinh_da_huan_luyen/
│   ├── svm_model.pkl             # Mô hình SVM đã huấn luyện
│   ├── scaler.pkl                # Bộ chuẩn hóa StandardScaler
│   ├── pca_model.pkl             # Mô hình giảm chiều PCA
│   ├── class_names.pkl           # Danh sách nhãn lớp bệnh
│   ├── training_history.pkl      # Lịch sử huấn luyện & siêu tham số tối ưu
│   └── bao_cao_danh_gia.txt      # Báo cáo chi tiết các chỉ số đánh giá
