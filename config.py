"""
File cấu hình tập trung cho hệ thống phân loại bệnh lá táo
"""

CONFIG = {
    # ===== ĐƯỜNG DẪN =====
    'DATA_DIR': 'dataset',     # Thư mục chứa dataset
    'MODEL_DIR': 'mo_hinh_da_huan_luyen',                   # Thư mục lưu mô hình
    
    # ===== TIỀN XỬ LÝ ẢNH =====
    'IMAGE_SIZE': (128, 128),                # Kích thước chuẩn hóa ảnh (width, height)
    
    # ===== PHÂN CHIA DỮ LIỆU =====
    'TEST_SIZE': 0.2,                        # 20% cho tập kiểm tra
    'SEED': 42,                              # Random seed để tái tạo kết quả
    
    # ===== TRÍCH XUẤT ĐẶC TRƯNG =====
    # Tham số cho Local Binary Pattern (LBP)
    'LBP_POINTS': 24,                        # Số điểm lấy mẫu xung quanh mỗi pixel
    'LBP_RADIUS': 3,                         # Bán kính lấy mẫu
    'LBP_METHOD': 'uniform',                 # Phương pháp LBP: 'uniform', 'default', 'ror', 'var'
    
    # ===== PCA (Giảm chiều) =====
    'PCA_COMPONENTS': 0.95,                  # Giữ lại 95% phương sai
                                             # Có thể đặt số nguyên cố định, ví dụ: 20
    
    # ===== THAM SỐ SVM CHO GRID SEARCH =====
    'SVM_PARAMS': {
        'C': [0.1, 1, 10, 100],              # Tham số điều chuẩn (regularization)
                                             # C nhỏ: margin lớn hơn, ít overfitting
                                             # C lớn: margin nhỏ hơn, fit data chặt hơn
        
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],  
                                             # Tham số kernel (ảnh hưởng đến độ cong của decision boundary)
                                             # gamma nhỏ: boundary mượt hơn
                                             # gamma lớn: boundary phức tạp hơn
        
        'kernel': ['rbf', 'poly', 'sigmoid'] # Các loại kernel
                                             # 'rbf': Radial Basis Function (phổ biến nhất)
                                             # 'poly': Polynomial
                                             # 'sigmoid': Sigmoid
                                             # 'linear': Linear (có thể thêm nếu muốn)
    },
    
    # ===== CÀI ĐẶT GRID SEARCH =====
    'GRID_SEARCH_CV': 3,                     # Số fold cho Cross-Validation
    'GRID_SEARCH_VERBOSE': 2,                # Mức độ chi tiết log (0, 1, 2, 3)
    'N_JOBS': -1,                            # Số CPU cores sử dụng (-1 = tất cả)
}

# ===== GHI CHÚ HƯỚNG DẪN SỬ DỤNG =====
"""
HƯỚNG DẪN TINH CHỈNH THAM SỐ:

1. Nếu mô hình OVERFITTING (accuracy train >> accuracy test):
   - Giảm C (ví dụ: thêm 0.01, 0.05)
   - Giảm gamma (ví dụ: 0.0001, 0.0005)
   - Tăng PCA_COMPONENTS (giữ ít thông tin hơn)

2. Nếu mô hình UNDERFITTING (cả train và test accuracy đều thấp):
   - Tăng C (ví dụ: 200, 500, 1000)
   - Tăng gamma
   - Giảm PCA_COMPONENTS (giữ nhiều thông tin hơn)
   - Thử kernel khác

3. Nếu TRAINING QUÁ LÂU:
   - Giảm số lượng giá trị trong SVM_PARAMS
   - Giảm GRID_SEARCH_CV xuống 2
   - Tăng PCA_COMPONENTS để giảm số chiều

4. Để TỐI ƯU HÓA HIỆU SUẤT:
   - Bắt đầu với tham số ít, chạy thử
   - Xem kết quả top 5 cấu hình tốt nhất
   - Thu hẹp phạm vi tìm kiếm quanh giá trị tốt nhất
   - Chạy lại Grid Search với phạm vi hẹp hơn

VÍ DỤ CẤU TRÚC THƯ MỤC DATASET:
dataset/apple_leaves/
    ├── Black_rot/
    │   ├── image001.jpg
    │   ├── image002.jpg
    │   └── ...
    ├── Cedar_rust/
    │   ├── image001.jpg
    │   └── ...
    ├── Scab/
    │   └── ...
    └── Healthy/  (nếu có)
        └── ...
"""
