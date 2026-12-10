
import sys
import warnings
warnings.filterwarnings('ignore')

from config import CONFIG
from modules.xu_ly_du_lieu import XuLyDuLieu
from modules.huan_luyen_svm import HuanLuyenSVM

def main():
    """Hàm chính chạy toàn bộ pipeline."""
    
    print("=" * 70)
    print(" " * 15 + "HỆ THỐNG PHÂN LOẠI BỆNH LÁ TÁO")
    print(" " * 10 + "Sử dụng SVM với đặc trưng HSV + LBP + PCA")
    print("=" * 70)
    
    try:
        # ===== BƯỚC 1: KHỞI TẠO CÁC MODULE =====
        print("\n[Bước 1/5] Khởi tạo hệ thống...")
        xu_ly = XuLyDuLieu(CONFIG)
        huan_luyen = HuanLuyenSVM(CONFIG)
        print("   ✓ Đã khởi tạo các module")
        
        # ===== BƯỚC 2: TẢI VÀ TRÍCH XUẤT ĐẶC TRƯNG =====
        print("\n[Bước 2/5] Tải và trích xuất đặc trưng...")
        X_train_features, X_test_features, y_train, y_test = xu_ly.tai_va_trich_xuat()
        print(f"   ✓ Hoàn thành trích xuất đặc trưng")
        
        # ===== BƯỚC 3: CHUẨN HÓA VÀ GIẢM CHIỀU PCA =====
        print("\n[Bước 3/5] Áp dụng PCA...")
        X_train_pca, X_test_pca = xu_ly.ap_dung_pca(X_train_features, X_test_features)
        print(f"   ✓ Hoàn thành PCA")
        
        # Có thể vẽ biểu đồ PCA (tuỳ chọn)
        # xu_ly.ve_bieu_do_pca()
        
        # ===== BƯỚC 4: HUẤN LUYỆN MÔ HÌNH SVM =====
        print("\n[Bước 4/5] Huấn luyện mô hình SVM...")
        model = huan_luyen.huan_luyen_mo_hinh(X_train_pca, y_train)
        print(f"   ✓ Hoàn thành huấn luyện")
        
        # ===== BƯỚC 5: ĐÁNH GIÁ VÀ LƯU TRỮ =====
        print("\n[Bước 5/5] Đánh giá và lưu trữ...")
        y_pred, cm = huan_luyen.danh_gia_va_luu_tru(
            X_test_pca, 
            y_test, 
            xu_ly.TEN_CAC_LOP, 
            xu_ly.scaler, 
            xu_ly.pca
        )
        
        # Vẽ ma trận nhầm lẫn (tuỳ chọn)
        # huan_luyen.ve_ma_tran_nham_lan(cm, xu_ly.TEN_CAC_LOP)
        
        # ===== HOÀN THÀNH =====
        print("\n" + "=" * 70)
        print(" " * 20 + "🎉 HOÀN TẤT PIPELINE! 🎉")
        print("=" * 70)
        print("\nBạn có thể:")
        print("1. Kiểm tra thư mục 'models/' để xem các file đã lưu")
        print("2. Đọc file 'bao_cao_danh_gia.txt' để xem báo cáo chi tiết")
        print("3. Sử dụng mô hình đã lưu để dự đoán ảnh mới")
        print("=" * 70 + "\n")
        
        return model, xu_ly, huan_luyen
        
    except FileNotFoundError as e:
        print(f"\n❌ LỖI: Không tìm thấy file hoặc thư mục!")
        print(f"Chi tiết: {e}")
        print(f"\nVui lòng kiểm tra:")
        print(f"1. Đường dẫn dataset trong config.py: '{CONFIG['DATA_DIR']}'")
        print(f"2. Cấu trúc thư mục phải có dạng:")
        print(f"   {CONFIG['DATA_DIR']}/")
        print(f"      ├── loai_benh_1/")
        print(f"      ├── loai_benh_2/")
        print(f"      └── ...")
        return None, None, None
        
    except ValueError as e:
        print(f"\n❌ LỖI GIÁ TRỊ: {e}")
        print("\nVui lòng kiểm tra lại cấu hình trong config.py")
        return None, None, None
        
    except Exception as e:
        print(f"\n❌ LỖI KHÔNG MONG ĐỢI: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


def du_doan_anh_moi(duong_dan_anh, thu_muc_model='models'):
    """
    Hàm tiện ích để dự đoán một ảnh mới.
    
    Args:
        duong_dan_anh: Đường dẫn đến ảnh cần dự đoán
        thu_muc_model: Thư mục chứa mô hình đã lưu
    """
    import cv2
    import numpy as np
    from skimage.feature import local_binary_pattern
    
    print(f"\n--- DỰ ĐOÁN ẢNH MỚI ---")
    print(f"Ảnh: {duong_dan_anh}")
    
    # Tải mô hình
    huan_luyen = HuanLuyenSVM(CONFIG)
    model, scaler, pca, class_names = huan_luyen.tai_mo_hinh(thu_muc_model)
    
    if model is None:
        print("Không thể tải mô hình!")
        return None
    
    # Đọc và tiền xử lý ảnh
    anh = cv2.imread(duong_dan_anh)
    if anh is None:
        print(f"Không thể đọc ảnh: {duong_dan_anh}")
        return None
    
    anh = cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
    anh = cv2.resize(anh, CONFIG['IMAGE_SIZE'])
    
    # Trích xuất đặc trưng (giống hàm trong XuLyDuLieu)
    dac_trung = []
    
    # Màu HSV
    hsv = cv2.cvtColor(anh, cv2.COLOR_RGB2HSV)
    for i in range(3):
        kenh_mau = hsv[:, :, i]
        dac_trung.append(np.mean(kenh_mau))
        dac_trung.append(np.std(kenh_mau))
    
    # Kết cấu LBP
    anh_xam = cv2.cvtColor(anh, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(anh_xam, CONFIG['LBP_POINTS'], CONFIG['LBP_RADIUS'], 
                               method=CONFIG['LBP_METHOD'])
    n_bins = CONFIG['LBP_POINTS'] + 2
    (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    dac_trung.extend(hist)
    
    # Chuyển thành array và reshape
    X = np.array(dac_trung).reshape(1, -1)
    
    # Chuẩn hóa và PCA
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)
    
    # Dự đoán
    y_pred = model.predict(X_pca)
    y_proba = model.decision_function(X_pca)
    
    # Hiển thị kết quả
    print(f"\n→ KẾT QUẢ DỰ ĐOÁN:")
    print(f"   Loại bệnh: {class_names[y_pred[0]]}")
    print(f"\n→ ĐIỂM SỐ QUYẾT ĐỊNH (Decision Scores):")
    for i, (ten_lop, diem) in enumerate(zip(class_names, y_proba[0])):
        print(f"   {ten_lop}: {diem:.4f}")
    
    return class_names[y_pred[0]]


if __name__ == "__main__":
    # Chạy toàn bộ pipeline
    model, xu_ly, huan_luyen = main()
    
    # Ví dụ: Dự đoán một ảnh mới (uncomment để sử dụng)
    # if model is not None:
    #     ket_qua = du_doan_anh_moi('duong_dan/den/anh_moi.jpg')