import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from skimage.feature import local_binary_pattern
from tqdm import tqdm
import matplotlib.pyplot as plt

class XuLyDuLieu:
    """
    Quản lý Giai đoạn 1, 2, 3: Tải ảnh, Trích xuất Đặc trưng (LBP, HSV), 
    Chuẩn hóa và Giảm chiều (PCA).
    """
    def __init__(self, config):
        self.config = config
        self.TEN_CAC_LOP = []
        self.scaler = None
        self.pca = None

    def _tai_anh_tu_thu_muc(self, thu_muc_goc):
        """
        Tải ảnh từ cấu trúc thư mục dataset.
        Cấu trúc: thu_muc_goc/loai_benh/anh.jpg
        """
        print(f"\n-> Đang tải ảnh từ: {thu_muc_goc}")
        
        if not os.path.exists(thu_muc_goc):
            raise ValueError(f"Không tìm thấy thư mục: {thu_muc_goc}")
        
        danh_sach_anh = []
        danh_sach_nhan = []
        
        # Lấy danh sách các thư mục con (mỗi thư mục = 1 loại bệnh)
        cac_lop = sorted([d for d in os.listdir(thu_muc_goc) 
                         if os.path.isdir(os.path.join(thu_muc_goc, d))])
        
        if len(cac_lop) == 0:
            raise ValueError(f"Không tìm thấy thư mục con (lớp) nào trong {thu_muc_goc}")
        
        self.TEN_CAC_LOP = cac_lop
        print(f"-> Tìm thấy {len(cac_lop)} loại bệnh: {cac_lop}")
        
        # Thống kê số lượng ảnh cho mỗi lớp
        thong_ke = {}
        
        for idx, ten_lop in enumerate(cac_lop):
            duong_dan_lop = os.path.join(thu_muc_goc, ten_lop)
            
            # Lấy tất cả file ảnh (hỗ trợ nhiều định dạng)
            cac_file = [f for f in os.listdir(duong_dan_lop) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.JPG', '.PNG'))]
            
            thong_ke[ten_lop] = len(cac_file)
            print(f"   Lớp '{ten_lop}': {len(cac_file)} ảnh")
            
            # Tải từng ảnh
            for ten_file in cac_file:
                duong_dan_anh = os.path.join(duong_dan_lop, ten_file)
                
                try:
                    # Đọc ảnh
                    anh = cv2.imread(duong_dan_anh)
                    
                    if anh is None:
                        print(f"   [CẢNH BÁO] Không đọc được: {duong_dan_anh}")
                        continue
                    
                    # Chuyển từ BGR sang RGB (OpenCV mặc định là BGR)
                    anh = cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
                    
                    # Resize về kích thước chuẩn
                    anh = cv2.resize(anh, self.config['IMAGE_SIZE'])
                    
                    danh_sach_anh.append(anh)
                    danh_sach_nhan.append(idx)
                    
                except Exception as e:
                    print(f"   [LỖI] Không thể xử lý {duong_dan_anh}: {e}")
                    continue
        
        # Hiển thị thống kê
        print(f"\n--- THỐNG KÊ DỮ LIỆU ---")
        for ten_lop, so_luong in thong_ke.items():
            print(f"   {ten_lop}: {so_luong} ảnh")
        print(f"   TỔNG CỘNG: {len(danh_sach_anh)} ảnh được tải thành công\n")
        
        return np.array(danh_sach_anh), np.array(danh_sach_nhan)

    def _trich_xuat_dac_trung_mot_anh(self, anh):
        """
        Trích xuất Đặc trưng Màu sắc (HSV) và Kết cấu (LBP) từ một ảnh.
        
        Returns:
            np.array: Vector đặc trưng gồm:
                - 6 giá trị màu HSV (mean và std của 3 kênh)
                - 26 giá trị histogram LBP
        """
        dac_trung = []
        
        # === 1. ĐẶC TRƯNG MÀU SẮC (HSV) ===
        # Chuyển đổi từ RGB sang HSV
        hsv = cv2.cvtColor(anh, cv2.COLOR_RGB2HSV)
        
        # Tính mean và std cho từng kênh H, S, V
        for i in range(3): 
            kenh_mau = hsv[:, :, i]
            dac_trung.append(np.mean(kenh_mau))
            dac_trung.append(np.std(kenh_mau))
        
        # === 2. ĐẶC TRƯNG KẾT CẤU (LBP) ===
        # Chuyển sang ảnh xám
        anh_xam = cv2.cvtColor(anh, cv2.COLOR_RGB2GRAY)
        
        # Tính LBP
        lbp = local_binary_pattern(
            anh_xam, 
            P=self.config.get('LBP_POINTS', 24),  # Số điểm lấy mẫu
            R=self.config.get('LBP_RADIUS', 3),   # Bán kính
            method=self.config.get('LBP_METHOD', 'uniform')
        )
        
        # Tính histogram của LBP
        n_bins = self.config.get('LBP_POINTS', 24) + 2
        (hist, _) = np.histogram(
            lbp.ravel(),
            bins=np.arange(0, n_bins + 1),
            range=(0, n_bins)
        )
        
        # Chuẩn hóa histogram
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-7)  # Tránh chia cho 0
        
        dac_trung.extend(hist)
        
        return np.array(dac_trung)

    def _trich_xuat_toan_tap(self, tap_anh, mo_ta=""):
        """
        Áp dụng trích xuất đặc trưng cho toàn bộ tập ảnh.
        """
        print(f"-> Đang trích xuất đặc trưng {mo_ta}...")
        
        danh_sach_dac_trung = []
        for anh in tqdm(tap_anh, desc=f"  Trích xuất {mo_ta}"):
            danh_sach_dac_trung.append(self._trich_xuat_dac_trung_mot_anh(anh))
        
        return np.array(danh_sach_dac_trung)

    # ===== GIAI ĐOẠN 1 & 2 =====
    def tai_va_trich_xuat(self, thu_muc_data=None):
        """
        Tải ảnh, chia tập và trích xuất đặc trưng.
        
        Args:
            thu_muc_data: Đường dẫn đến thư mục chứa dataset.
                         Nếu None, sử dụng DATA_DIR từ config.
        """
        print("=" * 60)
        print("--- GIAI ĐOẠN 1 & 2: Tải và Trích xuất Đặc trưng ---")
        print("=" * 60)
        
        # Xác định thư mục dữ liệu
        if thu_muc_data is None:
            thu_muc_data = self.config.get('DATA_DIR')
        
        if thu_muc_data is None:
            raise ValueError("Chưa chỉ định thư mục dữ liệu! Vui lòng truyền tham số 'thu_muc_data' hoặc cấu hình 'DATA_DIR'")
        
        # Tải ảnh thô và nhãn
        X_tho, y_goc = self._tai_anh_tu_thu_muc(thu_muc_data)
        
        print(f"-> Kích thước dữ liệu thô: {X_tho.shape}")
        print(f"-> Phân bố nhãn: {np.bincount(y_goc)}")
        
        # Chia tập train/test với stratify để giữ tỉ lệ các lớp
        X_train_tho, X_test_tho, y_train, y_test = train_test_split(
            X_tho, y_goc, 
            test_size=self.config['TEST_SIZE'], 
            random_state=self.config['SEED'], 
            stratify=y_goc
        )
        
        print(f"\n-> Phân chia dữ liệu:")
        print(f"   Tập huấn luyện: {len(X_train_tho)} ảnh")
        print(f"   Tập kiểm tra: {len(X_test_tho)} ảnh")
        
        # Trích xuất đặc trưng
        print(f"\n--- TRÍCH XUẤT ĐẶC TRƯNG ---")
        X_train_dac_trung = self._trich_xuat_toan_tap(X_train_tho, "tập huấn luyện")
        X_test_dac_trung = self._trich_xuat_toan_tap(X_test_tho, "tập kiểm tra")
        
        print(f"\n-> Kích thước vector đặc trưng: {X_train_dac_trung.shape[1]} chiều")
        print(f"   (Gồm 6 đặc trưng màu HSV + {X_train_dac_trung.shape[1] - 6} đặc trưng LBP)")
        
        return X_train_dac_trung, X_test_dac_trung, y_train, y_test

    # ===== GIAI ĐOẠN 3 =====
    def ap_dung_pca(self, X_train, X_test):
        """
        Thực hiện Chuẩn hóa và Giảm chiều bằng PCA.
        """
        print("\n" + "=" * 60)
        print("--- GIAI ĐOẠN 3: Chuẩn hóa và Giảm chiều PCA ---")
        print("=" * 60)
        
        # Bước 1: Chuẩn hóa dữ liệu
        print("-> Đang chuẩn hóa dữ liệu (StandardScaler)...")
        self.scaler = StandardScaler()
        X_train_chuan_hoa = self.scaler.fit_transform(X_train)
        X_test_chuan_hoa = self.scaler.transform(X_test)
        print("   ✓ Hoàn tất chuẩn hóa")
        
        # Bước 2: Áp dụng PCA
        print(f"-> Đang áp dụng PCA (giữ lại {self.config['PCA_COMPONENTS']*100:.0f}% phương sai)...")
        self.pca = PCA(
            n_components=self.config['PCA_COMPONENTS'], 
            random_state=self.config['SEED']
        )
        
        X_train_pca = self.pca.fit_transform(X_train_chuan_hoa)
        X_test_pca = self.pca.transform(X_test_chuan_hoa)
        
        # Thông tin về PCA
        so_thanh_phan = self.pca.n_components_
        ty_le_giu_lai = self.pca.explained_variance_ratio_.sum()
        
        print(f"\n-> KẾT QUẢ GIẢM CHIỀU:")
        print(f"   Chiều ban đầu: {X_train.shape[1]}")
        print(f"   Chiều sau PCA: {so_thanh_phan}")
        print(f"   Tỷ lệ giảm: {(1 - so_thanh_phan/X_train.shape[1])*100:.1f}%")
        print(f"   Phương sai giữ lại: {ty_le_giu_lai*100:.2f}%")
        
        # Hiển thị top 5 thành phần chính
        print(f"\n-> Top 5 thành phần chính đóng góp nhiều nhất:")
        for i in range(min(5, len(self.pca.explained_variance_ratio_))):
            print(f"   PC{i+1}: {self.pca.explained_variance_ratio_[i]*100:.2f}%")
        
        return X_train_pca, X_test_pca
    
    def ve_bieu_do_pca(self):
        """Vẽ biểu đồ Explained Variance Ratio của PCA."""
        if self.pca is None:
            print("[CẢNH BÁO] Chưa thực hiện PCA!")
            return
        
        plt.figure(figsize=(12, 5))
        
        # Biểu đồ 1: Variance từng thành phần
        plt.subplot(1, 2, 1)
        plt.bar(range(1, len(self.pca.explained_variance_ratio_) + 1), 
                self.pca.explained_variance_ratio_)
        plt.xlabel('Thành phần chính')
        plt.ylabel('Tỷ lệ phương sai')
        plt.title('Phương sai của từng thành phần PCA')
        plt.grid(True, alpha=0.3)
        
        # Biểu đồ 2: Cumulative variance
        plt.subplot(1, 2, 2)
        cumsum = np.cumsum(self.pca.explained_variance_ratio_)
        plt.plot(range(1, len(cumsum) + 1), cumsum, marker='o')
        plt.axhline(y=0.95, color='r', linestyle='--', label='95% threshold')
        plt.xlabel('Số thành phần chính')
        plt.ylabel('Tỷ lệ phương sai tích lũy')
        plt.title('Phương sai tích lũy của PCA')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()