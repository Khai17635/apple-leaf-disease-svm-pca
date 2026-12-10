import pickle
import time
import os
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, confusion_matrix, 
                            classification_report, precision_recall_fscore_support)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class HuanLuyenSVM:
    """
    Quản lý Giai đoạn 4, 5: Huấn luyện SVM, Tinh chỉnh, Đánh giá và Lưu trữ.
    """
    def __init__(self, config):
        self.config = config
        self.model = None
        self.grid_search = None
        self.history = {}

    # ===== GIAI ĐOẠN 4 =====
    def huan_luyen_mo_hinh(self, X_train_pca, y_train):
        """
        Huấn luyện mô hình SVM với Grid Search để tìm siêu tham số tối ưu.
        """
        print("\n" + "=" * 60)
        print("--- GIAI ĐOẠN 4: Huấn luyện Mô hình SVM ---")
        print("=" * 60)
        
        tham_so = self.config['SVM_PARAMS']
        
        print(f"-> Cấu hình Grid Search:")
        print(f"   Cross-validation folds: {self.config.get('GRID_SEARCH_CV', 3)}")
        print(f"   Số CPU cores: {self.config.get('N_JOBS', -1)}")
        print(f"   Không gian tham số:")
        for key, values in tham_so.items():
            print(f"      {key}: {values}")
        
        # Tính tổng số mô hình cần thử
        tong_so_mo_hinh = 1
        for values in tham_so.values():
            tong_so_mo_hinh *= len(values)
        tong_so_mo_hinh *= self.config.get('GRID_SEARCH_CV', 3)
        
        print(f"\n-> Tổng số mô hình cần huấn luyện: {tong_so_mo_hinh}")
        print(f"-> Bắt đầu Grid Search...\n")
        
        # Khởi tạo GridSearchCV
        self.grid_search = GridSearchCV(
            SVC(random_state=self.config['SEED']), 
            tham_so, 
            refit=True, 
            verbose=self.config.get('GRID_SEARCH_VERBOSE', 2),
            cv=self.config.get('GRID_SEARCH_CV', 3),
            n_jobs=self.config.get('N_JOBS', -1),
            scoring='accuracy'
        )
        
        # Huấn luyện
        thoi_gian_bat_dau = time.time()
        self.grid_search.fit(X_train_pca, y_train)
        thoi_gian_ket_thuc = time.time()
        
        thoi_gian_huan_luyen = thoi_gian_ket_thuc - thoi_gian_bat_dau
        
        # Lưu mô hình tốt nhất
        self.model = self.grid_search.best_estimator_
        
        # Lưu lịch sử
        self.history['training_time'] = thoi_gian_huan_luyen
        self.history['best_params'] = self.grid_search.best_params_
        self.history['best_score'] = self.grid_search.best_score_
        
        # Hiển thị kết quả
        print(f"\n{'=' * 60}")
        print(f"   ✓ HOÀN THÀNH HUẤN LUYỆN")
        print(f"{'=' * 60}")
        print(f"-> Thời gian huấn luyện: {thoi_gian_huan_luyen:.2f} giây ({thoi_gian_huan_luyen/60:.2f} phút)")
        print(f"-> Điểm số tốt nhất (CV): {self.grid_search.best_score_:.4f}")
        print(f"-> Siêu tham số TỐI ƯU:")
        for key, value in self.grid_search.best_params_.items():
            print(f"   {key}: {value}")
        
        # Hiển thị top 5 kết quả tốt nhất
        print(f"\n-> Top 5 cấu hình tốt nhất:")
        results = self.grid_search.cv_results_
        indices = np.argsort(results['mean_test_score'])[::-1][:5]
        
        for i, idx in enumerate(indices, 1):
            print(f"   #{i}: Score = {results['mean_test_score'][idx]:.4f} | Params: {results['params'][idx]}")
        
        return self.model

    # ===== GIAI ĐOẠN 5 =====
    def danh_gia_va_luu_tru(self, X_test_pca, y_test, ten_cac_lop, bo_chuan_hoa, mo_hinh_pca):
        """
        Đánh giá mô hình trên tập kiểm tra và lưu trữ các thành phần.
        """
        print("\n" + "=" * 60)
        print("--- GIAI ĐOẠN 5: Đánh giá và Lưu trữ ---")
        print("=" * 60)
        
        if self.model is None:
            raise ValueError("Chưa có mô hình! Vui lòng huấn luyện mô hình trước.")
        
        # === 1. DỰ ĐOÁN ===
        print("-> Đang thực hiện dự đoán trên tập kiểm tra...")
        y_du_doan = self.model.predict(X_test_pca)
        
        # === 2. TÍNH CÁC METRIC ===
        accuracy = accuracy_score(y_test, y_du_doan)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_du_doan, average='weighted'
        )
        
        # Lưu vào history
        self.history['test_accuracy'] = accuracy
        self.history['test_precision'] = precision
        self.history['test_recall'] = recall
        self.history['test_f1'] = f1
        
        # === 3. HIỂN THỊ KẾT QUẢ ===
        print(f"\n{'=' * 60}")
        print(f"   BÁO CÁO HIỆU SUẤT TRÊN TẬP KIỂM TRA")
        print(f"{'=' * 60}")
        print(f"Độ chính xác (Accuracy):  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision (Weighted):     {precision:.4f}")
        print(f"Recall (Weighted):        {recall:.4f}")
        print(f"F1-Score (Weighted):      {f1:.4f}")
        
        print(f"\n--- CHI TIẾT THEO TỪNG LỚP ---")
        print(classification_report(y_test, y_du_doan, target_names=ten_cac_lop, digits=4))
        
        # Ma trận nhầm lẫn
        cm = confusion_matrix(y_test, y_du_doan)
        print(f"--- MA TRẬN NHẦM LẪN ---")
        print(cm)
        
        # Phân tích ma trận nhầm lẫn
        print(f"\n--- PHÂN TÍCH NHẦM LẪN ---")
        for i, ten_lop in enumerate(ten_cac_lop):
            so_dung = cm[i, i]
            tong = cm[i, :].sum()
            ty_le_dung = so_dung / tong if tong > 0 else 0
            print(f"{ten_lop}: {so_dung}/{tong} đúng ({ty_le_dung*100:.1f}%)")
            
            # Tìm lớp bị nhầm lẫn nhiều nhất
            if tong > so_dung:
                nham_lan_nhieu_nhat = np.argmax([cm[i, j] if j != i else 0 for j in range(len(ten_cac_lop))])
                so_nham = cm[i, nham_lan_nhieu_nhat]
                print(f"   → Nhầm lẫn nhiều nhất với '{ten_cac_lop[nham_lan_nhieu_nhat]}': {so_nham} lần")
        
        # === 4. LƯU TRỮ MÔ HÌNH ===
        print(f"\n{'=' * 60}")
        print(f"   LƯU TRỮ MÔ HÌNH VÀ CÁC THÀNH PHẦN")
        print(f"{'=' * 60}")
        
        thu_muc = self.config['MODEL_DIR']
        if not os.path.exists(thu_muc):
            os.makedirs(thu_muc)
            print(f"-> Đã tạo thư mục: {thu_muc}")
        
        # Lưu từng thành phần
        cac_file = {
            'svm_model.pkl': self.model,
            'scaler.pkl': bo_chuan_hoa,
            'pca_model.pkl': mo_hinh_pca,
            'class_names.pkl': ten_cac_lop,
            'training_history.pkl': self.history
        }
        
        for ten_file, doi_tuong in cac_file.items():
            duong_dan = os.path.join(thu_muc, ten_file)
            with open(duong_dan, 'wb') as f:
                pickle.dump(doi_tuong, f)
            print(f"   ✓ Đã lưu: {ten_file}")
        
        # Lưu thêm báo cáo text
        duong_dan_bao_cao = os.path.join(thu_muc, 'bao_cao_danh_gia.txt')
        with open(duong_dan_bao_cao, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("BÁO CÁO ĐÁNH GIÁ MÔ HÌNH PHÂN LOẠI BỆNH LÁ TÁO\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Thời gian huấn luyện: {self.history['training_time']:.2f} giây\n")
            f.write(f"Siêu tham số tối ưu: {self.history['best_params']}\n\n")
            f.write(f"Accuracy:  {accuracy:.4f}\n")
            f.write(f"Precision: {precision:.4f}\n")
            f.write(f"Recall:    {recall:.4f}\n")
            f.write(f"F1-Score:  {f1:.4f}\n\n")
            f.write("Chi tiết theo lớp:\n")
            f.write(classification_report(y_test, y_du_doan, target_names=ten_cac_lop, digits=4))
            f.write("\n\nMa trận nhầm lẫn:\n")
            f.write(str(cm))
        
        print(f"   ✓ Đã lưu: bao_cao_danh_gia.txt")
        
        print(f"\n{'=' * 60}")
        print(f"   🎉 HOÀN TẤT! Tất cả đã được lưu vào '{thu_muc}'")
        print(f"{'=' * 60}\n")
        
        return y_du_doan, cm
    
    def ve_ma_tran_nham_lan(self, cm, ten_cac_lop):
        """Vẽ ma trận nhầm lẫn dưới dạng heatmap."""
        plt.figure(figsize=(10, 8))
        
        # Tính phần trăm cho mỗi ô
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        # Tạo labels cho mỗi ô (số lượng và phần trăm)
        labels = np.array([[f'{count}\n({percent:.1f}%)' 
                          for count, percent in zip(row_count, row_percent)]
                         for row_count, row_percent in zip(cm, cm_percent)])
        
        # Vẽ heatmap
        sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', 
                   xticklabels=ten_cac_lop, yticklabels=ten_cac_lop,
                   cbar_kws={'label': 'Số lượng'})
        
        plt.title('Ma trận Nhầm lẫn (Confusion Matrix)', fontsize=14, fontweight='bold')
        plt.ylabel('Nhãn Thực tế', fontsize=12)
        plt.xlabel('Nhãn Dự đoán', fontsize=12)
        plt.tight_layout()
        
        # Lưu hình
        thu_muc = self.config['MODEL_DIR']
        plt.savefig(os.path.join(thu_muc, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        print(f"   ✓ Đã lưu: confusion_matrix.png")
        
        plt.show()
    
    def tai_mo_hinh(self, thu_muc=None):
        """Tải lại mô hình và các thành phần đã lưu."""
        if thu_muc is None:
            thu_muc = self.config['MODEL_DIR']
        
        print(f"-> Đang tải mô hình từ: {thu_muc}")
        
        try:
            with open(os.path.join(thu_muc, 'svm_model.pkl'), 'rb') as f:
                self.model = pickle.load(f)
            
            with open(os.path.join(thu_muc, 'scaler.pkl'), 'rb') as f:
                scaler = pickle.load(f)
            
            with open(os.path.join(thu_muc, 'pca_model.pkl'), 'rb') as f:
                pca = pickle.load(f)
            
            with open(os.path.join(thu_muc, 'class_names.pkl'), 'rb') as f:
                class_names = pickle.load(f)
            
            try:
                with open(os.path.join(thu_muc, 'training_history.pkl'), 'rb') as f:
                    self.history = pickle.load(f)
            except:
                self.history = {}
            
            print("   ✓ Tải mô hình thành công!")
            return self.model, scaler, pca, class_names
            
        except Exception as e:
            print(f"   ✗ Lỗi khi tải mô hình: {e}")
            return None, None, None, None