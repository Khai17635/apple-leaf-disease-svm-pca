import streamlit as st
import cv2
import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern
import pickle
import os
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px

# ===== CẤU HÌNH TRANG =====
st.set_page_config(
    page_title="Phân Loại Bệnh Lá Táo",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== CSS TÙY CHỈNH =====
st.markdown("""
<style>
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .main-title {
        color: white;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .subtitle {
        color: #e0e7ff;
        text-align: center;
        font-size: 1.2rem;
        margin-top: 0.5rem;
    }
    
    /* Card styling */
    .info-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .disease-card {
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
        border-left: 5px solid;
        transition: transform 0.3s ease;
    }
    
    .disease-card:hover {
        transform: translateY(-5px);
    }
    
    /* Result styling */
    .result-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .confidence-badge {
        background: rgba(255,255,255,0.2);
        padding: 0.5rem 1rem;
        border-radius: 20px;
        display: inline-block;
        margin: 0.5rem;
        font-weight: bold;
    }
    
    /* Stats card */
    .stat-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        text-align: center;
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: bold;
        color: #667eea;
    }
    
    .stat-label {
        color: #6b7280;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }
    
    /* Button styling */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: bold;
        border-radius: 10px;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# ===== THÔNG TIN BỆNH =====
_DISEASE_DATA = {
    'black_rot': {
        'name': 'Thối đen (Black Rot)',
        'name_en': 'Black Rot',
        'description': 'Bệnh gây ra bởi nấm Botryosphaeria obtusa, tạo vết thối màu nâu đen trên lá và quả táo.',
        'symptoms': [
            'Đốm tròn màu nâu đen trên lá',
            'Quả bị thối từ trong ra ngoài',
            'Lá héo và rụng sớm'
        ],
        'treatment': 'Cắt tỉa cành bệnh, phun thuốc diệt nấm đồng, luân canh cây trồng',
        'color': '#ef4444',
        'icon': '🔴'
    },
    'cedar_rust': {
        'name': 'Gỉ sắt (Cedar Rust)',
        'name_en': 'Cedar Apple Rust',
        'description': 'Do nấm Gymnosporangium juniperi-virginianae, tạo đốm vàng cam đặc trưng trên lá.',
        'symptoms': [
            'Đốm vàng cam trên mặt lá',
            'Mặt dưới lá có cấu trúc sừng',
            'Lá biến dạng và rụng'
        ],
        'treatment': 'Phun thuốc diệt nấm phòng ngừa',
        'color': '#f97316',
        'icon': '🟠'
    },
    'scab': {
        'name': 'Ghẻ táo (Apple Scab)',
        'name_en': 'Apple Scab',
        'description': 'Gây ra bởi nấm Venturia inaequalis, bệnh phổ biến nhất trên cây táo.',
        'symptoms': [
            'Đốm nhung màu xanh đen trên lá',
            'Vết sần sùi trên quả',
            'Lá cong và biến dạng'
        ],
        'treatment': 'Phun thuốc diệt nấm định kỳ, dọn sạch lá rụng, chọn giống kháng bệnh',
        'color': '#6b7280',
        'icon': '⚫'
    },
    'healthy': {
        'name': 'Lá khỏe mạnh (Healthy)',
        'name_en': 'Healthy',
        'description': 'Lá táo không có dấu hiệu bệnh tật, phát triển bình thường và khỏe mạnh.',
        'symptoms': [
            'Màu xanh tươi đều',
            'Không có đốm bệnh',
            'Bề mặt lá nhẵn mịn'
        ],
        'treatment': 'Duy trì chế độ chăm sóc hiện tại, phòng ngừa bệnh định kỳ',
        'color': '#10b981',
        'icon': '🟢'
    }
}

# Tạo dictionary với tất cả các variant của key
DISEASE_INFO = {}
for key, value in _DISEASE_DATA.items():
    # Thêm tất cả các variant: lowercase, uppercase, title case
    DISEASE_INFO[key] = value
    DISEASE_INFO[key.upper()] = value
    DISEASE_INFO[key.lower()] = value
    DISEASE_INFO[key.title()] = value
    DISEASE_INFO[key.replace('_', '')] = value
    DISEASE_INFO[key.replace('_', '').title()] = value
    DISEASE_INFO[key.replace('_', '').upper()] = value
    DISEASE_INFO[key.replace('_', '').lower()] = value

# ===== KHỞI TẠO SESSION STATE =====
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'history' not in st.session_state:
    st.session_state.history = []
if 'total_predictions' not in st.session_state:
    st.session_state.total_predictions = 0

# ===== HÀM TẢI MÔ HÌNH =====
@st.cache_resource
def load_model():
    """Tải mô hình đã huấn luyện"""
    model_dir = 'mo_hinh_da_huan_luyen'
    
    try:
        with open(os.path.join(model_dir, 'svm_model.pkl'), 'rb') as f:
            model = pickle.load(f)
        
        with open(os.path.join(model_dir, 'scaler.pkl'), 'rb') as f:
            scaler = pickle.load(f)
        
        with open(os.path.join(model_dir, 'pca_model.pkl'), 'rb') as f:
            pca = pickle.load(f)
        
        with open(os.path.join(model_dir, 'class_names.pkl'), 'rb') as f:
            class_names = pickle.load(f)
        
        return model, scaler, pca, class_names, True
    
    except FileNotFoundError:
        st.error(f"❌ Không tìm thấy mô hình trong thư mục '{model_dir}'!")
        st.info("💡 Vui lòng huấn luyện mô hình bằng cách chạy `python main.py`")
        return None, None, None, None, False
    
    except Exception as e:
        st.error(f"❌ Lỗi khi tải mô hình: {str(e)}")
        return None, None, None, None, False

# ===== HÀM TRÍCH XUẤT ĐẶC TRƯNG =====
def extract_features(image):
    """Trích xuất đặc trưng từ ảnh (HSV + LBP)"""
    # Resize về kích thước chuẩn
    image_resized = cv2.resize(image, (128, 128))
    
    features = []
    
    # 1. Đặc trưng màu sắc (HSV)
    hsv = cv2.cvtColor(image_resized, cv2.COLOR_RGB2HSV)
    for i in range(3):
        channel = hsv[:, :, i]
        features.append(np.mean(channel))
        features.append(np.std(channel))
    
    # 2. Đặc trưng kết cấu (LBP)
    gray = cv2.cvtColor(image_resized, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, P=24, R=3, method='uniform')
    n_bins = 26
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    features.extend(hist)
    
    return np.array(features).reshape(1, -1)

# ===== HÀM PHÂN LOẠI ẢNH =====
def classify_image(image, model, scaler, pca, class_names):
    """Phân loại ảnh và trả về kết quả"""
    # Trích xuất đặc trưng
    features = extract_features(image)
    
    # Chuẩn hóa
    features_scaled = scaler.transform(features)
    
    # PCA
    features_pca = pca.transform(features_scaled)
    
    # Dự đoán
    prediction = model.predict(features_pca)[0]
    decision_scores = model.decision_function(features_pca)[0]
    
    # Tạo dictionary kết quả
    results = {}
    for i, class_name in enumerate(class_names):
        results[class_name] = decision_scores[i]
    
    # Normalize scores to percentage
    scores_array = np.array(list(results.values()))
    scores_normalized = (scores_array - scores_array.min()) / (scores_array.max() - scores_array.min() + 1e-7) * 100
    
    results_normalized = {class_name: score for class_name, score in zip(results.keys(), scores_normalized)}
    
    predicted_disease = class_names[prediction]
    confidence = results_normalized[predicted_disease]
    
    return predicted_disease, confidence, results_normalized

# ===== HÀM VẼ BIỂU ĐỒ =====
def create_confidence_chart(results):
    """Tạo biểu đồ cột ngang cho kết quả"""
    diseases = list(results.keys())
    scores = list(results.values())
    colors = [DISEASE_INFO.get(d, DISEASE_INFO.get(d.lower(), {'color': '#6b7280'}))['color'] for d in diseases]
    
    fig = go.Figure(data=[
        go.Bar(
            y=[DISEASE_INFO.get(d, DISEASE_INFO.get(d.lower(), {'name': d}))['name'] for d in diseases],
            x=scores,
            orientation='h',
            marker=dict(
                color=colors,
                line=dict(color='rgba(255,255,255,0.5)', width=2)
            ),
            text=[f'{score:.1f}%' for score in scores],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Phân Tích Chi Tiết Các Loại Bệnh",
        xaxis_title="Điểm Số (%)",
        yaxis_title="Loại Bệnh",
        height=400,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12),
        xaxis=dict(gridcolor='rgba(200,200,200,0.3)'),
        yaxis=dict(gridcolor='rgba(200,200,200,0.3)')
    )
    
    return fig

def create_history_chart(history):
    """Tạo biểu đồ lịch sử phân loại"""
    if not history:
        return None
    
    diseases = [h['disease'] for h in history]
    times = [h['time'] for h in history]
    
    disease_counts = {}
    for disease in diseases:
        disease_counts[disease] = disease_counts.get(disease, 0) + 1
    
    fig = go.Figure(data=[
        go.Pie(
            labels=[DISEASE_INFO.get(d, DISEASE_INFO.get(d.lower(), {'name': d}))['name'] for d in disease_counts.keys()],
            values=list(disease_counts.values()),
            marker=dict(colors=[DISEASE_INFO.get(d, DISEASE_INFO.get(d.lower(), {'color': '#6b7280'}))['color'] for d in disease_counts.keys()]),
            hole=0.4,
            textinfo='label+percent',
            textposition='auto'
        )
    ])
    
    fig.update_layout(
        title="Phân Bố Các Loại Bệnh Đã Phân Loại",
        height=350,
        showlegend=True,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

# ===== GIAO DIỆN CHÍNH =====
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1 class="main-title">🍎 PHÂN LOẠI BỆNH LÁ TÁO</h1>
        <p class="subtitle">SVM với Đặc Trưng HSV + LBP + PCA</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Tải mô hình
    model, scaler, pca, class_names, success = load_model()
    
    if success:
        st.session_state.model_loaded = True
        
        # Sidebar
        with st.sidebar:
            st.image("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/fruits.jpg", use_container_width=True)
            
            st.markdown("### 📊 Thống Kê Hệ Thống")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-number">{st.session_state.total_predictions}</div>
                    <div class="stat-label">Lượt phân loại</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-number">{len(class_names)}</div>
                    <div class="stat-label">Loại bệnh</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("### ℹ️ Hướng Dẫn Sử Dụng")
            st.info("""
            1️⃣ Tải ảnh lá táo lên hệ thống
            
            2️⃣ Nhấn nút "Phân Loại Bệnh"
            
            3️⃣ Xem kết quả chi tiết
            
            4️⃣ Tham khảo biện pháp xử lý
            """)
            
            st.markdown("---")
            st.markdown("### 🎯 Độ Chính Xác")
            st.success("✅ Mô hình đã được huấn luyện với độ chính xác cao")
            
            if st.session_state.history:
                st.markdown("---")
                st.markdown("### 📈 Biểu Đồ Lịch Sử")
                history_chart = create_history_chart(st.session_state.history[-10:])
                if history_chart:
                    st.plotly_chart(history_chart, use_container_width=True)
        
        # Main content
        tab1, tab2, tab3 = st.tabs(["🔍 Phân Loại", "📚 Thông Tin Bệnh", "📊 Lịch Sử"])
        
        with tab1:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("### 📤 Tải Ảnh Lên")
                uploaded_file = st.file_uploader(
                    "Chọn ảnh lá táo (JPG, PNG)",
                    type=['jpg', 'jpeg', 'png'],
                    help="Tải lên ảnh lá táo cần phân loại bệnh"
                )
                
                if uploaded_file is not None:
                    # Đọc và hiển thị ảnh
                    image = Image.open(uploaded_file)
                    image_array = np.array(image)
                    
                    # Convert to RGB if needed
                    if len(image_array.shape) == 2:
                        image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
                    elif image_array.shape[2] == 4:
                        image_array = cv2.cvtColor(image_array, cv2.COLOR_RGBA2RGB)
                    
                    st.image(image, caption="Ảnh đã tải lên", use_container_width=True)
                    
                    # Nút phân loại
                    if st.button("🔬 PHÂN LOẠI BỆNH", type="primary", use_container_width=True):
                        with st.spinner("🔄 Đang phân tích ảnh..."):
                            # Phân loại
                            predicted_disease, confidence, results = classify_image(
                                image_array, model, scaler, pca, class_names
                            )
                            
                            # Lưu vào lịch sử
                            st.session_state.history.append({
                                'disease': predicted_disease,
                                'confidence': confidence,
                                'time': datetime.now().strftime('%H:%M:%S - %d/%m/%Y'),
                                'image': uploaded_file.name
                            })
                            st.session_state.total_predictions += 1
                            
                            # Hiển thị kết quả trong col2
                            with col2:
                                st.markdown("### 🎯 Kết Quả Phân Loại")
                                
                                # Lấy thông tin bệnh với fallback
                                disease_info = DISEASE_INFO.get(
                                    predicted_disease, 
                                    DISEASE_INFO.get(predicted_disease.lower(), {
                                        'name': predicted_disease,
                                        'icon': '🔵',
                                        'description': 'Thông tin chi tiết đang cập nhật',
                                        'color': '#6b7280',
                                        'symptoms': [],
                                        'treatment': 'Đang cập nhật'
                                    })
                                )
                                
                                # Result box
                                st.markdown(f"""
                                <div class="result-box">
                                    <h2>{disease_info['icon']} {disease_info['name']}</h2>
                                    <div class="confidence-badge">
                                        Độ tin cậy: {confidence:.1f}%
                                    </div>
                                    <p style="margin-top: 1rem;">{disease_info['description']}</p>
                                </div>
                                """, unsafe_allow_html=True)
                                
                                # Biểu đồ
                                st.plotly_chart(create_confidence_chart(results), use_container_width=True)
                                
                                # Chi tiết bệnh
                                with st.expander("📋 Triệu Chứng Chi Tiết", expanded=True):
                                    for symptom in disease_info['symptoms']:
                                        st.markdown(f"• {symptom}")
                                
                                with st.expander("💊 Biện Pháp Xử Lý", expanded=True):
                                    st.info(disease_info['treatment'])
                                
                                # Thời gian
                                st.caption(f"⏰ Thời gian: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")
                else:
                    with col2:
                        st.info("👈 Vui lòng tải ảnh lên để bắt đầu phân loại")
        
        with tab2:
            st.markdown("### 📚 Thông Tin Chi Tiết Các Loại Bệnh")
            
            cols = st.columns(2)
            for idx, (key, info) in enumerate(DISEASE_INFO.items()):
                with cols[idx % 2]:
                    st.markdown(f"""
                    <div class="disease-card" style="border-left-color: {info['color']}; background-color: {info['color']}15;">
                        <h3>{info['icon']} {info['name']}</h3>
                        <p><strong>Tên tiếng Anh:</strong> {info['name_en']}</p>
                        <p>{info['description']}</p>
                        
                        <p><strong>Triệu chứng:</strong></p>
                        <ul>
                            {''.join([f'<li>{s}</li>' for s in info['symptoms']])}
                        </ul>
                        
                        <p><strong>Biện pháp xử lý:</strong></p>
                        <p style="background: white; padding: 1rem; border-radius: 8px; border-left: 3px solid {info['color']};">
                            {info['treatment']}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
        
        with tab3:
            st.markdown("### 📊 Lịch Sử Phân Loại")
            
            if st.session_state.history:
                # Hiển thị bảng lịch sử
                for i, record in enumerate(reversed(st.session_state.history[-20:]), 1):
                    # Lấy thông tin bệnh với fallback
                    disease_info = DISEASE_INFO.get(
                        record['disease'],
                        DISEASE_INFO.get(record['disease'].lower(), {
                            'name': record['disease'],
                            'icon': '🔵',
                            'color': '#6b7280'
                        })
                    )
                    
                    col1, col2, col3, col4 = st.columns([1, 3, 2, 2])
                    
                    with col1:
                        st.markdown(f"### {disease_info['icon']}")
                    
                    with col2:
                        st.markdown(f"**{disease_info['name']}**")
                        st.caption(f"Ảnh: {record['image']}")
                    
                    with col3:
                        st.metric("Độ tin cậy", f"{record['confidence']:.1f}%")
                    
                    with col4:
                        st.caption(record['time'])
                    
                    st.markdown("---")
                
                # Nút xóa lịch sử
                if st.button("🗑️ Xóa Lịch Sử", type="secondary"):
                    st.session_state.history = []
                    st.session_state.total_predictions = 0
                    st.rerun()
            else:
                st.info("📭 Chưa có lịch sử phân loại nào")
    
    else:
        st.warning("⚠️ Hệ thống chưa sẵn sàng. Vui lòng kiểm tra lại mô hình!")

if __name__ == "__main__":
    main()