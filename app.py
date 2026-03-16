import streamlit as st
from PIL import Image
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg
from streamlit_drawable_canvas import st_canvas
import numpy as np

# Cấu hình toàn trang
st.set_page_config(page_title="Nhận Dạng Chữ Viết Tay", page_icon="📝", layout="centered")

# CSS tùy chỉnh để làm đẹp các nút bấm và màu sắc
st.markdown("""
    <style>
    .stButton>button {width: 100%; border-radius: 8px; background-color: #007bff; color: white; font-weight: bold;}
    .stButton>button:hover {background-color: #0056b3; color: white;}
    h1 {text-align: center; color: #2c3e50;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    config = Cfg.load_config_from_name('vgg_transformer')
    config['device'] = 'cpu'
    return Predictor(config)

detector = load_model()

st.title(" ?")
st.markdown("---")

# TẠO 2 TAB GIAO DIỆN
tab1, tab2 = st.tabs([" Tải Ảnh", " Vẽ Tay"])

# --- TAB 1: TẢI ẢNH ---
with tab1:
    st.subheader("Tải ảnh có chứa 1 dòng chữ")
    uploaded_file = st.file_uploader("Chọn ảnh từ máy của bạn...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Ảnh gốc', use_container_width=True)
        
        if st.button(' Nhận dạng ảnh', key='btn_upload'):
            with st.spinner('AI đang quét...'):
                text = detector.predict(image)
                st.success("Hoàn thành!")
                st.info(f"**KẾT QUẢ:** {text}")

# --- TAB 2: VẼ TAY ---
with tab2:
    st.subheader("Viết chữ trực tiếp")
    st.write("Dùng chuột hoặc màn hình cảm ứng để viết 1 dòng chữ ngắn vào khung trắng bên dưới:")
    
    # Khởi tạo bảng vẽ
    canvas_result = st_canvas(
        fill_color="rgba(255, 165, 0, 0.3)", 
        stroke_width=4,            # Độ dày nét bút (nên để 4-5 để nét giống bút bi)
        stroke_color="#000000",    # Màu mực đen
        background_color="#FFFFFF",# Nền giấy trắng
        height=150,                # Chiều cao khung vẽ (vừa 1 dòng chữ)
        width=700,                 # Chiều dài khung vẽ
        drawing_mode="freedraw",
        key="canvas",
    )
    
    if st.button(' Nhận dạng nét vẽ', key='btn_draw'):
        if canvas_result.image_data is not None:
            # Lấy dữ liệu vẽ và chuyển thành ảnh RGB nền trắng
            drawn_img_array = canvas_result.image_data
            drawn_img = Image.fromarray(drawn_img_array.astype('uint8'), 'RGBA')
            
            # Tạo nền trắng để ghép nét vẽ vào (vì vietocr thích nền trắng chữ đen)
            background = Image.new("RGB", drawn_img.size, (255, 255, 255))
            background.paste(drawn_img, mask=drawn_img.split()[3]) 
            
            with st.spinner('AI đang dịch nét chữ...'):
                text = detector.predict(background)
                st.success("Hoàn thành!")
                st.info(f"**KẾT QUẢ:** {text}")
        else:
            st.warning("Bạn chưa vẽ gì cả!")