import io
import cv2
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from PIL import Image

# --- 網頁設定 ---
st.set_page_config(page_title="PDF 浮水印與解答移除工具", layout="wide")
st.title("📄 試題本浮水印/解答移除工具 (掃描/電子檔通用版)")


# --- 工具函數 ---
def build_hsv_mask(hsv_img, h_min, h_max, s_min, s_max, v_min, v_max):
    """建立 HSV 遮罩，自動支援 Hue 跨越 0/179 邊界（如正紅色）"""
    if h_min <= h_max:
        lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
        upper = np.array([h_max, s_max, v_max], dtype=np.uint8)
        return cv2.inRange(hsv_img, lower, upper)

    mask_a = cv2.inRange(
        hsv_img,
        np.array([h_min, s_min, v_min], dtype=np.uint8),
        np.array([179, s_max, v_max], dtype=np.uint8),
    )
    mask_b = cv2.inRange(
        hsv_img,
        np.array([0, s_min, v_min], dtype=np.uint8),
        np.array([h_max, s_max, v_max], dtype=np.uint8),
    )
    return cv2.bitwise_or(mask_a, mask_b)


def hex_to_opencv_hsv(hex_color):
    """將 #RRGGBB 轉成 OpenCV HSV (H: 0~179, S/V: 0~255)"""
    hex_str = hex_color.lstrip("#")
    r, g, b = (int(hex_str[i : i + 2], 16) for i in (0, 2, 4))
    rgb_pixel = np.uint8([[[r, g, b]]])
    hsv_pixel = cv2.cvtColor(rgb_pixel, cv2.COLOR_RGB2HSV)[0][0]
    return int(hsv_pixel[0]), int(hsv_pixel[1]), int(hsv_pixel[2])


def pixmap_to_rgb_array(pix):
    """將 PyMuPDF Pixmap 安全轉換為 RGB NumPy 陣列"""
    img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 1:
        return cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    if pix.n == 4:
        return cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    return img_array


def analyze_watermark_candidates(img_array, top_k=6):
    """統計畫面中非純白、非純黑的常見色塊，輔助判斷浮水印 HSV"""
    h, w = img_array.shape[:2]
    scale = min(1.0, 320.0 / max(h, w))
    if scale < 1.0:
        small = cv2.resize(img_array, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = img_array

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    # 排除純白背景 (V>=248 且 S<=15) 與深黑文字 (V<=65)
    is_bg = (hsv[:, :, 2] >= 248) & (hsv[:, :, 1] <= 15)
    is_black = hsv[:, :, 2] <= 65
    valid_rgb = small[~(is_bg | is_black)]

    if len(valid_rgb) == 0:
        return []

    quantized = (valid_rgb // 16) * 16 + 8
    quantized = np.clip(quantized, 0, 255).astype(np.uint8)
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    order = np.argsort(-counts)[:top_k]

    total = len(valid_rgb)
    results = []
    for idx in order:
        r, g, b = [int(x) for x in colors[idx]]
        hex_str = f"#{r:02X}{g:02X}{b:02X}"
        hsv_val = hex_to_opencv_hsv(hex_str)
        pct = (counts[idx] / total) * 100.0
        results.append((hex_str, hsv_val, pct))
    return results


def clean_native_page(page, remove_annots=True):
    """清除電子檔 PDF 頁面的原生註解/浮水印標記"""
    if remove_annots:
        for annot in list(page.annots() or []):
            page.delete_annot(annot)


def process_image(
    pix,
    remove_pink,
    p_h_min,
    p_h_max,
    p_include_low_red,
    p_s_min,
    p_v_min,
    remove_blue,
    b_h_min,
    b_h_max,
    b_s_min,
    b_v_min,
    remove_gray,
    g_h_min,
    g_h_max,
    g_s_max,
    g_v_min,
    use_custom,
    custom_hex,
    custom_h_tol,
    custom_s_min,
    custom_v_min,
    dilate_px,
):
    """將 PDF 頁面轉換為圖片，並依 HSV 條件去除浮水印"""
    img_array = pixmap_to_rgb_array(pix)
    hsv_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    combined_mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)

    # 1. 粉色 / 紅色遮罩（支援低 Hue 紅色段）
    if remove_pink:
        mask_pink = build_hsv_mask(hsv_img, p_h_min, p_h_max, p_s_min, 255, p_v_min, 255)
        combined_mask = cv2.bitwise_or(combined_mask, mask_pink)
        if p_include_low_red:
            mask_low_red = build_hsv_mask(hsv_img, 0, 15, p_s_min, 255, p_v_min, 255)
            combined_mask = cv2.bitwise_or(combined_mask, mask_low_red)

    # 2. 藍色遮罩
    if remove_blue:
        mask_blue = build_hsv_mask(hsv_img, b_h_min, b_h_max, b_s_min, 255, b_v_min, 255)
        combined_mask = cv2.bitwise_or(combined_mask, mask_blue)

    # 3. 灰色遮罩（低飽和度 + 中高明度）
    if remove_gray:
        mask_gray = build_hsv_mask(hsv_img, g_h_min, g_h_max, 0, g_s_max, g_v_min, 255)
        combined_mask = cv2.bitwise_or(combined_mask, mask_gray)

    # 4. 自訂吸管顏色遮罩
    if use_custom:
        ch, _, _ = hex_to_opencv_hsv(custom_hex)
        c_h_min = (ch - custom_h_tol) % 180
        c_h_max = (ch + custom_h_tol) % 180
        mask_custom = build_hsv_mask(hsv_img, c_h_min, c_h_max, custom_s_min, 255, custom_v_min, 255)
        combined_mask = cv2.bitwise_or(combined_mask, mask_custom)

    # 5. 掃描檔抗鋸齒邊緣微擴張
    if dilate_px > 0:
        kernel = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), np.uint8)
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=1)

    result_img = img_array.copy()
    result_img[combined_mask > 0] = [255, 255, 255]
    return img_array, result_img


# --- 側邊欄：參數微調 ---
st.sidebar.header("⚡ 電子檔原生清理")
remove_annots = st.sidebar.checkbox("移除 PDF 註解/圖章浮水印 (Annotations)", value=True)

st.sidebar.markdown("---")
st.sidebar.header("🎨 影像浮水印顏色清除")

# 【粉色/紅色設定】
st.sidebar.markdown("### 🌸 粉色 / 紅色清除")
remove_pink = st.sidebar.checkbox("啟用去除粉/紅色", value=True)
p_h_min, p_h_max = st.sidebar.slider("粉色 Hue 範圍", 0, 179, (135, 179))
p_include_low_red = st.sidebar.checkbox("同時包含正紅/偏橘紅 (Hue 0~15)", value=True)
p_s_min = st.sidebar.slider("粉色 Saturation 最小值", 0, 255, 20)
p_v_min = st.sidebar.slider("粉色 Value 最小值", 0, 255, 120)

st.sidebar.markdown("---")

# 【藍色設定】
st.sidebar.markdown("### 🌊 藍色清除")
remove_blue = st.sidebar.checkbox("啟用去除藍色", value=True)
b_h_min, b_h_max = st.sidebar.slider("藍色 Hue 範圍", 0, 179, (90, 130))
b_s_min = st.sidebar.slider("藍色 Saturation 最小值", 0, 255, 20)
b_v_min = st.sidebar.slider("藍色 Value 最小值", 0, 255, 120)

st.sidebar.markdown("---")

# 【灰色設定】
st.sidebar.markdown("### 🐘 灰色清除")
remove_gray = st.sidebar.checkbox("啟用去除灰色", value=True)
g_h_min, g_h_max = st.sidebar.slider("灰色 Hue 範圍", 0, 179, (0, 179))
g_s_max = st.sidebar.slider("灰色 Saturation 最大值", 0, 255, 45)
g_v_min = st.sidebar.slider("灰色 Value 最小值", 0, 255, 125)

st.sidebar.markdown("---")

# 【自訂吸管顏色】
st.sidebar.markdown("### 🎯 自訂吸管顏色 (綠/黃/橘/紫等)")
use_custom = st.sidebar.checkbox("啟用自訂顏色清除", value=False)
custom_hex = st.sidebar.color_picker("選擇浮水印顏色", "#FFCC00")
custom_h_tol = st.sidebar.slider("色相容差 (Hue ±)", 1, 45, 15)
custom_s_min = st.sidebar.slider("自訂 Saturation 最小值", 0, 255, 20)
custom_v_min = st.sidebar.slider("自訂 Value 最小值", 0, 255, 100)

st.sidebar.markdown("---")

# 【掃描檔與輸出設定】
st.sidebar.markdown("### ⚙️ 掃描雜訊與解析度")
dilate_px = st.sidebar.slider("邊緣微擴張 (去掃描毛邊 px)", 0, 2, 0)
render_scale = st.sidebar.select_slider("渲染解析度倍率", options=[1.5, 2.0, 2.5, 3.0], value=2.0)


# --- 初始化 Session State ---
if "final_pdf_bytes" not in st.session_state:
    st.session_state.final_pdf_bytes = None
if "native_pdf_bytes" not in st.session_state:
    st.session_state.native_pdf_bytes = None
if "last_file_key" not in st.session_state:
    st.session_state.last_file_key = None


# --- 主畫面：上傳區 ---
uploaded_file = st.file_uploader("上傳 PDF 檔案", type=["pdf"])

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_key = f"{uploaded_file.name}_{len(file_bytes)}"
    if st.session_state.last_file_key != file_key:
        st.session_state.final_pdf_bytes = None
        st.session_state.native_pdf_bytes = None
        st.session_state.last_file_key = file_key

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    total_pages = doc.page_count

    # 若 PDF 含 OCG 圖層，提供關閉特定圖層的選項
    hidden_ocgs = []
    try:
        ocgs = doc.get_ocgs()
        if ocgs:
            with st.sidebar.expander("📑 偵測到 PDF 圖層 (OCG)", expanded=False):
                for xref, info in ocgs.items():
                    layer_name = info.get("name", f"Layer {xref}")
                    if st.checkbox(f"隱藏圖層：{layer_name}", key=f"ocg_{xref}"):
                        hidden_ocgs.append(xref)
            if hidden_ocgs:
                doc.set_layer(-1, off=hidden_ocgs)
    except Exception:
        pass

    col_info, col_page = st.columns([2, 1])
    with col_info:
        st.write(f"📂 檔案已上傳，共 **{total_pages}** 頁。")
    with col_page:
        preview_page_num = st.number_input("預覽頁碼", min_value=1, max_value=total_pages, value=1, step=1)

    # --- 即時預覽指定頁 ---
    st.markdown(f"### 👁️ 第 {preview_page_num} 頁即時預覽")
    page_preview = doc.load_page(preview_page_num - 1)
    clean_native_page(page_preview, remove_annots=remove_annots)

    matrix = fitz.Matrix(render_scale, render_scale)
    pix_preview = page_preview.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)

    orig_img, clean_img = process_image(
        pix_preview,
        remove_pink,
        p_h_min,
        p_h_max,
        p_include_low_red,
        p_s_min,
        p_v_min,
        remove_blue,
        b_h_min,
        b_h_max,
        b_s_min,
        b_v_min,
        remove_gray,
        g_h_min,
        g_h_max,
        g_s_max,
        g_v_min,
        use_custom,
        custom_hex,
        custom_h_tol,
        custom_s_min,
        custom_v_min,
        dilate_px,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write("🔍 **原始圖片**")
        st.image(orig_img, use_container_width=True)
    with col2:
        st.write("✨ **處理後**")
        st.image(clean_img, use_container_width=True)

    # --- HSV 診斷輔助 ---
    with st.expander("🧪 還是清不掉？點此查看本頁浮水印候選色與 HSV 數值"):
        candidates = analyze_watermark_candidates(orig_img)
        if not candidates:
            st.info("本頁沒有偵測到明顯的非黑白中間色。")
        else:
            st.caption("可將以下偵測到的 HEX 色碼填入左側「🎯 自訂吸管顏色」，或依 HSV 數值微調滑桿：")
            cols = st.columns(len(candidates))
            for col, (hex_str, (ch, cs, cv), pct) in zip(cols, candidates):
                with col:
                    st.color_picker(f"{hex_str}", hex_str, disabled=True, key=f"swatch_{preview_page_num}_{hex_str}")
                    st.caption(f"H:{ch} S:{cs} V:{cv}\n({pct:.1f}%)")

    # --- 全部處理與下載區 ---
    st.markdown("---")
    st.markdown("### 🚀 執行全檔處理")

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        run_image_clean = st.button("開始處理全份文件 (圖片去色版，掃描/電子皆適用)")
    with btn_col2:
        run_native_only = st.button("⚡ 僅執行電子檔原生清理 (無損保留文字，僅移除註解/圖層)")

    if run_image_clean:
        st.session_state.final_pdf_bytes = None
        progress_bar = st.progress(0)
        status_text = st.empty()
        processed_pil_images = []

        for i in range(total_pages):
            status_text.text(f"正在處理第 {i + 1} / {total_pages} 頁...")
            page = doc.load_page(i)
            clean_native_page(page, remove_annots=remove_annots)
            pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)

            _, clean_img_array = process_image(
                pix,
                remove_pink,
                p_h_min,
                p_h_max,
                p_include_low_red,
                p_s_min,
                p_v_min,
                remove_blue,
                b_h_min,
                b_h_max,
                b_s_min,
                b_v_min,
                remove_gray,
                g_h_min,
                g_h_max,
                g_s_max,
                g_v_min,
                use_custom,
                custom_hex,
                custom_h_tol,
                custom_s_min,
                custom_v_min,
                dilate_px,
            )
            processed_pil_images.append(Image.fromarray(clean_img_array))
            progress_bar.progress((i + 1) / total_pages)

        status_text.text("圖片處理完畢！正在打包成 PDF...")
        pdf_buffer = io.BytesIO()
        output_dpi = 72.0 * render_scale
        processed_pil_images[0].save(
            pdf_buffer,
            format="PDF",
            save_all=True,
            append_images=processed_pil_images[1:],
            resolution=output_dpi,
        )
        st.session_state.final_pdf_bytes = pdf_buffer.getvalue()
        progress_bar.empty()
        status_text.success("🎉 全份文件處理完成！請點擊下方按鈕下載。")

    if run_native_only:
        native_doc = fitz.open(stream=file_bytes, filetype="pdf")
        if hidden_ocgs:
            try:
                native_doc.set_layer(-1, off=hidden_ocgs)
            except Exception:
                pass
        for i in range(native_doc.page_count):
            clean_native_page(native_doc.load_page(i), remove_annots=remove_annots)
        st.session_state.native_pdf_bytes = native_doc.tobytes(garbage=4, deflate=True)
        st.success("⚡ 電子檔原生清理完成！請點擊下方按鈕下載。")

# --- 獨立顯示下載按鈕 ---
if st.session_state.final_pdf_bytes is not None:
    st.download_button(
        label="📥 點我下載乾淨版 PDF（圖片去色版）",
        data=st.session_state.final_pdf_bytes,
        file_name="cleaned_document.pdf",
        mime="application/pdf",
    )

if st.session_state.native_pdf_bytes is not None:
    st.download_button(
        label="📥 點我下載無損清理版 PDF（僅移除註解/圖層）",
        data=st.session_state.native_pdf_bytes,
        file_name="cleaned_native_document.pdf",
        mime="application/pdf",
    )
