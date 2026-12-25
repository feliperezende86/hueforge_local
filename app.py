import io
import numpy as np
from PIL import Image, ImageEnhance
from stl import mesh
import streamlit as st

st.set_page_config(page_title="HueForge Local Generator", layout="wide")
st.title("🎨 HueForge Local Generator (Heightmap STL)")
st.markdown("Gere STLs de relevo para **Filament Blending** em camadas de `0.08mm` com apenas 3 ou 4 trocas de cor.")

with st.sidebar:
    st.header("1. Dimensões e Fatiamento")
    width_mm = st.number_input("Largura do quadro (mm)", 50, 250, 150, step=10)
    layer_height = st.selectbox("Altura de camada (mm)", [0.08, 0.12, 0.16], index=0)
    first_layer = st.number_input("Primeira camada (mm)", 0.08, 0.28, 0.16, step=0.04)
    base_layers = st.slider("Camadas de base (sólida)", 2, 10, 4)
    total_layers = st.slider("Total de camadas (relevo + base)", 15, 50, 28)
    resolution = st.slider("Resolução da malha (px na largura)", 150, 600, 350, step=50)

    st.header("2. Ajuste da Imagem")
    contrast = st.slider("Contraste", 0.5, 3.0, 1.3, 0.1)
    invert = st.checkbox("Inverter (Escuro mais alto)", value=False)

    st.header("3. Paleta / Modo de Cor")
    preset = st.radio(
        "Escolha a paleta:",
        ["Escala de Cinza (P&B)", "Colorido (Personalizado)"],
        index=0
    )

    if preset == "Escala de Cinza (P&B)":
        default_c1, default_c2, default_c3, default_c4 = "#0f0f0f", "#525252", "#b8b8b8", "#ffffff"
    else:
        default_c1, default_c2, default_c3, default_c4 = "#111111", "#1d4ed8", "#f97316", "#ffffff"

    smooth_preview = st.checkbox("Simular degradê / translucidez no preview", value=True)

    c1 = st.color_picker("Cor 1 (Base / Escura)", default_c1)
    l1 = st.slider("Trocar para Cor 2 na camada:", base_layers, total_layers - 2, base_layers + 6)
    c2 = st.color_picker("Cor 2 (Meio-tom 1)", default_c2)
    l2 = st.slider("Trocar para Cor 3 na camada:", l1 + 1, total_layers - 1, l1 + 6)
    c3 = st.color_picker("Cor 3 (Meio-tom 2)", default_c3)
    l3 = st.slider("Trocar para Cor 4 na camada:", l2 + 1, total_layers, l2 + 6)
    c4 = st.color_picker("Cor 4 (Topo / Luz)", default_c4)

uploaded_file = st.file_uploader("Envie uma foto (PNG, JPG, WEBP)", type=["png", "jpg", "jpeg", "webp"])

def hex_to_rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)], dtype=np.float32)

def generate_stl(height_map, width_mm, depth_mm):
    h, w = height_map.shape
    xs = np.linspace(0, width_mm, w)
    ys = np.linspace(depth_mm, 0, h)
    xv, yv = np.meshgrid(xs, ys)

    top_verts = np.stack((xv, yv, height_map), axis=-1).reshape(-1, 3)
    bot_verts = np.stack((xv, yv, np.zeros_like(height_map)), axis=-1).reshape(-1, 3)

    faces = []
    for r in range(h - 1):
        for c in range(w - 1):
            i = r * w + c
            faces.append([i, i + w, i + 1])
            faces.append([i + 1, i + w, i + w + 1])

    offset = h * w
    for r in range(h - 1):
        for c in range(w - 1):
            i = offset + r * w + c
            faces.append([i, i + 1, i + w])
            faces.append([i + 1, i + w + 1, i + w])

    for c in range(w - 1):
        t1, t2 = c, c + 1
        b1, b2 = offset + t1, offset + t2
        faces.extend([[t1, t2, b1], [t2, b2, b1]])
        t1, t2 = (h - 1) * w + c, (h - 1) * w + c + 1
        b1, b2 = offset + t1, offset + t2
        faces.extend([[t1, b1, t2], [t2, b1, b2]])

    for r in range(h - 1):
        t1, t2 = r * w, (r + 1) * w
        b1, b2 = offset + t1, offset + t2
        faces.extend([[t1, b1, t2], [t2, b1, b2]])
        t1, t2 = r * w + (w - 1), (r + 1) * w + (w - 1)
        b1, b2 = offset + t1, offset + t2
        faces.extend([[t1, t2, b1], [t2, b2, b1]])

    all_verts = np.vstack((top_verts, bot_verts))
    faces = np.array(faces, dtype=np.int32)
    stl_mesh = mesh.Mesh(np.zeros(faces.shape[0], dtype=mesh.Mesh.dtype))
    for i, f in enumerate(faces):
        stl_mesh.vectors[i] = all_verts[f]
    return stl_mesh

if uploaded_file:
    img = Image.open(uploaded_file).convert("L")
    img = ImageEnhance.Contrast(img).enhance(contrast)

    aspect = img.height / img.width
    new_w = resolution
    new_h = int(resolution * aspect)
    img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    arr = np.array(img_resized, dtype=np.float32) / 255.0
    if invert:
        arr = 1.0 - arr

    base_h = first_layer + (base_layers - 1) * layer_height
    max_relief_h = (total_layers - base_layers) * layer_height
    total_height_mm = base_h + max_relief_h
    depth_mm = width_mm * aspect

    height_map = base_h + arr * max_relief_h
    layer_map = np.round((height_map - first_layer) / layer_height) + 1

    rgb1, rgb2, rgb3, rgb4 = hex_to_rgb(c1), hex_to_rgb(c2), hex_to_rgb(c3), hex_to_rgb(c4)

    if smooth_preview:
        # Interpolação suave simulando a translucidez das camadas sobrepostas
        t1 = np.clip((layer_map - (l1 - 2)) / 4.0, 0.0, 1.0)[..., None]
        t2 = np.clip((layer_map - (l2 - 2)) / 4.0, 0.0, 1.0)[..., None]
        t3 = np.clip((layer_map - (l3 - 2)) / 4.0, 0.0, 1.0)[..., None]
        preview_f = rgb1 * (1 - t1) + rgb2 * t1
        preview_f = preview_f * (1 - t2) + rgb3 * t2
        preview_f = preview_f * (1 - t3) + rgb4 * t3
        preview = np.clip(preview_f, 0, 255).astype(np.uint8)
    else:
        preview = np.zeros((new_h, new_w, 3), dtype=np.uint8)
        preview[layer_map < l1] = rgb1
        preview[(layer_map >= l1) & (layer_map < l2)] = rgb2
        preview[(layer_map >= l2) & (layer_map < l3)] = rgb3
        preview[layer_map >= l3] = rgb4

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original (Escala de Cinza)")
        st.image(img_resized, use_container_width=True)
    with col2:
        st.subheader("Preview Simulado das Camadas")
        st.image(preview, use_container_width=True)

    st.info(f"""
    **Configuração no Bambu Studio:**
    * **Tamanho final:** `{width_mm:.1f} x {depth_mm:.1f} x {total_height_mm:.2f} mm`
    * **Altura de camada:** `{layer_height} mm` (Primeira camada: `{first_layer} mm`)
    * **Preenchimento (Infill):** `100%` | **Padrão:** `Rectilinear` | **Paredes:** `1`
    * **Trocas de Filamento (Change Filament):**
        1. Comece com a **Cor 1** ({c1})
        2. Na **camada {l1}** → troque para **Cor 2** ({c2})
        3. Na **camada {l2}** → troque para **Cor 3** ({c3})
        4. Na **camada {l3}** → troque para **Cor 4** ({c4})
    """)

    if st.button("⚙️ Gerar e Baixar STL", type="primary"):
        with st.spinner("Gerando malha 3D..."):
            m = generate_stl(height_map, width_mm, depth_mm)
            buf = io.BytesIO()
            m.save(filename="hueforge_local.stl", fh=buf)
            st.download_button(
                label="📥 Baixar arquivo .STL",
                data=buf.getvalue(),
                file_name="hueforge_local.stl",
                mime="application/octet-stream"
            )
