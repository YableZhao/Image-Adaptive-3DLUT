import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
from PIL import Image
import os
import torchvision.transforms.functional as TF

# Import models
from models_x import Generator3DLUT_identity, Generator3DLUT_zero, Classifier, Classifier_unpaired, TrilinearInterpolation

st.set_page_config(page_title="3D LUT Viewer", layout="wide")

st.title("🎨 Image-Adaptive 3D LUT 可视化工具")
st.markdown("实时调节 LUT 权重，查看增强效果和 3D LUT 可视化")

# Sidebar controls
st.sidebar.header("⚙️ 配置")

# Model selection
model_dir = st.sidebar.text_input("模型目录", "pretrained_models/sRGB")
luts_name = st.sidebar.text_input("LUT 文件名", "LUTs.pth")
classifier_name = st.sidebar.text_input("Classifier 文件名", "classifier.pth")
classifier_type = st.sidebar.selectbox("Classifier 类型", ["paired", "unpaired"])

# Image selection
image_dir = st.sidebar.text_input("图像目录", "demo_images/sRGB")
available_images = []
if os.path.exists(image_dir):
    available_images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    available_images.sort()

if available_images:
    image_name = st.sidebar.selectbox("选择图像", available_images, index=0)
else:
    image_name = st.sidebar.text_input("图像文件名", "a1629.jpg")

# Visualization settings
st.sidebar.header("📊 可视化设置")
cube_samples = st.sidebar.slider("LUT Cube 采样密度", 5, 33, 17, help="控制3D可视化的点数")
point_size = st.sidebar.slider("点大小", 1, 10, 4, help="3D图中点的大小")
point_opacity = st.sidebar.slider("点透明度", 0.1, 1.0, 0.7, 0.1, help="透明度：1=完全不透明")

# Visualization mode
viz_mode = st.sidebar.radio(
    "可视化模式",
    ["标准模式", "切片模式", "偏差模式"],
    help="标准：显示完整LUT | 切片：显示特定平面 | 偏差：显示与恒等LUT的差异"
)

# Slice settings for slice mode
if viz_mode == "切片模式":
    slice_axis = st.sidebar.selectbox("切片轴", ["R (红色)", "G (绿色)", "B (蓝色)"])
    slice_position = st.sidebar.slider("切片位置", 0.0, 1.0, 0.5, 0.1)

show_combined = st.sidebar.checkbox("显示组合LUT", value=True)
show_individual = st.sidebar.checkbox("显示单个LUT", value=False)
show_identity = st.sidebar.checkbox("显示理想恒等LUT（参考）", value=True, help="显示完全不改变颜色的理想LUT")
show_cube_frame = st.sidebar.checkbox("显示立方体边框", value=True)

# Camera angle presets
st.sidebar.subheader("📷 预设视角")
view_preset = st.sidebar.radio(
    "选择视角",
    ["自由旋转", "正面", "侧面", "顶部", "对角线"],
    help="快速切换到不同观察角度"
)

# Load models
@st.cache_resource
def load_models(model_dir, luts_name, classifier_name, classifier_type):
    try:
        # Load LUTs
        LUTs = torch.load(os.path.join(model_dir, luts_name), map_location="cpu")
        
        LUT0 = Generator3DLUT_identity()
        LUT1 = Generator3DLUT_zero()
        LUT2 = Generator3DLUT_zero()
        
        LUT0.load_state_dict(LUTs["0"])
        LUT1.load_state_dict(LUTs["1"])
        LUT2.load_state_dict(LUTs["2"])
        
        LUT0.eval()
        LUT1.eval()
        LUT2.eval()
        
        # Load classifier
        classifier = Classifier() if classifier_type == "paired" else Classifier_unpaired()
        classifier.load_state_dict(torch.load(os.path.join(model_dir, classifier_name), map_location="cpu"))
        classifier.eval()
        
        trilinear = TrilinearInterpolation()
        
        return LUT0, LUT1, LUT2, classifier, trilinear, None
    except Exception as e:
        return None, None, None, None, None, str(e)

LUT0, LUT1, LUT2, classifier, trilinear, error = load_models(model_dir, luts_name, classifier_name, classifier_type)

if error:
    st.error(f"❌ 模型加载失败: {error}")
    st.stop()

st.sidebar.success("✅ 模型加载成功")

# Load image
@st.cache_data
def load_image(image_path):
    try:
        img = Image.open(image_path)
        img_tensor = TF.to_tensor(img).unsqueeze(0)
        return img, img_tensor, None
    except Exception as e:
        return None, None, str(e)

image_path = os.path.join(image_dir, image_name)
original_img, img_tensor, img_error = load_image(image_path)

if img_error:
    st.error(f"❌ 图像加载失败: {img_error}")
    st.stop()

# Main layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📷 输入图像")
    st.image(original_img, width='stretch')

# Weight controls
st.sidebar.header("🎚️ LUT 权重控制")

use_classifier = st.sidebar.checkbox("使用 Classifier 预测权重", value=False)

if use_classifier:
    with torch.no_grad():
        pred = classifier(img_tensor).squeeze()
    w0_default = float(pred[0].item())
    w1_default = float(pred[1].item())
    w2_default = float(pred[2].item())
    st.sidebar.info(f"Classifier 预测:\n- LUT0: {w0_default:.4f}\n- LUT1: {w1_default:.4f}\n- LUT2: {w2_default:.4f}")
else:
    w0_default = 1.0
    w1_default = 0.0
    w2_default = 0.0

normalize_weights = st.sidebar.checkbox("归一化权重 (sum=1)", value=False)

w0 = st.sidebar.slider("LUT0 权重 (Identity)", -2.0, 2.0, w0_default, 0.01)
w1 = st.sidebar.slider("LUT1 权重", -2.0, 2.0, w1_default, 0.01)
w2 = st.sidebar.slider("LUT2 权重", -2.0, 2.0, w2_default, 0.01)

if normalize_weights:
    total = w0 + w1 + w2
    if total != 0:
        w0, w1, w2 = w0/total, w1/total, w2/total
    st.sidebar.text(f"归一化后:\n{w0:.4f}, {w1:.4f}, {w2:.4f}")

st.sidebar.metric("权重和", f"{w0+w1+w2:.4f}")

# Apply LUT
with torch.no_grad():
    combined_LUT = w0 * LUT0.LUT + w1 * LUT1.LUT + w2 * LUT2.LUT
    _, result = trilinear(combined_LUT, img_tensor)
    
    # Convert to image
    result_np = result.squeeze().mul_(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
    result_img = Image.fromarray(result_np)

with col2:
    st.subheader("✨ 增强结果")
    st.image(result_img, width='stretch')

# 3D LUT Visualization
st.header("🧊 3D LUT 可视化（可拖动旋转、滚轮缩放）")

def get_camera_settings(preset):
    """Get camera settings for different view presets"""
    cameras = {
        "自由旋转": dict(eye=dict(x=1.5, y=1.5, z=1.5)),
        "正面": dict(eye=dict(x=0, y=0, z=2.5)),
        "侧面": dict(eye=dict(x=2.5, y=0, z=0)),
        "顶部": dict(eye=dict(x=0, y=2.5, z=0)),
        "对角线": dict(eye=dict(x=2, y=2, z=2))
    }
    return cameras.get(preset, cameras["自由旋转"])

def create_ideal_identity_lut(dim=33):
    """Create a perfect identity LUT for reference"""
    lut = torch.zeros(3, dim, dim, dim)
    for i in range(dim):
        for j in range(dim):
            for k in range(dim):
                lut[0, i, j, k] = i / (dim - 1)
                lut[1, i, j, k] = j / (dim - 1)
                lut[2, i, j, k] = k / (dim - 1)
    return lut

def sample_lut_for_visualization(lut_tensor, num_samples, mode="standard", slice_axis=None, slice_pos=0.5):
    """Sample LUT for 3D visualization with different modes"""
    dim = lut_tensor.shape[-1]
    
    if mode == "切片模式" and slice_axis is not None:
        # Sample only a slice
        axis_map = {"R (红色)": 0, "G (绿色)": 1, "B (蓝色)": 2}
        axis_idx = axis_map[slice_axis]
        slice_idx = int(slice_pos * (dim - 1))
        
        indices = np.linspace(0, dim-1, num_samples, dtype=int)
        points = []
        colors = []
        
        for i in indices:
            for j in indices:
                coords = [i, j, slice_idx]
                if axis_idx == 0:
                    coords = [slice_idx, i, j]
                elif axis_idx == 1:
                    coords = [i, slice_idx, j]
                
                r_in = coords[0] / (dim - 1)
                g_in = coords[1] / (dim - 1)
                b_in = coords[2] / (dim - 1)
                
                r_out = lut_tensor[0, coords[0], coords[1], coords[2]].item()
                g_out = lut_tensor[1, coords[0], coords[1], coords[2]].item()
                b_out = lut_tensor[2, coords[0], coords[1], coords[2]].item()
                
                points.append([r_in, g_in, b_in])
                colors.append([r_out, g_out, b_out])
    else:
        # Standard full sampling
        indices = np.linspace(0, dim-1, num_samples, dtype=int)
        points = []
        colors = []
        
        for i in indices:
            for j in indices:
                for k in indices:
                    r_in = i / (dim - 1)
                    g_in = j / (dim - 1)
                    b_in = k / (dim - 1)
                    
                    r_out = lut_tensor[0, i, j, k].item()
                    g_out = lut_tensor[1, i, j, k].item()
                    b_out = lut_tensor[2, i, j, k].item()
                    
                    points.append([r_in, g_in, b_in])
                    colors.append([r_out, g_out, b_out])
    
    return np.array(points), np.array(colors)

def plot_lut_3d_interactive(lut_tensor, title, num_samples, point_size, opacity, show_frame, camera_preset, 
                            mode="standard", slice_axis=None, slice_pos=0.5, reference_lut=None):
    """Plot interactive 3D LUT using Plotly"""
    
    if mode == "偏差模式" and reference_lut is not None:
        # Show deviation from reference
        deviation = lut_tensor - reference_lut
        points, _ = sample_lut_for_visualization(lut_tensor, num_samples)
        _, colors = sample_lut_for_visualization(deviation, num_samples)
        
        # Color by deviation magnitude
        colors_clamped = np.clip(colors, -1, 1)
        # Map deviation to colors: negative=blue, zero=white, positive=red
        deviation_colors = []
        for c in colors_clamped:
            mag = np.linalg.norm(c)
            if mag > 0.5:
                deviation_colors.append([1, 0, 0])  # Red for large positive
            elif mag > 0.1:
                deviation_colors.append([1, 0.5, 0])  # Orange for medium
            else:
                deviation_colors.append([0.5, 0.5, 0.5])  # Gray for small
    else:
        points, colors = sample_lut_for_visualization(lut_tensor, num_samples, mode, slice_axis, slice_pos)
        colors_clamped = np.clip(colors, 0, 1)
        deviation_colors = colors_clamped
    
    # Convert to RGB strings for plotly
    rgb_colors = [f'rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})' for c in deviation_colors]
    
    # Create scatter plot
    scatter = go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode='markers',
        marker=dict(
            size=point_size,
            color=rgb_colors,
            opacity=opacity,
            line=dict(width=0)
        ),
        text=[f'In: ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})<br>Out: ({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})' 
              for p, c in zip(points, colors)],
        hoverinfo='text',
        name='LUT Points'
    )
    
    data = [scatter]
    
    # Add cube frame if requested
    if show_frame:
        edges = [
            # Bottom face
            ([0,1],[0,0],[0,0]), ([1,1],[0,1],[0,0]), ([1,0],[1,1],[0,0]), ([0,0],[1,0],[0,0]),
            # Top face
            ([0,1],[0,0],[1,1]), ([1,1],[0,1],[1,1]), ([1,0],[1,1],[1,1]), ([0,0],[1,0],[1,1]),
            # Vertical edges
            ([0,0],[0,0],[0,1]), ([1,1],[0,0],[0,1]), ([1,1],[1,1],[0,1]), ([0,0],[1,1],[0,1])
        ]
        
        for edge in edges:
            data.append(go.Scatter3d(
                x=edge[0], y=edge[1], z=edge[2],
                mode='lines',
                line=dict(color='gray', width=2),
                showlegend=False,
                hoverinfo='skip'
            ))
    
    # Add diagonal reference line for identity
    if mode == "标准模式":
        data.append(go.Scatter3d(
            x=[0, 1], y=[0, 1], z=[0, 1],
            mode='lines',
            line=dict(color='yellow', width=4, dash='dash'),
            name='恒等线 (y=x)',
            hoverinfo='name'
        ))
    
    # Layout settings
    layout = go.Layout(
        title=dict(text=title, font=dict(size=16)),
        scene=dict(
            xaxis=dict(title='R (Red)', range=[0, 1], showbackground=True, backgroundcolor='rgb(230, 230, 230)'),
            yaxis=dict(title='G (Green)', range=[0, 1], showbackground=True, backgroundcolor='rgb(230, 230, 230)'),
            zaxis=dict(title='B (Blue)', range=[0, 1], showbackground=True, backgroundcolor='rgb(230, 230, 230)'),
            camera=get_camera_settings(camera_preset),
            aspectmode='cube'
        ),
        showlegend=True if mode == "标准模式" else False,
        hovermode='closest',
        height=600
    )
    
    fig = go.Figure(data=data, layout=layout)
    
    # Add config for better interaction
    config = {
        'displayModeBar': True,
        'displaylogo': False,
        'modeBarButtonsToRemove': ['select2d', 'lasso2d'],
        'toImageButtonOptions': {
            'format': 'png',
            'filename': 'lut_3d_view',
            'height': 1200,
            'width': 1200,
            'scale': 2
        }
    }
    
    return fig, config

# Create ideal identity LUT for reference
ideal_lut = create_ideal_identity_lut(dim=33)

# Show ideal identity LUT
if show_identity:
    st.subheader("📐 理想恒等 LUT（完全不改变颜色的参考）")
    st.markdown("💡 这个 LUT 完全不改变颜色（输入=输出），所有点都在对角线上")
    
    with st.spinner("生成理想恒等 LUT..."):
        slice_settings = (slice_axis, slice_position) if viz_mode == "切片模式" else (None, 0.5)
        fig_ideal, config_ideal = plot_lut_3d_interactive(
            ideal_lut,
            "理想恒等 LUT (Identity) | 输入 = 输出",
            cube_samples,
            point_size,
            point_opacity,
            show_cube_frame,
            view_preset,
            mode=viz_mode,
            slice_axis=slice_settings[0],
            slice_pos=slice_settings[1]
        )
        st.plotly_chart(fig_ideal, width='stretch', config=config_ideal)

# Show combined LUT
if show_combined:
    st.subheader(f"🎯 组合 LUT (权重: {w0:.3f}, {w1:.3f}, {w2:.3f})")
    
    if viz_mode == "偏差模式":
        st.markdown("🔴 **偏差模式**: 红色=大偏差，橙色=中等偏差，灰色=小偏差")
    elif viz_mode == "切片模式":
        st.markdown(f"✂️ **切片模式**: 显示 {slice_axis} = {slice_position:.2f} 的平面")
    else:
        st.markdown("💡 **提示**: 用鼠标拖动旋转、滚轮缩放、双击重置视角")
    
    with st.spinner("生成交互式 3D 可视化..."):
        slice_settings = (slice_axis, slice_position) if viz_mode == "切片模式" else (None, 0.5)
        fig_combined, config_combined = plot_lut_3d_interactive(
            combined_LUT,
            f"Combined LUT | Weights: [{w0:.2f}, {w1:.2f}, {w2:.2f}]",
            cube_samples,
            point_size,
            point_opacity,
            show_cube_frame,
            view_preset,
            mode=viz_mode,
            slice_axis=slice_settings[0],
            slice_pos=slice_settings[1],
            reference_lut=ideal_lut
        )
        st.plotly_chart(fig_combined, width='stretch', config=config_combined)

# Show individual LUTs
if show_individual:
    st.subheader("🎨 各个基础 LUT")
    col_lut1, col_lut2, col_lut3 = st.columns(3)
    
    slice_settings = (slice_axis, slice_position) if viz_mode == "切片模式" else (None, 0.5)
    
    with col_lut1:
        st.markdown("**LUT0 (Identity)**")
        with st.spinner("生成 LUT0..."):
            fig0, config0 = plot_lut_3d_interactive(
                LUT0.LUT, "LUT0 (Identity)", 
                cube_samples, point_size, point_opacity, 
                show_cube_frame, view_preset,
                mode=viz_mode,
                slice_axis=slice_settings[0],
                slice_pos=slice_settings[1],
                reference_lut=ideal_lut
            )
            st.plotly_chart(fig0, width='stretch', config=config0)
    
    with col_lut2:
        st.markdown("**LUT1**")
        with st.spinner("生成 LUT1..."):
            fig1, config1 = plot_lut_3d_interactive(
                LUT1.LUT, "LUT1", 
                cube_samples, point_size, point_opacity, 
                show_cube_frame, view_preset,
                mode=viz_mode,
                slice_axis=slice_settings[0],
                slice_pos=slice_settings[1],
                reference_lut=ideal_lut
            )
            st.plotly_chart(fig1, width='stretch', config=config1)
    
    with col_lut3:
        st.markdown("**LUT2**")
        with st.spinner("生成 LUT2..."):
            fig2, config2 = plot_lut_3d_interactive(
                LUT2.LUT, "LUT2", 
                cube_samples, point_size, point_opacity, 
                show_cube_frame, view_preset,
                mode=viz_mode,
                slice_axis=slice_settings[0],
                slice_pos=slice_settings[1],
                reference_lut=ideal_lut
            )
            st.plotly_chart(fig2, width='stretch', config=config2)

# Statistics
with st.expander("📊 LUT 统计信息与偏差分析"):
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    
    # Calculate deviation from ideal
    lut0_dev = torch.norm(LUT0.LUT - ideal_lut).item()
    lut1_dev = torch.norm(LUT1.LUT - ideal_lut).item()
    lut2_dev = torch.norm(LUT2.LUT - ideal_lut).item()
    combined_dev = torch.norm(combined_LUT - ideal_lut).item()
    
    with col_s1:
        st.metric("LUT0 均值", f"{LUT0.LUT.mean().item():.4f}")
        st.metric("LUT0 标准差", f"{LUT0.LUT.std().item():.4f}")
        st.metric("与理想LUT偏差", f"{lut0_dev:.4f}")
    
    with col_s2:
        st.metric("LUT1 均值", f"{LUT1.LUT.mean().item():.4f}")
        st.metric("LUT1 标准差", f"{LUT1.LUT.std().item():.4f}")
        st.metric("与理想LUT偏差", f"{lut1_dev:.4f}")
    
    with col_s3:
        st.metric("LUT2 均值", f"{LUT2.LUT.mean().item():.4f}")
        st.metric("LUT2 标准差", f"{LUT2.LUT.std().item():.4f}")
        st.metric("与理想LUT偏差", f"{lut2_dev:.4f}")
    
    with col_s4:
        st.metric("组合 LUT 均值", f"{combined_LUT.mean().item():.4f}")
        st.metric("组合 LUT 标准差", f"{combined_LUT.std().item():.4f}")
        st.metric("与理想LUT偏差", f"{combined_dev:.4f}")

# Export functionality
st.sidebar.header("💾 导出")
if st.sidebar.button("保存增强图像"):
    output_path = f"demo_results/enhanced_{image_name}"
    os.makedirs("demo_results", exist_ok=True)
    result_img.save(output_path, quality=95)
    st.sidebar.success(f"✅ 已保存到 {output_path}")

if st.sidebar.button("导出组合 LUT (.cube)"):
    output_path = f"demo_results/combined_lut.cube"
    os.makedirs("demo_results", exist_ok=True)
    
    dim = combined_LUT.shape[-1]
    with open(output_path, 'w') as f:
        f.write(f"# Created by 3D LUT Viewer\n")
        f.write(f"# Weights: LUT0={w0:.4f}, LUT1={w1:.4f}, LUT2={w2:.4f}\n")
        f.write(f"LUT_3D_SIZE {dim}\n\n")
        
        for b in range(dim):
            for g in range(dim):
                for r in range(dim):
                    r_out = combined_LUT[0, r, g, b].item()
                    g_out = combined_LUT[1, r, g, b].item()
                    b_out = combined_LUT[2, r, g, b].item()
                    f.write(f"{r_out:.6f} {g_out:.6f} {b_out:.6f}\n")
    
    st.sidebar.success(f"✅ 已导出到 {output_path}")

# Footer
st.markdown("---")
st.markdown("""
### 💡 使用说明

#### 🎨 可视化模式
- **标准模式**: 显示完整 LUT 立方体，黄色虚线表示恒等线（输入=输出）
- **切片模式**: 只显示特定平面，更容易看清内部结构
- **偏差模式**: 显示与理想恒等 LUT 的差异（红色=大改变，灰色=小改变）

#### 🖱️ 3D 交互
- **拖动鼠标** 旋转视角
- **滚轮** 缩放
- **双击** 重置视角
- **Shift+拖动** 平移视图
- **📸 右上角相机图标** 导出高清截图

#### 📐 理想恒等 LUT
- 完全不改变颜色的参考 LUT
- 所有点都在对角线上（R=G=B 时在空间对角线）
- 用于对比：偏离对角线越远，颜色改变越大

#### 🔍 查看内部技巧
- 降低透明度到 0.3-0.5 可以看透外层点
- 使用切片模式查看特定平面
- 旋转到侧面/顶部视角观察分布
""")

st.info("🎨 **颜色解读**: 点的位置=输入RGB，点的颜色=输出RGB。理想 Identity LUT 应该所有点都在对角线上，且点的位置颜色与点的实际颜色相同。")
