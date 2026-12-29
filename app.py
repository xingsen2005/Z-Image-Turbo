"""Z-Image-Turbo 中文 WebUI（Gradio 6）。

启动：python app.py
默认地址：http://127.0.0.1:7860
"""

from __future__ import annotations

import os
import random
import socket
import sys
import warnings
from math import gcd

os.environ.setdefault("USE_HUB_KERNELS", "NO")
# 12GB 显存下 ControlNet + 主模型很吃紧，减少显存碎片可以降低 OOM 概率
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageFilter

from engine import CONTROLNET_PRECISIONS, OUTPUT_DIR, ControlNetUnavailable, ZImageEngine, read_history

warnings.filterwarnings("ignore", category=FutureWarning)

APP_TITLE = "Z-Image-Turbo 中文工作台"
MODEL_NAME = "Z-Image-Turbo"
DEFAULT_PORT = int(os.environ.get("ZIMAGE_PORT", "7860"))

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1 方图 · 1024×1024": (1024, 1024),
    "4:3 横图 · 1152×896": (1152, 896),
    "3:4 竖图 · 896×1152": (896, 1152),
    "16:9 宽屏 · 1344×768": (1344, 768),
    "9:16 手机壁纸 · 768×1344": (768, 1344),
}
DEFAULT_RATIO = "1:1 方图 · 1024×1024"

# 自定义尺寸：必须是 16 的倍数，引擎侧同样会校验
MIN_SIDE = 512
MAX_SIDE = 2048
SIDE_STEP = 16
# 12GB 显存在 1024 级像素面积（约 1.0~1.1MP）最舒服，超出时在界面上提示
PIXEL_SOFT_LIMIT = 1_300_000

CONTROL_CANNY = "边缘提取（Canny）"
CONTROL_DIRECT = "原图直通"
CONTROL_MODES = [CONTROL_CANNY, CONTROL_DIRECT]
DEFAULT_CONTROL_MODE = CONTROL_CANNY

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.orange,
    secondary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=["Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Segoe UI", "system-ui", "sans-serif"],
)


# --------------------------------------------------------------------------- 样式
CSS = r"""
:root {
  --bg: #080a0f;
  --card: rgba(18, 21, 29, 0.88);
  --line: rgba(255, 255, 255, 0.085);
  --text: #f5f1e8;
  --muted: #98a1b1;
  --accent: #ff7a3d;
  --accent-soft: #ffc078;
  --teal: #41d8c4;
}
html, body, gradio-app {
  background: var(--bg) !important;
  color-scheme: dark !important;
}
body {
  margin: 0;
  color: var(--text) !important;
  background:
    radial-gradient(1000px 520px at 6% -8%, rgba(255, 122, 61, 0.16), transparent 62%),
    radial-gradient(900px 520px at 98% 0%, rgba(65, 216, 196, 0.11), transparent 60%),
    #080a0f !important;
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Segoe UI", system-ui, sans-serif !important;
}
.gradio-app, gradio-app { background: transparent !important; }
.gradio-container, gradio-app {
  --body-background-fill: #080a0f !important;
  --background-fill-primary: #080a0f !important;
  --background-fill-secondary: #10131b !important;
  --block-background-fill: transparent !important;
  --block-border-color: transparent !important;
  --block-border-width: 0 !important;
  --block-shadow: none !important;
  --block-label-background-fill: transparent !important;
  --block-label-text-color: #cdd4df !important;
  --block-label-text-weight: 600 !important;
  --block-title-text-color: #cdd4df !important;
  --body-text-color: #f5f1e8 !important;
  --body-text-color-subdued: #98a1b1 !important;
  --border-color-primary: rgba(255, 255, 255, 0.09) !important;
  --border-color-accent: rgba(255, 122, 61, 0.5) !important;
  --input-background-fill: #0c0f16 !important;
  --input-background-fill-focus: #0c0f16 !important;
  --input-border-color: rgba(255, 255, 255, 0.10) !important;
  --input-border-color-focus: rgba(255, 122, 61, 0.65) !important;
  --input-placeholder-color: #6f7889 !important;
  --color-accent: #ff7a3d !important;
  --color-accent-soft: rgba(255, 122, 61, 0.14) !important;
  --link-text-color: #ffc078 !important;
  --panel-background-fill: transparent !important;
  --checkbox-background-color: #0c0f16 !important;
}
.gradio-container {
  max-width: 1320px !important;
  margin: 0 auto !important;
  padding: 24px 22px 34px !important;
  background: transparent !important;
  color: var(--text) !important;
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Segoe UI", system-ui, sans-serif !important;
}
.gradio-container * { box-sizing: border-box; }
footer { display: none !important; }
/* 去掉 Gradio 默认块级底色/边框，由自定义卡片接管 */
.gradio-container .block {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}
.gradio-container .html-container { padding: 0 !important; margin: 0 !important; }
.gradio-container .prose { max-width: none !important; }

/* ---------- 顶部 Hero ---------- */
#hero {
  position: relative;
  overflow: hidden;
  padding: 24px 28px 22px;
  margin-bottom: 16px;
  border: 1px solid var(--line);
  border-radius: 24px;
  background:
    linear-gradient(120deg, rgba(255, 122, 61, 0.15), rgba(17, 20, 28, 0.92) 44%, rgba(65, 216, 196, 0.10));
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
}
#hero::after {
  content: "";
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(rgba(255, 255, 255, 0.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255, 255, 255, 0.035) 1px, transparent 1px);
  background-size: 36px 36px;
  -webkit-mask-image: linear-gradient(105deg, transparent 25%, #000 92%);
  mask-image: linear-gradient(105deg, transparent 25%, #000 92%);
  pointer-events: none;
}
#hero > * { position: relative; z-index: 1; }
.hero-top { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.eyebrow { font-size: 11px; font-weight: 700; letter-spacing: 0.24em; color: var(--accent-soft); }
.status-pill {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 5px 12px; border-radius: 999px;
  font-size: 12px; color: #d9fbf3;
  background: rgba(65, 216, 196, 0.10);
  border: 1px solid rgba(65, 216, 196, 0.30);
}
.status-pill i {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--teal); box-shadow: 0 0 12px var(--teal);
}
#hero h1 {
  margin: 14px 0 8px;
  font-family: "Noto Serif SC", "Source Han Serif SC", "Songti SC", "SimSun", serif;
  font-weight: 800;
  font-size: clamp(34px, 4.8vw, 58px);
  line-height: 1.08;
  letter-spacing: 0.01em;
  color: #fcf8f0;
}
#hero h1 span {
  background: linear-gradient(92deg, #ffc27a, #ff7a3d 55%, #ffd7ad);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
#hero p.sub { margin: 0 0 16px; max-width: 820px; color: #c8ced9; font-size: 15px; line-height: 1.75; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chips span {
  font-size: 12px; color: #dde3ec;
  padding: 5px 11px; border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.11);
  background: rgba(255, 255, 255, 0.045);
  white-space: nowrap;
}

/* ---------- 主区域卡片 ---------- */
.main-row { gap: 16px !important; align-items: stretch; }
.card {
  background: var(--card) !important;
  border: 1px solid var(--line) !important;
  border-radius: 22px !important;
  padding: 16px 16px 14px !important;
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.28) !important;
  gap: 12px !important;
  backdrop-filter: blur(12px);
}
.card .block, .card .form {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}
.card label > span, .card .label-wrap > span, .card span[data-testid="block-info"] {
  color: #cdd4df !important;
  font-weight: 600 !important;
}
.card .info, .card [data-testid="block-info"] { color: var(--muted) !important; }

/* 提示词输入框 */
#prompt-box textarea {
  background: #0c0f16 !important;
  color: #f8f4ec !important;
  border: 1px solid rgba(255, 255, 255, 0.10) !important;
  border-radius: 14px !important;
  padding: 14px 15px !important;
  font-size: 15px !important;
  line-height: 1.75 !important;
  min-height: 150px !important;
  caret-color: var(--accent);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03) !important;
}
#prompt-box textarea:focus {
  border-color: rgba(255, 122, 61, 0.65) !important;
  box-shadow: 0 0 0 3px rgba(255, 122, 61, 0.14) !important;
  outline: none !important;
}
#prompt-box textarea::placeholder { color: #6f7889 !important; }

/* 画幅 / 控制方式选择 */
.pill-radio { gap: 7px !important; }
.pill-radio label {
  padding: 8px 10px !important;
  margin: 0 !important;
  border-radius: 11px !important;
  border: 1px solid rgba(255, 255, 255, 0.09) !important;
  background: rgba(255, 255, 255, 0.035) !important;
  color: #d7dde7 !important;
  font-size: 13px !important;
  transition: all 0.15s ease;
}
.pill-radio label:hover { border-color: rgba(255, 122, 61, 0.45) !important; }
.pill-radio label:has(input:checked) {
  border-color: rgba(255, 122, 61, 0.80) !important;
  background: rgba(255, 122, 61, 0.12) !important;
  color: #ffe2ce !important;
}
.pill-radio input[type="radio"] { accent-color: var(--accent) !important; }

/* 自定义尺寸 */
#size-fields { gap: 10px !important; align-items: flex-end; }
#size-fields input[type="number"] { text-align: center; font-weight: 600; }
#size-hint, #size-hint p {
  margin: 0 !important;
  color: var(--muted) !important;
  font-size: 12px !important;
  line-height: 1.7 !important;
}
#size-hint b { color: #f0e8db !important; font-weight: 600; }
#size-hint .warn { color: #ffb27a !important; }

/* 参考图预览 */
#control-preview {
  background: #07090d !important;
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  border-radius: 12px !important;
  min-height: 140px !important;
}
#control-preview img { object-fit: contain !important; }
#control-preview .empty, #control-preview .wrap { color: #6f7889 !important; font-size: 12px !important; }
#control-upload { min-height: 170px !important; }

/* 高级设置 */
.card .accordion {
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  border-radius: 14px !important;
  background: rgba(255, 255, 255, 0.025) !important;
  padding: 2px 10px !important;
}
.card .accordion > .label-wrap { padding: 10px 2px !important; }
.card input[type="number"] {
  background: #0c0f16 !important;
  color: #f8f4ec !important;
  border: 1px solid rgba(255, 255, 255, 0.10) !important;
  border-radius: 10px !important;
  font-size: 14px !important;
}
.card input[type="range"] { accent-color: var(--accent) !important; }
.pill-radio .wrap, .card .gr-radio .wrap { gap: 7px !important; }

/* 主按钮 */
#generate-btn {
  flex: 3 1 0 !important;
  min-height: 52px !important;
  border: none !important;
  border-radius: 14px !important;
  background: linear-gradient(135deg, #ffa45c 0%, #ff7a3d 48%, #ff5a2a 100%) !important;
  color: #1d0c03 !important;
  font-size: 16.5px !important;
  font-weight: 800 !important;
  letter-spacing: 0.04em !important;
  box-shadow: 0 12px 32px rgba(255, 106, 46, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.35) !important;
  transition: all 0.16s ease;
}
#generate-btn:hover { filter: brightness(1.06); transform: translateY(-1px); }
#generate-btn:active { transform: translateY(0); }
#seed-btn {
  flex: 1 1 0 !important;
  min-height: 52px !important;
  border-radius: 14px !important;
  background: rgba(255, 255, 255, 0.045) !important;
  border: 1px solid rgba(255, 255, 255, 0.12) !important;
  color: #dfe5ee !important;
  font-weight: 600 !important;
  box-shadow: none !important;
}
#seed-btn:hover { border-color: rgba(255, 122, 61, 0.5) !important; color: #ffd3b3 !important; }

.hint-line, .hint-line p { color: var(--muted) !important; font-size: 12px !important; line-height: 1.65 !important; margin: 0 !important; }
.hint-line code { color: #ffc994 !important; background: rgba(255, 122, 61, 0.10) !important; padding: 1px 6px; border-radius: 5px; }

/* 右侧结果区 */
.result-panel { justify-content: flex-start; }
#result-image {
  background:
    radial-gradient(360px 260px at 50% 42%, rgba(255, 122, 61, 0.08), transparent 70%),
    #07090d !important;
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  border-radius: 16px !important;
  min-height: 560px !important;
  overflow: hidden;
  position: relative;
}
#result-image img { object-fit: contain !important; }
#result-image .empty, #result-image .wrap { color: #6f7889 !important; }
#status-line, #status-line p {
  margin: 0 !important;
  color: #d6dce6 !important;
  font-size: 13.5px !important;
  line-height: 1.65 !important;
}
#status-line {
  padding: 11px 14px !important;
  border-radius: 12px !important;
  border: 1px solid rgba(255, 255, 255, 0.075) !important;
  background: rgba(255, 255, 255, 0.032) !important;
  min-height: 44px;
}
#status-line strong { color: #ffd0ad !important; }
#status-line code { color: #9cefe1 !important; background: rgba(65, 216, 196, 0.10) !important; padding: 1px 6px; border-radius: 5px; }

/* 历史记录 */
.history-head {
  display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
  margin: 20px 4px 10px;
}
.history-head h2 {
  margin: 0; font-size: 18px; font-weight: 700; color: #f3efe6;
  font-family: "Noto Serif SC", "Songti SC", "SimSun", serif;
}
.history-head span { font-size: 12px; color: var(--muted); }
#history-gallery {
  background: var(--card) !important;
  border: 1px solid var(--line) !important;
  border-radius: 20px !important;
  padding: 12px !important;
  min-height: 120px;
}
#history-gallery .grid-wrap { background: transparent !important; height: auto !important; min-height: 0 !important; }
#history-gallery .grid-container { height: auto !important; }
#history-gallery .thumbnail-item {
  border-radius: 12px !important;
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.07) !important;
  background: #0b0e14 !important;
}
#history-gallery .caption { font-size: 11px !important; color: #c8d0dc !important; }

/* 页脚 */
.app-footer {
  margin-top: 16px; padding: 4px 6px;
  color: #7c8596; font-size: 12px; line-height: 1.7;
  display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.app-footer b { color: #b9c1ce; font-weight: 600; }

@media (max-width: 760px) {
  .gradio-container { padding: 12px 10px 24px !important; }
  #hero { padding: 18px 16px 16px; border-radius: 18px; }
  .card { border-radius: 18px !important; padding: 12px !important; }
  #result-image { min-height: 320px !important; }
}
"""


# --------------------------------------------------------------------------- 工具函数
def pick_port(preferred: int) -> int:
    """优先使用 preferred 端口；被占用时顺延查找可用端口。"""
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def build_header(engine: ZImageEngine) -> str:
    info = engine.device_info()
    gpu = info["device"].replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
    chips = [
        f"{gpu} · {info['total_vram_gb']:.0f}GB 显存",
        f"主模型 {info['gguf'].replace('z-image-turbo-', '').replace('.gguf', '')} 量化",
        "文本编码器 NF4 4bit",
        "VAE bf16",
        "6B 参数 · 8 步蒸馏",
        "自定义画幅",
    ]
    if engine.controlnet_installed():
        chips.append("ControlNet 参考图")
    chips.append("数据不出本机")
    chips_html = "".join(f"<span>{c}</span>" for c in chips)
    return f"""
<div id="hero">
  <div class="hero-top">
    <span class="eyebrow">LOCAL · TEXT TO IMAGE · CONTROLNET · 造相</span>
    <span class="status-pill"><i></i>本地模型已就绪 · 显存常驻 {info['allocated_gb']:.1f}GB</span>
  </div>
  <h1>造相 <span>Z-Image-Turbo</span></h1>
  <p class="sub">在 12GB 显存的消费级显卡上离线运行阿里通义 6B 文生图模型——原生支持中文提示词与画面文字渲染，8 步出图；画幅可自由指定，也可以上传参考图用 ControlNet 锁定结构。提示词与作品只留在本机。</p>
  <div class="chips">{chips_html}</div>
</div>
"""


def build_footer() -> str:
    return """
<div class="app-footer">
  <span><b>Z-Image-Turbo 中文工作台</b> · 基于 Tongyi-MAI/Z-Image-Turbo（Apache-2.0）与 unsloth GGUF 量化权重</span>
  <span>本地推理 · 完全离线 · 作品自动保存至 outputs/</span>
</div>
"""


def snap_side(value: float | None, fallback: int = 1024) -> int:
    """把用户输入的宽/高对齐到 16 的倍数，并限制在 512~2048。"""
    try:
        v = int(round(float(value)))
    except (TypeError, ValueError):
        v = fallback
    v = int(round(v / SIDE_STEP)) * SIDE_STEP
    return max(MIN_SIDE, min(MAX_SIDE, v))


def size_summary(width: float | None, height: float | None) -> str:
    w, h = snap_side(width), snap_side(height)
    megapixels = w * h / 1_000_000
    g = gcd(w, h)
    est = max(20, round(40 * (w * h) / 1_048_576))
    parts = [
        f"<b>{w} × {h}</b>",
        f"约 {megapixels:.2f} MP",
        f"比例 {w // g}:{h // g}",
        f"预计 {est} 秒左右",
    ]
    if w * h > PIXEL_SOFT_LIMIT:
        parts.append('<span class="warn">总像素偏高，12GB 显存可能不足，建议 1024 级像素面积</span>')
    return "<p>" + " · ".join(parts) + "</p>"


def _canny_edges(img: Image.Image) -> Image.Image:
    """提取边缘图；缺少 OpenCV 时退回简单的轮廓滤波。"""
    try:
        import cv2

        gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 1.4)
        median = float(np.median(gray))
        lower = int(max(0.0, 0.66 * median))
        upper = int(min(255.0, max(lower + 20.0, 1.33 * median)))
        return Image.fromarray(cv2.Canny(gray, lower, upper))
    except Exception:  # noqa: BLE001
        return (
            img.convert("L")
            .filter(ImageFilter.FIND_EDGES)
            .point(lambda p: 255 if p > 40 else 0)
            .convert("L")
        )


def build_control_map(image_path: str, mode: str) -> Image.Image:
    """把上传的参考图转成 ControlNet 需要的控制图。"""
    img = Image.open(image_path).convert("RGB")
    if mode == CONTROL_DIRECT:
        return img
    # 边缘图不需要高于 1536 的长边，先缩下来可以明显加快处理
    longest = max(img.size)
    if longest > 1536:
        scale = 1536 / longest
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    edges = _canny_edges(img)
    return Image.merge("RGB", (edges, edges, edges))


def build_app(engine: ZImageEngine) -> gr.Blocks:
    history = read_history(limit=5)

    def on_generate(
        prompt: str,
        width: float,
        height: float,
        steps: float,
        seed: float,
        control_path: str | None,
        control_mode: str,
        control_scale: float,
        progress=gr.Progress(track_tqdm=False),
    ):
        if not prompt or not prompt.strip():
            raise gr.Error("请先输入提示词。")
        w, h = snap_side(width), snap_side(height)
        seed_value = None if seed is None or int(seed) < 0 else int(seed)

        control_image = None
        if control_path:
            if not engine.controlnet_installed():
                raise gr.Error(
                    "未检测到 ControlNet 权重。请运行 scripts\\download_models.py --controlnet 下载（约 3.1GB）后重启。"
                )
            try:
                control_image = build_control_map(control_path, control_mode)
            except Exception as exc:  # noqa: BLE001
                raise gr.Error(f"参考图处理失败：{exc}")

        def progress_cb(frac: float, text: str) -> None:
            progress(frac, desc=text)

        try:
            result = engine.generate(
                prompt=prompt,
                width=w,
                height=h,
                steps=int(steps),
                seed=seed_value,
                progress=progress_cb,
                control_image=control_image,
                controlnet_scale=float(control_scale),
                control_type=control_mode if control_image is not None else "",
            )
        except torch.OutOfMemoryError:
            raise gr.Error(
                "显存不足：请关闭其他占用显卡的程序，或把宽高降到 1024 级像素面积（如 1024×1024、1152×896）后重试。"
            )
        except ControlNetUnavailable as exc:
            raise gr.Error(str(exc))
        except ValueError as exc:
            raise gr.Error(str(exc))
        except Exception as exc:  # noqa: BLE001
            raise gr.Error(f"生成失败：{exc}")

        status = (
            f"**生成完成** · 用时 `{result.elapsed:.1f} 秒` · 种子 `{result.seed}` · "
            f"{result.width}×{result.height} · {result.steps} 步 · 峰值显存 `{result.peak_vram_gb:.1f} GB`"
        )
        notes = []
        if (w, h) != (int(width), int(height)):
            notes.append(f"宽高已对齐到 16 的倍数：{w}×{h}")
        if control_image is not None:
            notes.append(f"参考图结构控制 · {control_mode} · 强度 {float(control_scale):.2f}")
        if notes:
            status += "\n\n" + " · ".join(f"`{n}`" for n in notes)
        return result.image_path, status, read_history(limit=5)

    def on_random_seed() -> int:
        return random.SystemRandom().randint(0, 2**31 - 1)

    def on_ratio_change(ratio: str):
        w, h = ASPECT_RATIOS.get(ratio, ASPECT_RATIOS[DEFAULT_RATIO])
        return gr.update(value=w), gr.update(value=h), size_summary(w, h)

    def on_size_change(width: float, height: float) -> str:
        return size_summary(width, height)

    def on_control_preview(image_path: str | None, mode: str):
        if not image_path:
            return None
        try:
            return build_control_map(image_path, mode)
        except Exception:  # noqa: BLE001
            return None

    if engine.controlnet_installed():
        controlnet_note = (
            f"ControlNet 权重已就绪（默认 {CONTROLNET_PRECISIONS['int4']}），首次使用会加载约 5~20 秒，之后常驻复用。"
        )
    else:
        controlnet_note = (
            "尚未下载 ControlNet 权重：运行 <code>python scripts\\download_models.py --controlnet</code>（约 3.1GB）后重启即可使用。"
        )

    with gr.Blocks(title=APP_TITLE, fill_width=True, analytics_enabled=False) as demo:
        gr.HTML(build_header(engine))

        with gr.Row(elem_classes=["main-row"]):
            # ---------------- 左：控制面板 ----------------
            with gr.Column(scale=5, min_width=380, elem_classes=["card", "control-panel"]):
                prompt = gr.Textbox(
                    label="提示词",
                    placeholder="描述你想要的画面：主体、场景、光线、材质、风格，以及画面中需要出现的文字（用引号括起来）……",
                    lines=5,
                    max_lines=10,
                    elem_id="prompt-box",
                    buttons=["copy"],
                )

                ratio = gr.Radio(
                    choices=list(ASPECT_RATIOS.keys()),
                    value=DEFAULT_RATIO,
                    label="常用画幅（点击套用下面的宽高）",
                    elem_classes=["pill-radio"],
                    elem_id="ratio-group",
                )
                with gr.Row(elem_id="size-fields"):
                    width = gr.Number(
                        value=1024,
                        precision=0,
                        minimum=MIN_SIDE,
                        maximum=MAX_SIDE,
                        step=SIDE_STEP,
                        label="宽度 (px)",
                    )
                    height = gr.Number(
                        value=1024,
                        precision=0,
                        minimum=MIN_SIDE,
                        maximum=MAX_SIDE,
                        step=SIDE_STEP,
                        label="高度 (px)",
                    )
                size_hint = gr.HTML(size_summary(1024, 1024), elem_id="size-hint")

                with gr.Accordion("参考图 · ControlNet 结构控制（可选）", open=False):
                    control_img = gr.Image(
                        label="上传参考图",
                        type="filepath",
                        sources=["upload", "clipboard"],
                        height=190,
                        elem_id="control-upload",
                        placeholder="拖入照片、线稿或深度图",
                    )
                    control_mode = gr.Radio(
                        choices=CONTROL_MODES,
                        value=DEFAULT_CONTROL_MODE,
                        label="控制方式",
                        elem_classes=["pill-radio"],
                        elem_id="control-mode",
                    )
                    control_scale = gr.Slider(
                        minimum=0.3,
                        maximum=1.0,
                        value=0.75,
                        step=0.05,
                        label="控制强度",
                        info="官方推荐 0.65~0.80：越高越贴合参考图，太低则几乎不起作用",
                    )
                    control_preview = gr.Image(
                        label="控制图预览",
                        show_label=False,
                        interactive=False,
                        height=170,
                        elem_id="control-preview",
                        container=False,
                        placeholder="实际送进 ControlNet 的控制图会显示在这里",
                    )
                    gr.HTML(
                        '<div class="hint-line"><p>上传照片后会自动提取边缘作为结构约束，生成的画面会贴合参考图构图；'
                        "若你手里已经是线稿 / 深度图，可切换到「原图直通」。</p></div>"
                    )
                    gr.HTML(f'<div class="hint-line"><p>{controlnet_note}</p></div>')

                with gr.Accordion("高级设置", open=False):
                    steps = gr.Slider(
                        minimum=6,
                        maximum=12,
                        value=9,
                        step=1,
                        label="推理步数",
                        info="官方推荐 9 步（实际 8 次 DiT 前向），不建议超过 12 步",
                    )
                    seed = gr.Number(
                        value=-1,
                        precision=0,
                        label="随机种子",
                        info="-1 表示每次随机；填入固定整数可复现同一张图",
                    )

                with gr.Row():
                    generate_btn = gr.Button("开始生成", variant="primary", elem_id="generate-btn", size="lg")
                    seed_btn = gr.Button("随机种子", variant="secondary", elem_id="seed-btn", size="lg")

                gr.HTML(
                    '<div class="hint-line"><p>Turbo 为蒸馏模型，引导系数固定为 0，无需填写负面提示词；'
                    "中文字体渲染建议在提示词中写清“画面顶部写着“xxx””。</p></div>"
                )

            # ---------------- 右：结果 ----------------
            with gr.Column(scale=7, min_width=420, elem_classes=["card", "result-panel"]):
                result_img = gr.Image(
                    value=None,
                    label="生成结果",
                    show_label=False,
                    type="filepath",
                    interactive=False,
                    height=640,
                    elem_id="result-image",
                    container=False,
                    buttons=["download", "fullscreen"],
                    placeholder="生成的图片会显示在这里",
                )
                status = gr.Markdown(
                    "在左侧写下画面描述，点击 **开始生成**。首次生成会预热显卡内核，通常比后续几张慢一些。",
                    elem_id="status-line",
                )

        gr.HTML(
            '<div class="history-head"><h2>最近作品</h2>'
            "<span>自动保存在 outputs/ 目录 · 点击缩略图可放大预览</span></div>"
        )
        gallery = gr.Gallery(
            value=history,
            columns=5,
            rows=1,
            object_fit="cover",
            allow_preview=True,
            show_label=False,
            elem_id="history-gallery",
        )
        gr.HTML(build_footer())

        # ---------------- 事件绑定 ----------------
        ratio.change(fn=on_ratio_change, inputs=ratio, outputs=[width, height, size_hint], api_name=False)
        width.change(fn=on_size_change, inputs=[width, height], outputs=size_hint, api_name=False)
        height.change(fn=on_size_change, inputs=[width, height], outputs=size_hint, api_name=False)
        control_img.change(
            fn=on_control_preview,
            inputs=[control_img, control_mode],
            outputs=control_preview,
            api_name=False,
        )
        control_mode.change(
            fn=on_control_preview,
            inputs=[control_img, control_mode],
            outputs=control_preview,
            api_name=False,
        )

        generate_btn.click(
            fn=on_generate,
            inputs=[prompt, width, height, steps, seed, control_img, control_mode, control_scale],
            outputs=[result_img, status, gallery],
            api_name="generate",
        )
        seed_btn.click(fn=on_random_seed, inputs=None, outputs=seed, api_name=False)

    demo.queue(default_concurrency_limit=1, max_size=16)
    return demo


def main() -> int:
    print("=" * 64)
    print("  Z-Image-Turbo 中文工作台 · 本地量化部署")
    print("=" * 64)
    engine = ZImageEngine()
    try:
        engine.load()
    except Exception as exc:  # noqa: BLE001
        print(f"\n[错误] 模型加载失败：{exc}\n", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    demo = build_app(engine)
    port = pick_port(DEFAULT_PORT)
    host = os.environ.get("ZIMAGE_HOST", "127.0.0.1")
    no_browser = os.environ.get("ZIMAGE_NO_BROWSER", "0") == "1" or "--no-browser" in sys.argv
    url = f"http://127.0.0.1:{port}"
    print(f"\n[就绪] 请在浏览器打开：{url}")
    if port != DEFAULT_PORT:
        print(f"[提示] 端口 {DEFAULT_PORT} 已被占用，已自动切换到 {port}")
    print("[提示] 保持本窗口打开；按 Ctrl+C 可停止服务。\n")

    demo.launch(
        server_name=host,
        server_port=port,
        inbrowser=not no_browser,
        share=False,
        show_error=True,
        quiet=False,
        theme=THEME,
        css=CSS,
        allowed_paths=[str(OUTPUT_DIR)],
        footer_links=[],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
