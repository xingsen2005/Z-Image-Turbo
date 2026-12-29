"""Z-Image-Turbo 本地推理引擎（适配 12GB 显存的量化方案）。

方案说明：
- 主模型 DiT（6B）使用 unsloth 的 GGUF Q6_K 量化权重（约 5.4GB），以 bfloat16 计算；
- 文本编码器 Qwen3-4B 使用 bitsandbytes NF4 4bit 量化（约 2.5GB），以 bfloat16 计算；
- VAE 以 bfloat16 常驻显存（约 0.34GB）。

三者合计约占 8.3GB 显存，为 1024 级分辨率出图留出约 2~3GB 激活值空间，
从而可以在 12GB 显存的 RTX 3060 上常驻运行，无需每张图反复搬运权重。

参考图（可选）：Z-Image-Turbo-Fun-Controlnet-Union 结构控制模型，按需加载，
默认 4bit NF4 量化（约 0.8GB），可以与本机主模型同时驻留。
"""

from __future__ import annotations

import gc
import json
import os
import random
import threading
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

# 关键：禁用 transformers 的 Hub Kernels 自动下载，使用 PyTorch 原生实现
# （避免联网拉取 kernels-community/rotary 等远程内核，也更适合国内离线环境）
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# 12GB 显存下 ControlNet + 主模型很吃紧，减少显存碎片可以降低 OOM 概率
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "models" / "Z-Image-Turbo"
GGUF_DIR = ROOT / "models" / "gguf"
DEFAULT_GGUF = GGUF_DIR / "z-image-turbo-Q6_K.gguf"
CONTROLNET_DIR = ROOT / "models" / "controlnet" / "Z-Image-Turbo-Fun-Controlnet-Union"
CONTROLNET_WEIGHTS = CONTROLNET_DIR / "diffusion_pytorch_model.safetensors"
OUTPUT_DIR = ROOT / "outputs"

ProgressFn = Callable[[float, str], None]

# ControlNet 精度档位：显存占用 / 画质取舍
CONTROLNET_PRECISIONS = {
    "int4": "4bit NF4（约 0.8GB，12GB 显存推荐）",
    "int8": "8bit（约 1.6GB，16GB 显存可用）",
    "bf16": "bfloat16（约 3.1GB，需要 20GB 以上显存）",
}


@dataclass
class GenerationResult:
    image_path: str
    prompt: str
    width: int
    height: int
    steps: int
    seed: int
    elapsed: float
    peak_vram_gb: float
    model: str = "Z-Image-Turbo"
    precision: str = "transformer Q6_K / text_encoder NF4 / VAE bf16"
    control_type: str = ""
    controlnet_scale: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class ControlNetUnavailable(RuntimeError):
    """ControlNet 权重缺失或加载失败。"""


class ZImageEngine:
    """加载并运行 Z-Image-Turbo 的量化推理管线。"""

    def __init__(self, gguf_path: Optional[str | Path] = None, device: str = "cuda:0"):
        self.gguf_path = Path(gguf_path or os.environ.get("ZIMAGE_GGUF") or DEFAULT_GGUF)
        self.device = torch.device(device)
        self.pipe = None
        self.pipe_cn = None
        self.loaded = False
        self.load_seconds = 0.0
        self.controlnet_precision = ""
        self._lock = threading.Lock()
        self._generation_count = 0

    # ------------------------------------------------------------------ 文件检查
    @staticmethod
    def required_files(gguf_path: Path) -> list[Path]:
        return [
            BASE_DIR / "model_index.json",
            BASE_DIR / "scheduler" / "scheduler_config.json",
            BASE_DIR / "tokenizer" / "tokenizer.json",
            BASE_DIR / "text_encoder" / "config.json",
            BASE_DIR / "text_encoder" / "model.safetensors.index.json",
            BASE_DIR / "text_encoder" / "model-00001-of-00003.safetensors",
            BASE_DIR / "text_encoder" / "model-00002-of-00003.safetensors",
            BASE_DIR / "text_encoder" / "model-00003-of-00003.safetensors",
            BASE_DIR / "transformer" / "config.json",
            BASE_DIR / "vae" / "config.json",
            BASE_DIR / "vae" / "diffusion_pytorch_model.safetensors",
            gguf_path,
        ]

    @classmethod
    def missing_files(cls, gguf_path: Optional[str | Path] = None) -> list[str]:
        gp = Path(gguf_path or os.environ.get("ZIMAGE_GGUF") or DEFAULT_GGUF)
        missing = [str(p.relative_to(ROOT)) for p in cls.required_files(gp) if not p.is_file()]
        return missing

    @staticmethod
    def controlnet_installed() -> bool:
        return CONTROLNET_WEIGHTS.is_file()

    # ------------------------------------------------------------------ 模型加载
    def load(self, log: Optional[Callable[[str], None]] = None) -> "ZImageEngine":
        def say(msg: str) -> None:
            print(msg, flush=True)
            if log:
                log(msg)

        if self.loaded:
            return self

        if not torch.cuda.is_available():
            raise RuntimeError(
                "未检测到可用的 NVIDIA CUDA 显卡。请确认已安装 NVIDIA 驱动，"
                "并使用带 CUDA 的 PyTorch（本项目的 setup.bat 会自动安装）。"
            )

        missing = [str(p.relative_to(ROOT)) for p in self.required_files(self.gguf_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "缺少模型文件：\n  - " + "\n  - ".join(missing) + "\n请先运行 scripts\\download_models.py 下载模型。"
            )

        # 延迟导入，避免仅查看帮助时也初始化 CUDA 运行时
        from diffusers import (
            AutoencoderKL,
            FlowMatchEulerDiscreteScheduler,
            GGUFQuantizationConfig,
            ZImagePipeline,
            ZImageTransformer2DModel,
        )
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        t0 = time.perf_counter()
        torch.cuda.set_device(self.device)
        total_gb = torch.cuda.get_device_properties(self.device).total_memory / 1024**3
        free_gb, _ = torch.cuda.mem_get_info(self.device)
        say(f"[加载] 设备：{torch.cuda.get_device_name(self.device)} · 显存 {total_gb:.1f}GB（当前空闲 {free_gb / 1024**3:.1f}GB）")

        # 1) 分词器与调度器（纯 CPU，极小）
        tokenizer = AutoTokenizer.from_pretrained(str(BASE_DIR / "tokenizer"))
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(BASE_DIR), subfolder="scheduler")

        # 2) VAE（bf16，约 0.34GB）
        say("[加载] VAE (bf16) ...")
        vae = AutoencoderKL.from_pretrained(
            str(BASE_DIR), subfolder="vae", dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).to(self.device)
        vae.eval()

        # 3) 主模型 DiT：GGUF 量化权重，按需反量化后以 bf16 计算
        say(f"[加载] 主模型 DiT：{self.gguf_path.name}（GGUF 量化，bf16 计算）...")
        transformer = ZImageTransformer2DModel.from_single_file(
            str(self.gguf_path),
            config=str(BASE_DIR),
            subfolder="transformer",
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        transformer.to(self.device)
        transformer.eval()
        gc.collect()
        torch.cuda.empty_cache()
        say(f"[加载] 主模型已驻留显存，当前已分配 {torch.cuda.memory_allocated(self.device) / 1024**3:.2f}GB")

        # 4) 文本编码器：4bit NF4 量化，直接放到显卡
        say("[加载] 文本编码器 Qwen3-4B（NF4 4bit，bf16 计算）...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        text_encoder = AutoModelForCausalLM.from_pretrained(
            str(BASE_DIR / "text_encoder"),
            quantization_config=bnb_config,
            dtype=torch.bfloat16,
            device_map={"": str(self.device)},
            low_cpu_mem_usage=True,
        )
        text_encoder.eval()

        # 5) 组装官方 ZImagePipeline
        self.pipe = ZImagePipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
        )
        self.pipe.set_progress_bar_config(disable=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.device)

        self.loaded = True
        self.load_seconds = time.perf_counter() - t0
        allocated = torch.cuda.memory_allocated(self.device) / 1024**3
        reserved = torch.cuda.memory_reserved(self.device) / 1024**3
        say(
            f"[加载] 完成，用时 {self.load_seconds:.1f}s · 模型常驻显存 {allocated:.2f}GB"
            f"（缓存池 {reserved:.2f}GB）"
        )
        return self

    # ------------------------------------------------------------- ControlNet 加载
    def _pick_controlnet_precision(self, precision: Optional[str] = None) -> str:
        choice = (precision or os.environ.get("ZIMAGE_CONTROLNET_PRECISION") or "auto").strip().lower()
        if choice in CONTROLNET_PRECISIONS:
            return choice
        total_gb = torch.cuda.get_device_properties(self.device).total_memory / 1024**3
        if total_gb >= 20:
            return "bf16"
        if total_gb >= 13:
            return "int8"
        return "int4"

    def load_controlnet(
        self,
        log: Optional[Callable[[str], None]] = None,
        precision: Optional[str] = None,
    ) -> bool:
        """按需加载参考图控制模型；权重缺失时返回 False。"""
        def say(msg: str) -> None:
            print(msg, flush=True)
            if log:
                log(msg)

        if self.pipe_cn is not None:
            return True
        if not CONTROLNET_WEIGHTS.is_file():
            return False
        if not self.loaded or self.pipe is None:
            raise RuntimeError("请先调用 load() 加载主模型，再加载 ControlNet。")

        from diffusers import ZImageControlNetModel, ZImageControlNetPipeline

        chosen = self._pick_controlnet_precision(precision)
        say(f"[加载] 参考图 ControlNet（{CONTROLNET_PRECISIONS[chosen]}）...")
        t0 = time.perf_counter()

        # 统一用 bf16：bnb 量化层的计算精度由 bnb_4bit_compute_dtype 决定，
        # 未量化的少量层（如 control_all_x_embedder）也要跟着 bf16，否则会 dtype 不匹配
        load_kwargs: dict = {"low_cpu_mem_usage": True, "dtype": torch.bfloat16}
        if chosen in ("int4", "int8"):
            from diffusers.quantizers.quantization_config import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=chosen == "int4",
                load_in_8bit=chosen == "int8",
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                # 只保留很小的控制条件投影层为 bf16，6 个 control 层与 2 个 refiner 层全部量化
                llm_int8_skip_modules=["control_all_x_embedder"],
            )
            load_kwargs["device_map"] = {"": str(self.device)}

        try:
            controlnet = ZImageControlNetModel.from_pretrained(str(CONTROLNET_DIR), **load_kwargs)
        except Exception as exc:  # noqa: BLE001
            raise ControlNetUnavailable(f"ControlNet 权重加载失败：{exc}") from exc

        if chosen == "bf16":
            controlnet.to(self.device)
        else:
            # 跳过量化的条件投影层保持 bf16，与主模型一致
            controlnet.control_all_x_embedder.to(dtype=torch.bfloat16)
        controlnet.eval()

        # 复用主模型的分词器 / 文本编码器 / VAE / 调度器，避免重复占用显存
        self.pipe_cn = ZImageControlNetPipeline(
            scheduler=self.pipe.scheduler,
            vae=self.pipe.vae,
            text_encoder=self.pipe.text_encoder,
            tokenizer=self.pipe.tokenizer,
            transformer=self.pipe.transformer,
            controlnet=controlnet,
        )
        self.pipe_cn.set_progress_bar_config(disable=True)
        self.controlnet_precision = chosen

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.device)
        say(
            f"[加载] ControlNet 就绪，用时 {time.perf_counter() - t0:.1f}s · "
            f"当前已分配 {torch.cuda.memory_allocated(self.device) / 1024**3:.2f}GB"
        )
        return True

    def unload_controlnet(self) -> None:
        """释放参考图控制模型（显存紧张时由引擎自动调用）。"""
        if self.pipe_cn is None:
            return
        self.pipe_cn = None
        self.controlnet_precision = ""
        gc.collect()
        torch.cuda.empty_cache()

    @property
    def controlnet_ready(self) -> bool:
        return self.pipe_cn is not None

    # ------------------------------------------------------------------ 图像生成
    def generate(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        steps: int = 9,
        seed: Optional[int] = None,
        progress: Optional[ProgressFn] = None,
        control_image: Optional[Image.Image] = None,
        controlnet_scale: float = 0.75,
        control_type: str = "",
    ) -> GenerationResult:
        if not self.loaded or self.pipe is None:
            raise RuntimeError("模型尚未加载，请先调用 load()。")
        if not prompt or not prompt.strip():
            raise ValueError("提示词不能为空。")
        if width % 16 or height % 16:
            raise ValueError("宽度和高度必须是 16 的倍数。")
        if not (512 <= width <= 2048 and 512 <= height <= 2048):
            raise ValueError("宽度和高度需在 512~2048 之间。")
        if width * height > 2048 * 2048:
            raise ValueError("总像素过大，请降低分辨率。")
        steps = int(steps)
        if not 4 <= steps <= 16:
            raise ValueError("Turbo 模型建议 6~12 步，步数需在 4~16 之间。")

        def report(frac: float, text: str) -> None:
            if progress:
                progress(max(0.0, min(1.0, frac)), text)

        use_controlnet = control_image is not None
        controlnet_scale = max(0.0, min(1.5, float(controlnet_scale)))

        with self._lock:
            if use_controlnet and self.pipe_cn is None:
                report(0.0, "正在加载参考图 ControlNet（首次约 5~20 秒）…")
                if not self.load_controlnet(log=lambda msg: report(0.0, msg)):
                    raise ControlNetUnavailable(
                        "未找到 ControlNet 权重：models\\controlnet\\Z-Image-Turbo-Fun-Controlnet-Union。\n"
                        "请运行 scripts\\download_models.py --controlnet 下载（约 3.1GB）。"
                    )
                report(0.01, "ControlNet 已加载，开始生成…")

            if use_controlnet:
                assert control_image is not None
                control_image = prepare_control_image(control_image, int(width), int(height))

            self._generation_count += 1
            used_seed = int(seed) if seed is not None and int(seed) >= 0 else random.SystemRandom().randint(0, 2**31 - 1)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            report(0.02, "正在编码中文提示词（Qwen3-4B · NF4）…")

            def on_step_end(_pipe, step_index, _timestep, callback_kwargs):
                frac = 0.10 + 0.80 * (step_index + 1) / steps
                if step_index + 1 >= steps:
                    report(0.91, "正在解码图像（VAE bf16）…")
                else:
                    suffix = " + ControlNet" if use_controlnet else ""
                    report(frac, f"正在去噪 {step_index + 1}/{steps}（Q6_K 主模型{suffix}）…")
                return {}

            last_err: Optional[BaseException] = None
            for attempt in range(3):
                pipe = self.pipe_cn if use_controlnet else self.pipe
                assert pipe is not None
                generator = torch.Generator(device=self.device).manual_seed(used_seed)
                call_kwargs: dict = {}
                if use_controlnet:
                    call_kwargs = {
                        "control_image": control_image,
                        "controlnet_conditioning_scale": controlnet_scale,
                    }
                try:
                    image = pipe(
                        prompt=prompt.strip(),
                        height=int(height),
                        width=int(width),
                        num_inference_steps=steps,
                        guidance_scale=0.0,  # Turbo 蒸馏模型：guidance 必须为 0
                        generator=generator,
                        callback_on_step_end=on_step_end,
                        **call_kwargs,
                    ).images[0]
                    last_err = None
                    break
                except torch.OutOfMemoryError as err:
                    last_err = err
                    gc.collect()
                    torch.cuda.empty_cache()
                    if attempt == 0:
                        # 第一次 OOM：开启 VAE 分块解码（降低 VAE 阶段峰值）后重试
                        report(0.05, "显存吃紧，启用 VAE 分块解码后重试…")
                        self.pipe.vae.enable_tiling()
                    elif attempt == 1 and not use_controlnet and self.pipe_cn is not None:
                        # 第二次 OOM 且本次没用参考图：先卸下 ControlNet 腾出显存
                        report(0.05, "显存吃紧，暂时卸载 ControlNet 后重试…")
                        self.unload_controlnet()
                    else:
                        continue
                    torch.cuda.reset_peak_memory_stats(self.device)
                    torch.cuda.synchronize(self.device)
                    t0 = time.perf_counter()
            if last_err is not None:
                raise torch.OutOfMemoryError(
                    "显存不足：请关闭占用显卡的程序，或降低分辨率 / 推理步数"
                    "（参考图模式可把宽高降到 1024 级像素面积）后重试。"
                ) from last_err

            torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - t0
            peak_vram_gb = torch.cuda.max_memory_allocated(self.device) / 1024**3

            # 保存到 outputs/，并把提示词与参数写入 PNG 元数据和同名 JSON
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = OUTPUT_DIR / f"zimage_{stamp}_{used_seed}.png"
            idx = 1
            while out_path.exists():
                out_path = OUTPUT_DIR / f"zimage_{stamp}_{used_seed}_{idx}.png"
                idx += 1

            meta = PngImagePlugin.PngInfo()
            meta.add_text("prompt", prompt.strip())
            meta.add_text("model", "Z-Image-Turbo")
            meta.add_text("seed", str(used_seed))
            meta.add_text("size", f"{width}x{height}")
            meta.add_text("steps", str(steps))
            if use_controlnet:
                meta.add_text("control_type", control_type)
                meta.add_text("controlnet_scale", f"{controlnet_scale:.2f}")
            image.save(out_path, format="PNG", pnginfo=meta)

            if use_controlnet and control_image is not None:
                # 同时保存实际送进 ControlNet 的控制图，便于复现
                control_image.save(out_path.with_name(f"{out_path.stem}_control.png"), format="PNG")

            result = GenerationResult(
                image_path=str(out_path),
                prompt=prompt.strip(),
                width=int(width),
                height=int(height),
                steps=steps,
                seed=used_seed,
                elapsed=elapsed,
                peak_vram_gb=peak_vram_gb,
                control_type=control_type if use_controlnet else "",
                controlnet_scale=controlnet_scale if use_controlnet else 0.0,
            )
            out_path.with_suffix(".json").write_text(
                json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            report(1.0, "生成完成")
            return result

    # ------------------------------------------------------------------ 状态信息
    def device_info(self) -> dict:
        info = {
            "cuda": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(self.device) if torch.cuda.is_available() else "CPU",
            "total_vram_gb": 0.0,
            "free_vram_gb": 0.0,
            "allocated_gb": 0.0,
            "gguf": self.gguf_path.name,
            "precision": "主模型 Q6_K · 文本编码器 NF4 · VAE bf16",
            "controlnet": (
                f"已加载（{self.controlnet_precision}）"
                if self.pipe_cn is not None
                else ("已下载，未加载" if self.controlnet_installed() else "未下载")
            ),
        }
        if torch.cuda.is_available():
            info["total_vram_gb"] = torch.cuda.get_device_properties(self.device).total_memory / 1024**3
            free_b, _ = torch.cuda.mem_get_info(self.device)
            info["free_vram_gb"] = free_b / 1024**3
            info["allocated_gb"] = torch.cuda.memory_allocated(self.device) / 1024**3
        return info


def prepare_control_image(image: Image.Image | str | Path, width: int, height: int) -> Image.Image:
    """把参考图按目标画幅居中裁剪后缩放，避免结构被拉伸变形。"""
    img = image if isinstance(image, Image.Image) else Image.open(image)
    img = img.convert("RGB")
    target_ratio = width / height
    w, h = img.size
    ratio = w / h
    if ratio > target_ratio:  # 太宽：裁掉左右
        new_w = max(1, int(round(h * target_ratio)))
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    elif ratio < target_ratio:  # 太高：裁掉上下
        new_h = max(1, int(round(w / target_ratio)))
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))
    return img.resize((int(width), int(height)), Image.LANCZOS)


def read_history(limit: int = 10) -> list[tuple[str, str]]:
    """读取 outputs/ 下最近的生成结果，返回 (图片路径, 说明) 列表。"""
    if not OUTPUT_DIR.is_dir():
        return []
    # 跳过控制图（zimage_xxx_control.png），只把成品放进历史墙
    files = [p for p in OUTPUT_DIR.glob("zimage_*.png") if not p.stem.endswith("_control")]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    items: list[tuple[str, str]] = []
    for path in files[:limit]:
        caption = ""
        sidecar = path.with_suffix(".json")
        if sidecar.is_file():
            try:
                d = json.loads(sidecar.read_text(encoding="utf-8"))
                caption = f"seed {d.get('seed', '?')} · {d.get('elapsed', 0):.0f}s"
            except Exception:
                caption = ""
        items.append((str(path), caption))
    return items


if __name__ == "__main__":
    # 简单命令行自检：python engine.py "提示词"
    import argparse

    parser = argparse.ArgumentParser(description="Z-Image-Turbo 命令行推理")
    parser.add_argument("prompt", nargs="?", default="一只橘猫趴在洒满阳光的窗台上打盹，写实摄影，细节丰富")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--control", default="", help="参考图路径（启用 ControlNet 结构控制）")
    parser.add_argument("--control-scale", type=float, default=0.75, help="ControlNet 控制强度，官方推荐 0.65~0.8")
    parser.add_argument("--controlnet-precision", default="", choices=["", *CONTROLNET_PRECISIONS])
    args = parser.parse_args()

    eng = ZImageEngine().load()
    control = None
    if args.control:
        control = Image.open(args.control).convert("RGB")
        eng.load_controlnet(precision=args.controlnet_precision or None)
    res = eng.generate(
        args.prompt,
        args.width,
        args.height,
        args.steps,
        args.seed,
        control_image=control,
        controlnet_scale=args.control_scale,
        control_type="直通" if control is not None else "",
    )
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
