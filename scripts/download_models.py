"""下载 Z-Image-Turbo 运行所需的模型文件。

默认下载（12GB 显存方案）：
  1. Tongyi-MAI/Z-Image-Turbo 官方仓库中的 分词器、文本编码器、VAE、调度器、配置（跳过 12.3GB 的 BF16 主模型）；
  2. unsloth/Z-Image-Turbo-GGUF 的 Q6_K 量化主模型（约 5.4GB）；
  3. Z-Image-Turbo-Fun-Controlnet-Union 参考图控制模型（约 3.1GB，走 HF 镜像，支持断点续传）。

用法：
  python scripts/download_models.py                  # 默认 Q6_K + ControlNet
  python scripts/download_models.py --controlnet     # 只补下 ControlNet
  python scripts/download_models.py --no-controlnet  # 不下载参考图模型
  python scripts/download_models.py --gguf Q8_0      # 显存更充裕时可尝试 Q8_0
  python scripts/download_models.py --gguf Q5_K_M    # 显存非常紧张时的备选
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "models" / "Z-Image-Turbo"
GGUF_DIR = ROOT / "models" / "gguf"
CONTROLNET_DIR = ROOT / "models" / "controlnet" / "Z-Image-Turbo-Fun-Controlnet-Union"

BASE_REPO = "Tongyi-MAI/Z-Image-Turbo"
GGUF_REPO = "unsloth/Z-Image-Turbo-GGUF"
CONTROLNET_REPO = "hlky/Z-Image-Turbo-Fun-Controlnet-Union"
GGUF_FILES = {
    "Q5_K_M": "z-image-turbo-Q5_K_M.gguf",
    "Q6_K": "z-image-turbo-Q6_K.gguf",
    "Q8_0": "z-image-turbo-Q8_0.gguf",
}
# 魔搭直链不返回 Content-Length，这里登记官方文件的精确字节数用于校验与续传判断
GGUF_SIZES = {
    "z-image-turbo-Q5_K_M.gguf": 4619474496,
    "z-image-turbo-Q6_K.gguf": 5387973696,
    "z-image-turbo-Q8_0.gguf": 7224707136,
}
GGUF_URL = "https://www.modelscope.cn/models/{repo}/resolve/master/{filename}"

# ControlNet 走 Hugging Face 镜像（魔搭暂无官方仓库），start.bat 已设置 HF_ENDPOINT
HF_ENDPOINT = (os.environ.get("HF_ENDPOINT") or "https://hf-mirror.com").rstrip("/")
CONTROLNET_FILES = {
    "config.json": 477,
    "diffusion_pytorch_model.safetensors": 3101572440,
}
CONTROLNET_URL = HF_ENDPOINT + "/{repo}/resolve/main/{filename}"

REQUIRED_BASE = [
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
]


def human(n: float) -> str:
    return f"{n / 1024**3:.2f} GB"


def download_base() -> None:
    missing = [p for p in REQUIRED_BASE if not p.is_file()]
    if not missing:
        print(f"[模型] 官方组件已齐全：{BASE_DIR}")
        return

    print(f"[模型] 从魔搭下载官方组件（分词器 / Qwen3-4B 文本编码器 / VAE / 配置）到 {BASE_DIR} ...")
    print("[模型] 将跳过 12.3GB 的 BF16 主模型，主模型改用下方 GGUF 量化版本。")
    from modelscope.hub.snapshot_download import snapshot_download

    snapshot_download(
        BASE_REPO,
        local_dir=str(BASE_DIR),
        ignore_patterns=["assets/*", "transformer/*.safetensors", "README.md", ".gitattributes", "configuration.json"],
        max_workers=4,
    )
    still_missing = [str(p.relative_to(ROOT)) for p in REQUIRED_BASE if not p.is_file()]
    if still_missing:
        raise RuntimeError("官方组件下载不完整，缺少：\n  - " + "\n  - ".join(still_missing))


def download_gguf(quant: str, force: bool = False) -> Path:
    import requests

    filename = GGUF_FILES[quant]
    dest = GGUF_DIR / filename
    part = dest.with_name(dest.name + ".part")
    url = GGUF_URL.format(repo=GGUF_REPO, filename=filename)
    GGUF_DIR.mkdir(parents=True, exist_ok=True)

    # 优先使用登记大小；拿不到时再尝试 HEAD（魔搭直链通常不返回 Content-Length）
    total = GGUF_SIZES.get(filename, 0)
    if not total:
        try:
            head = requests.head(url, allow_redirects=True, timeout=30)
            head.raise_for_status()
            total = int(head.headers.get("Content-Length") or 0)
        except Exception as exc:  # noqa: BLE001
            print(f"[模型] 警告：获取文件大小失败（{exc}），将直接尝试下载。")

    if dest.is_file() and not force and (total == 0 or dest.stat().st_size == total):
        print(f"[模型] GGUF 主模型已存在：{dest}（{human(dest.stat().st_size)}）")
        return dest

    if force and dest.exists():
        dest.unlink()

    print(f"[模型] 从魔搭下载 GGUF 主模型：{filename}（{human(total) if total else '大小未知'}）")
    print(f"[模型] 地址：{url}")

    last_err: Exception | None = None
    for attempt in range(1, 13):
        try:
            pos = part.stat().st_size if part.exists() else 0
            if total and pos >= total:
                break
            if total and pos > total:
                part.unlink()
                pos = 0

            headers = {"Range": f"bytes={pos}-"} if pos else {}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as resp:
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code}")
                mode = "ab" if (pos and resp.status_code == 206) else "wb"
                if mode == "wb":
                    pos = 0
                with open(part, mode) as fh:
                    last_print = 0.0
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        pos += len(chunk)
                        now = time.time()
                        if now - last_print >= 1.0 or (total and pos >= total):
                            last_print = now
                            pct = f"{pos / total * 100:5.1f}%" if total else f"{human(pos)}"
                            print(f"\r[模型] {filename}: {pct}  {human(pos)} / {human(total) if total else '?'}", end="", flush=True)
            print()
            if total and part.stat().st_size != total:
                raise RuntimeError(f"下载未完成：{part.stat().st_size} / {total}")
            os.replace(part, dest)
            print(f"[模型] GGUF 主模型下载完成：{dest}（{human(dest.stat().st_size)}）")
            return dest
        except KeyboardInterrupt:
            print("\n[模型] 已中断，已下载部分保留在 .part 文件中，下次运行会自动续传。")
            raise
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"\n[模型] 第 {attempt} 次下载中断：{exc}；3 秒后断点续传 ...")
            time.sleep(3)

    raise RuntimeError(f"GGUF 主模型下载失败：{last_err}")


def download_file(url: str, dest: Path, total: int = 0, label: str = "") -> Path:
    """带断点续传的下载（用于 ControlNet 权重等 HF 镜像文件）。"""
    import requests

    label = label or dest.name
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file() and (total == 0 or dest.stat().st_size == total):
        print(f"[模型] {label} 已存在：{dest}（{human(dest.stat().st_size)}）")
        return dest

    if total:
        print(f"[模型] 下载 {label}（{human(total)}） ...")
    else:
        print(f"[模型] 下载 {label} ...")
    print(f"[模型] 地址：{url}")

    last_err: Exception | None = None
    for attempt in range(1, 13):
        try:
            pos = part.stat().st_size if part.exists() else 0
            if total and pos >= total:
                break
            if total and pos > total:
                part.unlink()
                pos = 0

            headers = {"Range": f"bytes={pos}-"} if pos else {}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as resp:
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code}")
                mode = "ab" if (pos and resp.status_code == 206) else "wb"
                if mode == "wb":
                    pos = 0
                with open(part, mode) as fh:
                    last_print = 0.0
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        pos += len(chunk)
                        now = time.time()
                        if now - last_print >= 1.0 or (total and pos >= total):
                            last_print = now
                            pct = f"{pos / total * 100:5.1f}%" if total else human(pos)
                            print(f"\r[模型] {label}: {pct}  {human(pos)} / {human(total) if total else '?'}", end="", flush=True)
            print()
            if total and part.stat().st_size != total:
                raise RuntimeError(f"下载未完成：{part.stat().st_size} / {total}")
            os.replace(part, dest)
            print(f"[模型] {label} 下载完成：{dest}（{human(dest.stat().st_size)}）")
            return dest
        except KeyboardInterrupt:
            print("\n[模型] 已中断，已下载部分保留在 .part 文件中，下次运行会自动续传。")
            raise
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"\n[模型] 第 {attempt} 次下载中断：{exc}；3 秒后断点续传 ...")
            time.sleep(3)

    raise RuntimeError(f"{label} 下载失败：{last_err}")


def download_controlnet(force: bool = False) -> None:
    missing = [
        name for name, size in CONTROLNET_FILES.items()
        if force or not (CONTROLNET_DIR / name).is_file() or (CONTROLNET_DIR / name).stat().st_size != size
    ]
    if not missing:
        print(f"[模型] 参考图 ControlNet 已齐全：{CONTROLNET_DIR}")
        return

    print(f"[模型] 从 Hugging Face 镜像下载 ControlNet 结构控制模型到 {CONTROLNET_DIR} ...")
    for name in missing:
        dest = CONTROLNET_DIR / name
        if force:
            dest.unlink(missing_ok=True)
        download_file(
            CONTROLNET_URL.format(repo=CONTROLNET_REPO, filename=name),
            dest,
            total=CONTROLNET_FILES[name],
            label=f"ControlNet/{name}",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 Z-Image-Turbo 本地模型（魔搭社区源）")
    parser.add_argument("--gguf", choices=sorted(GGUF_FILES), default=os.environ.get("ZIMAGE_GGUF_QUANT", "Q6_K"),
                        help="GGUF 量化档位：Q5_K_M / Q6_K（默认）/ Q8_0")
    parser.add_argument("--force-gguf", action="store_true", help="忽略已存在的 GGUF 文件并重新下载")
    parser.add_argument("--controlnet", action="store_true", help="只下载参考图 ControlNet（约 3.1GB）")
    parser.add_argument("--no-controlnet", action="store_true", help="跳过参考图 ControlNet 下载")
    args = parser.parse_args()

    try:
        if args.controlnet:
            download_controlnet()
            print("[模型] 全部就绪。")
            return 0
        download_base()
        path = download_gguf(args.gguf, force=args.force_gguf)
        if not args.no_controlnet:
            download_controlnet()
    except Exception as exc:  # noqa: BLE001
        print(f"[模型] 下载失败：{exc}", file=sys.stderr)
        return 1

    if args.gguf != "Q6_K":
        print(f"[提示] 已下载 {path.name}。启动前请设置环境变量 ZIMAGE_GGUF={path}，或在 engine.py 中把 DEFAULT_GGUF 改为该文件。")
    print("[模型] 全部就绪。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
