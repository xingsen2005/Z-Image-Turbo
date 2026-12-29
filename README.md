# Z-Image-Turbo 本地中文工作台（12GB 显存量化部署）

在 **RTX 3060 12GB** 上离线运行阿里通义 **Z-Image-Turbo（6B）** 文生图模型：原生中文提示词、准确的中文画面文字渲染、8 步蒸馏出图，画幅可自由指定，并可用 **ControlNet 参考图**锁定构图。自带中文 WebUI 与一键启动脚本，依赖与模型全部走国内镜像源。

---

## 1. 为什么选择量化版本

| 组件 | 满血 BF16 | 本机采用 | 说明 |
| --- | --- | --- | --- |
| 主模型 DiT（6B） | 12.3GB | **unsloth GGUF Q6_K，5.02GB** | 12GB 显卡仅主模型就放不下，必须量化 |
| 文本编码器 Qwen3-4B | 8.0GB | **bitsandbytes NF4 4bit，约 2.5GB** | 以 bf16 计算，中文理解与文字渲染不受明显影响 |
| VAE | 0.34GB | **bf16，0.34GB** | 保持解码质量 |
| 模型常驻显存 | 约 20.6GB | **实测 7.71GB** | 启动后常驻，不反复搬运权重 |
| 生成峰值显存 | 远超 12GB | **实测 10.1GB** | 1024 级分辨率、9 步、batch=1 |

结论：官方标注满血版适配 16GB 显存；本机 12GB 显存（桌面占用约 1GB 后可用约 11.0GB）连 12.3GB 的 BF16 主模型都放不下，因此采用量化方案。选 **Q6_K** 而不是 Q8_0，是因为 Q8_0（7.22GB）+ NF4 文本编码器 + VAE 常驻已达约 10.1GB，生成峰值大概率超过 11GB 可用显存；Q6_K 是 12GB 卡上画质与稳定性的平衡点（Q5_K_M 可进一步省约 0.77GB 显存，见第 6 节）。

## 2. 实测环境与结果

- 硬件：AMD Ryzen 5 5600G / 15.8GB 内存 / NVIDIA GeForce RTX 3060 12GB（驱动 621.24）
- 软件：Windows / Python 3.12.10 / PyTorch 2.11.0+cu128 / diffusers 0.43.0 / transformers 5.27.1 / Gradio 6.34.0 / bitsandbytes 0.51.0 / gguf 0.19.0

| 项目 | 实测结果 |
| --- | --- |
| 模型加载 | 约 20 秒（GGUF 主模型 + NF4 文本编码器 4bit 量化加载） |
| 常驻显存 | 7.71GB（已分配）/ 7.91GB（缓存池） |
| 生成耗时 | 约 39~41 秒 / 张（9 步，1024 级像素面积） |
| 峰值显存 | 10.07~10.10GB |
| 各阶段耗时 | 提示词编码约 4 秒；8 次 DiT 前向约 3.8 秒/步（约 30 秒）；VAE 解码约 5~6 秒 |

已实测通过的画幅（均 9 步、batch=1）：

| 画幅 | 分辨率 | 耗时 | 峰值显存 |
| --- | --- | --- | --- |
| 1:1 方图 | 1024×1024 | 41.2s | 10.10GB |
| 4:3 横图 | 1152×896 | 40.9s | 10.1GB |
| 3:4 竖图 | 896×1152 | 41.1s | 10.07GB |
| 16:9 宽屏 | 1344×768 | 38.9s | 10.07GB |
| 9:16 手机壁纸 | 768×1344 | 38.6s | 10.07GB |

参考图 ControlNet 实测（Z-Image-Turbo-Fun-Controlnet-Union，4bit NF4 量化，与主模型同时常驻）：

| 项目 | 实测结果 |
| --- | --- |
| 加载 | 约 4 秒首次加载（3.1GB 权重，加载时现场 4bit 量化），之后复用 |
| 常驻显存 | 8.47GB（主模型 7.71GB + ControlNet 约 0.76GB） |
| 生成耗时 | 1024×1024 约 58 秒（首次，含 4bit 内核预热）；1200×800 约 44 秒 |
| 峰值显存 | 10.8~11.0GB（12GB 卡属于贴边运行；OOM 时会自动开启 VAE 分块解码，仍不足则临时卸载 ControlNet 重试） |

质量抽查：提示词“新中式茶饮品牌海报……顶部写着‘桂香入秋’，下方小字‘限定上市’”生成的竖版海报中，两处中文均正确清晰渲染；写实人像、橘猫插画、产品概念图均正常。示例作品保存在 `outputs/`。

> 速度说明：本部署使用 diffusers 原生 GGUF 路径，未启用需要联网下载的第三方 CUDA kernels，也不依赖 flash-attn，因此每步都要按需反量化权重；在 RTX 3060 上约 40 秒/张属于正常水平，换来的是国内网络可完全离线复现、无需编译扩展。

## 3. 目录结构

```text
Z-Image-Turbo/
├─ start.bat                 # 一键启动（双击即可；首次会自动装环境、下模型）
├─ app.py                    # 中文 WebUI（Gradio 6）
├─ engine.py                 # 量化推理引擎（也可命令行单独出图）
├─ requirements.txt          # 固定版本的 Python 依赖
├─ scripts/
│  ├─ setup.bat              # 创建 .venv 并通过国内镜像安装依赖
│  └─ download_models.py     # 从魔搭下载官方组件与 GGUF 主模型（断点续传）
├─ models/
│  ├─ Z-Image-Turbo/         # 官方组件：tokenizer / text_encoder / vae / scheduler / 配置
│  ├─ gguf/
│  │  └─ z-image-turbo-Q6_K.gguf
│  └─ controlnet/
│     └─ Z-Image-Turbo-Fun-Controlnet-Union/   # 参考图结构控制权重（约 3.1GB）
├─ outputs/                  # 生成的 PNG 与同名 JSON 参数文件（自动保存）
├─ logs/                     # 运行日志（可选）
└─ .venv/                    # 已安装好的 Python 3.12 虚拟环境
```

## 4. 启动与使用

### 一键启动

双击根目录的 **`start.bat`**。脚本会依次检查：

1. `.venv` 是否存在且依赖完整，否则调用 `scripts\setup.bat` 自动安装；
2. 模型文件是否齐全，否则调用 `scripts\download_models.py` 自动下载；
3. 启动 `app.py`，加载模型后自动打开浏览器 `http://127.0.0.1:7860`。

当前工作目录中环境与模型均已就绪，双击后约 20 秒即可进入界面。启动窗口需保持打开，按 `Ctrl+C` 停止服务。

WebUI 功能：

- 中文提示词输入
- **画幅自由指定**：5 个常用画幅一键套用（1:1 / 4:3 / 3:4 / 16:9 / 9:16），也可以直接填任意宽高（16 的倍数，512~2048），面板实时显示像素面积、比例与预计耗时
- **参考图（ControlNet）**：上传照片自动提取 Canny 边缘，或直接上传线稿 / 深度图走「原图直通」，控制强度 0.3~1.0 可调（官方推荐 0.65~0.80）；可实时预览送进模型的控制图
- 高级设置：推理步数 6~12（默认 9，对应 8 次 DiT 前向）、随机种子（-1 随机，固定整数可复现）
- 生成进度、耗时、实际种子、峰值显存实时显示
- 作品自动保存到 `outputs/`（PNG 内含提示词/种子元数据，并写入同名 JSON；参考图模式会额外保存 `*_control.png` 控制图），页面底部展示最近 5 张
- 结果图支持下载与全屏查看

### 命令行直接出图

```bat
.venv\Scripts\python.exe engine.py "一只橘猫趴在洒满阳光的窗台上打盹，写实摄影" --width 1024 --height 1024 --steps 9 --seed 42
```

## 5. 从零安装（换机器或重装时）

`start.bat` 已自动完成以下步骤，也可以手动执行：

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv\Scripts\python.exe -m pip install "torch @ https://mirrors.nju.edu.cn/pytorch/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl" -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv\Scripts\python.exe scripts\download_models.py
.venv\Scripts\python.exe app.py
```

国内镜像使用情况：

| 用途 | 镜像源 |
| --- | --- |
| PyTorch 2.11.0+cu128（Windows / Python 3.12） | 南京大学镜像 `https://mirrors.nju.edu.cn/pytorch/whl/cu128/`（实测约 25MB/s；阿里云镜像同版本实测仅约 3MB/s，故选用南大） |
| diffusers / transformers / gradio / bitsandbytes / gguf 等 | 清华 TUNA `https://pypi.tuna.tsinghua.edu.cn/simple` |
| 官方模型组件（约 8.2GB）与 GGUF 主模型（约 5.0GB） | 魔搭社区 `Tongyi-MAI/Z-Image-Turbo`、`unsloth/Z-Image-Turbo-GGUF`（直链约 9~12MB/s，支持断点续传） |
| 备用 Hugging Face 端点 | 启动脚本预设 `HF_ENDPOINT=https://hf-mirror.com` |

> 说明：官方仓库中的 12.3GB BF16 主模型 **不会下载**，下载脚本会自动跳过。模型合计约 16.5GB（含 3.1GB 的 ControlNet 参考图权重）；加上 `.venv`（含 CUDA 版 PyTorch）后磁盘占用约 23GB。首次启动整体耗时取决于下载速度（约 20~30 分钟）。只想先跑文生图、不需要参考图时，可用 `python scripts\download_models.py --no-controlnet` 跳过这 3.1GB。

环境变量：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `ZIMAGE_PORT` | `7860` | WebUI 端口；被占用时自动顺延查找 |
| `ZIMAGE_HOST` | `127.0.0.1` | 监听地址；设为 `0.0.0.0` 可供局域网访问 |
| `ZIMAGE_GGUF` | 空 | 指定其他 GGUF 主模型文件路径（如 Q5_K_M） |
| `ZIMAGE_CONTROLNET_PRECISION` | 空（自动） | 参考图模型精度：`int4` / `int8` / `bf16`；留空时按显存自动选择 |
| `ZIMAGE_NO_BROWSER` | `0` | 设为 `1` 时不自动打开浏览器 |
| `USE_HUB_KERNELS` | `NO` | 由代码强制关闭，避免 transformers 联网拉取远程 kernels |

## 6. 切换到其他量化档位

```bat
.venv\Scripts\python.exe scripts\download_models.py --gguf Q5_K_M
set ZIMAGE_GGUF=%CD%\models\gguf\z-image-turbo-Q5_K_M.gguf
start.bat
```

| 档位 | 文件大小 | 适用情况 |
| --- | --- | --- |
| Q5_K_M | 4.62GB（4,619,474,496 字节） | 想给显存留更多余量、能接受少量细节损失 |
| **Q6_K（默认）** | 5.02GB（5,387,973,696 字节） | 12GB 显存推荐，常驻 7.7GB、峰值约 10.1GB |
| Q8_0 | 7.22GB（7,224,707,136 字节） | 接近无损，但需 16GB 级显存；12GB 卡常驻已约 10.1GB，不建议 |

## 7. 常见问题

- **为什么 Turbo 没有负面提示词 / CFG 滑块？** Turbo 是蒸馏模型，`guidance_scale` 必须为 0，负面提示词不会生效；提示词把想要的元素写清楚即可，画面文字用引号括起来（如 `写着“桂香入秋”`）。
- **步数可以调高吗？** 推荐 6~12，默认 9；调高只会显著变慢，并不会持续提升质量。提示词过长会被截断到 512 token（含对话模板）。
- **参考图（ControlNet）怎么用？** 展开「参考图 · ControlNet 结构控制」，上传照片后点击生成即可：默认自动提取 Canny 边缘作为骨架，画面会贴合参考图的构图与线条；如果手里已经是线稿 / 深度图，把控制方式切到「原图直通」。参考图会按目标画幅居中裁剪后缩放，避免结构被拉伸。
- **控制强度调多少？** 官方推荐 0.65~0.80。调高更贴参考图但画面更僵硬，调低则模型更自由；超过 0.9 容易出现线条感。
- **用参考图会不会爆显存？** ControlNet 默认以 4bit NF4 加载（约 0.8GB），可与 Q6_K 主模型共存；首次使用需要加载约 5~20 秒（之后常驻复用）。若确实 OOM，先降低宽高（1024 级像素面积），代码会自动开启 VAE 分块解码，必要时还会临时卸载 ControlNet 后重试。
- **提示 `未找到 ControlNet 权重`？** 运行 `python scripts\download_models.py --controlnet` 补下约 3.1GB 权重后重启即可（走 HF 镜像，支持断点续传）。
- **首次生成更慢？** 首次会预热 CUDA 内核，之后每张约 39~41 秒。
- **显存不足（OOM）怎么办？** 关闭浏览器硬件加速、游戏、其他 AI 程序后重试；代码会自动开启 VAE 分块解码重试，若仍不足且当前没在用参考图，还会临时卸载 ControlNet 再试。仍不行时把宽高降到 1024 级像素面积，或改用 Q5_K_M。
- **端口 7860 被占用？** 自动顺延到 7861~7879，控制台会打印实际地址。
- **下载中断？** 重新运行 `scripts\download_models.py` 或再次双击 `start.bat`；GGUF 会从 `.part` 文件断点续传，魔搭组件会跳过已完成文件。
- **出现 `Kernel repository 'kernels-community/rotary' ...` 报错？** 说明启动时没有带上 `USE_HUB_KERNELS=NO`；`engine.py` / `app.py` 已内置该设置，请通过 `start.bat` 或 `python app.py` 启动。
- **启动脚本提示找不到 Python 3.12？** 需安装 64 位 Python 3.12（`py -3.12 --version` 可用）；项目使用其对应的 CUDA 12.8 PyTorch 轮子。
- **是否会上传提示词或图片？** 不会。推理完全在本机完成；Gradio 仅监听 `127.0.0.1`，并关闭了统计。

## 8. 来源与许可

- 官方模型：`https://www.modelscope.cn/models/Tongyi-MAI/Z-Image-Turbo`（Hugging Face: `Tongyi-MAI/Z-Image-Turbo`），Apache-2.0
- 量化权重：`https://www.modelscope.cn/models/unsloth/Z-Image-Turbo-GGUF`（Hugging Face: `unsloth/Z-Image-Turbo-GGUF`）
- 推理框架：diffusers `ZImagePipeline`（0.43.0）、transformers、bitsandbytes、Gradio
