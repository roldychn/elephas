# 在 NVIDIA Blackwell 上运行 Elephas

[English](blackwell.md) · [实测与复测方法](validation.md)

Agent 可以用画面描述找回之前的附件，即使当时两张图都只写了“附件”。Elephas 用同一个 NVIDIA 官方 NVFP4 模型编码画面、文字和查询。默认的 reranker 是 `Nemotron-3.5-Rerank-1B-NVFP4`。在 DGX Spark 上，两套 NVFP4 模型实测共分配 **2.62 GiB** 显存，无需 `trust_remote_code`。也可以用 BF16 reranker 在 CPU 上运行。点开命中项可以取回原图或核对原话。

| 手里的设备 | 运行路径 | 验证进度 |
| --- | --- | --- |
| DGX Spark GB10 | DGX OS，Linux Arm64，统一内存 | 双模型上 GPU，HTTP 图文检索已实测 |
| RTX Spark N1X 笔记本或小主机 | Windows 11 Arm64，统一内存 | 已按 CPython 3.12 验证原生 wheel 依赖解析，待 N1X 真机验收 |
| RTX PRO 6000 Blackwell 工作站版 | Linux x86-64，独立显存 | GPU embedding 与 CPU reranker组合已实测 |
| 其他 RTX PRO Blackwell、GeForce RTX 50、B200/GB200、B300/GB300、Jetson Thor | 按系统与架构选择 CUDA 运行时 | 可运行下述两项检查，尚无这些设备的端到端成绩 |

GB10 和 N1X 的计算能力都是 12.1。前者使用 Linux Arm64 软件栈，后者需要 Windows Arm64 安装包。统一内存还要留给系统和正在运行的应用；独显工作站应先看卡上剩余显存。[DGX Spark 规格](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) · [RTX Spark 规格](https://www.nvidia.com/en-us/products/rtx-spark/) · [NVIDIA 计算能力表](https://developer.nvidia.com/cuda/gpus)

## DGX Spark 与 Linux RTX 工作站

在源码根目录执行。以下是两台实测设备使用的 Python 和 CUDA PyTorch 组合。多卡主机可以先用 `CUDA_VISIBLE_DEVICES` 只暴露选中的一张卡。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install '.[agent,models]'
elephas doctor --check
```

如有模型盘，先把 `HF_HOME` 指向该盘。下面两个目录必须保留下载器返回的提交号（双 NVFP4 模式均无需 `trust_remote_code`）。[NVFP4 embedding 模型卡](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4) · [NVFP4 reranker 模型卡](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4) · [可选 BF16 reranker（CPU offload）](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)

```sh
export ELEPHAS_EMBED_DIR="$(hf download nvidia/Nemotron-3.5-Embed-1B-NVFP4 --revision 74be9a95780080480b909a4ee4a1d3a70a63d09f)"
export ELEPHAS_RERANK_DIR="$(hf download nvidia/Nemotron-3.5-Rerank-1B-NVFP4 --revision 0f4b9b908e6ea0ae6669e9158672f899ef9fb307)"
python examples/check_blackwell.py
```

双 NVFP4 默认全部在 GPU 上运行（GB10 实测仅占 **2.62 GiB** 分配显存 / `2.65 GiB` 预留）。如果独显正跑其他服务且希望在 CPU 上跑 reranker，可将 `ELEPHAS_RERANK_DIR` 指向可选 BF16 快照（`3beced21c39e9b7749480654af0a73fa9b343d4d`）并设置 `export ELEPHAS_RERANK_DEVICE=cpu`。

### 重复出现的文本尺寸

设置模型快照目录后，可在独立进程运行 `python -m elephas.gpu.bench_graphs --runs 50`。使用 `ELEPHAS_CUDA_GRAPHS=3` 时，编码器和重排器各自最多为三种尺寸建图。一次性查询建议保留默认值 0。只有第三次遇到相同尺寸才会建图，实测还需约 18 到 23 次回放才能抵消开销。[GB10 计时、输出核对和额外显存](benchmarks/cuda-graphs.md)。

## RTX Spark 原生 Windows

安装 NVIDIA 的 RTX Spark 驱动和 **Arm64 版 Python 3.12**，在项目目录打开 PowerShell。以下命令直接调用虚拟环境的解释器。Windows 默认用 PyTorch CUDA 算子打包激活值。[NVIDIA 原生开发说明](https://developer.nvidia.com/topics/ai/local-ai/port-apps) · [NVIDIA Windows Arm64 PyTorch 安装说明](https://forums.developer.nvidia.com/t/rtx-spark-getting-started-with-development/385976)

MCP SDK 依赖 `cryptography`。原生 Windows Arm64 的 pip 可能需要从源码构建该包。先在装有 Visual Studio C++ 工具、Rust 和 vcpkg 的 Arm64 开发终端中准备 OpenSSL 头文件和库，并将 `VCPKG_ROOT` 指向 vcpkg 安装目录。[上游 Windows 构建说明](https://cryptography.io/en/stable/installation/#building-cryptography-on-windows)

```powershell
vcpkg install openssl:arm64-windows-static-md --classic
$env:OPENSSL_DIR = Join-Path $env:VCPKG_ROOT "installed\arm64-windows-static-md"
$env:OPENSSL_STATIC = "1"
```

```powershell
python -c "import platform; print(platform.machine())"   # 应为 ARM64
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install 'torch==2.14.0+cu134' 'torchvision==0.29.0+cu134' --extra-index-url https://pypi.nvidia.com/nvtorch_oot/
& $py -m pip install '.[agent,models]'
& $py -m elephas doctor --check --json
$hf = ".\.venv\Scripts\hf.exe"
$env:ELEPHAS_EMBED_DIR = (& $hf download nvidia/Nemotron-3.5-Embed-1B-NVFP4 --revision 74be9a95780080480b909a4ee4a1d3a70a63d09f).Trim()
$env:ELEPHAS_RERANK_DIR = (& $hf download nvidia/Nemotron-3.5-Rerank-1B-NVFP4 --revision 0f4b9b908e6ea0ae6669e9158672f899ef9fb307).Trim()
& $py examples/check_blackwell.py
```

## 让 Agent 使用这台 GPU

在 Agent 的 MCP 配置中指定此虚拟环境里的 `elephas` 可执行文件，启动参数为 `["mcp", "--gpu"]`。把刚才的 `ELEPHAS_EMBED_DIR` 和 `ELEPHAS_RERANK_DIR` 传给服务进程。Windows 上可执行文件在 `.venv\Scripts\elephas.exe`。Agent 和 GPU 分处两台机器时，可让客户端通过 SSH 启动远端服务。[工作站连接 Spark 的配置](agents.zh-CN.md#agent-在工作站模型和记忆在-spark)

## 在浏览器体验示例

运行 `elephas demo --gpu` 后，在浏览器打开 `http://127.0.0.1:7341`，点 **Images**，搜 *orange flight suit*。远程使用无显示器的 Spark 时，在客户端执行 `ssh -N -L 7341:127.0.0.1:7341 user@spark-host`，再打开同一地址。使用自己的笔记库时改用 `elephas serve --gpu`。

`doctor --check` 会算一层真实的 NVFP4 投影并核对结果，不需要下载权重。源码里的 `examples/check_blackwell.py` 会另起临时服务，从浏览器同一套 HTTP 接口写入两张图和两条决定，再核对六次查询的首位命中与原图字节。其他 Blackwell 设备也可以按这两步验收。

## 两台机器上的耗时

下面是 HTTP 客户端用原图搜索同一张界面截图的耗时。每组先预热一轮，再取五次请求的中位数。每种已完成配置都通过了全部六个首位命中检查和两次原文件核对。

| 设备 | 文本重排 | Linux 默认 Triton | PyTorch 路径 |
| --- | --- | ---: | ---: |
| DGX Spark GB10 | GPU | 240.3 毫秒 | 701.9 毫秒 |
| RTX PRO 6000 Blackwell | CPU | 80.6 毫秒 | 141.7 毫秒 |

GB10 上一版使用相同输入是 235.9 毫秒。RTX PRO 上另一项推理服务占着大部分显存，旧版在相同的 2500 MiB 测试分配上限内无法启动；新版可以保留原模型并完成检索。N1X 的实际延迟须在 Windows 真机上另测。[逐次读数与模型配置](blackwell-results.json)
