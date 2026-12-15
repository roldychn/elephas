# Run Elephas on NVIDIA Blackwell

[简体中文](blackwell.zh-CN.md) · [Retrieval checks and measurements](validation.md)

An agent can retrieve a previously shared photo by describing its contents, even when two attachments have the same caption. Elephas reads the pixels using NVIDIA's 2048-dimensional Nemotron encoder. The same encoder indexes notes and handles image queries. A paired official 1B NVFP4+MXFP8 model (`Nemotron-3.5-Rerank-1B-NVFP4`) reranks text candidates on Blackwell (~2.62 GiB combined GPU allocation, with zero `trust_remote_code`); the BF16 checkpoint remains supported for optional CPU reranking. Opening a result returns the original quote or file.

## Choose your machine

| Device | Platform | Elephas verification |
| --- | --- | --- |
| DGX Spark, GB10 (SM 12.1) | DGX OS / Linux Arm64, unified memory | Text, scene and image search through the HTTP server, with both models on GPU |
| RTX Spark, N1X (SM 12.1) | Windows 11 Arm64, unified memory, laptops and compact desktops | CPython 3.12 Arm64 wheel resolution verified. Physical N1X run pending |
| RTX PRO 6000 Blackwell Workstation Edition (SM 12.0) | Linux x86-64, dedicated VRAM | HTTP retrieval with GPU encoding and CPU reranking on a shared card |
| Other RTX PRO Blackwell and GeForce RTX 50 series (SM 12.0) | Match your OS and CPU architecture | Candidate devices. Run the kernel and retrieval checks |
| B200 / GB200 (SM 10.0), B300 / GB300 (SM 10.3), Jetson Thor T5000 / T4000 (SM 11.0) | Server or embedded Linux, vendor runtime | Candidate devices. Use a compatible GPU image or JetPack environment |

DGX Spark and RTX Spark share a compute capability. Each needs wheels built for its operating system and CPU architecture. Dedicated cards have their own VRAM budget. On unified-memory systems the OS and other applications share the pool. [NVIDIA DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) · [NVIDIA RTX Spark](https://www.nvidia.com/en-us/products/rtx-spark/) · [NVIDIA CUDA device table](https://developer.nvidia.com/cuda/gpus)

## DGX Spark and Linux workstations

From the source checkout, create an isolated environment. These versions match the two Linux test machines. The upstream CUDA 13.0 index contains CPython 3.12 wheels for Linux aarch64 and x86-64. Start with a compatible NVIDIA driver. On a shared or multi-GPU server, set `CUDA_VISIBLE_DEVICES` before starting Elephas to expose just the intended device. Elephas runs a single GPU per process. [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/#v2110)

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install '.[agent,models]'
elephas doctor --check
```

Review the two official NVFP4 model cards before downloading (neither requires `trust_remote_code` in Dual-NVFP4 mode). Set `HF_HOME` to a directory on your model volume if desired. Keep the revision directory names returned by the downloader. [NVFP4 embedding model](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-NVFP4) · [NVFP4 reranker](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-NVFP4) · [Optional BF16 reranker (CPU fallback)](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)

```sh
export ELEPHAS_EMBED_DIR="$(hf download nvidia/Nemotron-3.5-Embed-1B-NVFP4 --revision 74be9a95780080480b909a4ee4a1d3a70a63d09f)"
export ELEPHAS_RERANK_DIR="$(hf download nvidia/Nemotron-3.5-Rerank-1B-NVFP4 --revision 0f4b9b908e6ea0ae6669e9158672f899ef9fb307)"
python examples/check_blackwell.py
```

### Repeated text shapes

For a dedicated process, run `python -m elephas.gpu.bench_graphs --runs 50` after setting the snapshot directories. `ELEPHAS_CUDA_GRAPHS=3` enables up to three exact shapes per tower. Leave the default of zero for one-off queries. [GB10 timings, input checks and capture cost](benchmarks/cuda-graphs.md).

## RTX Spark on Windows 11 Arm64

Use native **Arm64 Python 3.12**, the NVIDIA driver for RTX Spark and CUDA-compatible Windows Arm64 wheels. NVIDIA's Windows repository has the CPython 3.12 torch and torchvision builds used in this recipe. The Windows model extra selects safetensors 0.8.0, which publishes a native Arm64 wheel. Start in PowerShell in the checkout. The explicit interpreter paths work with the default PowerShell script execution policy. [NVIDIA porting guide](https://developer.nvidia.com/topics/ai/local-ai/port-apps) · [NVIDIA Windows Arm64 PyTorch setup](https://forums.developer.nvidia.com/t/rtx-spark-getting-started-with-development/385976)

The MCP SDK depends on `cryptography`. Native Windows Arm64 pip may build it from source. In an Arm64 developer shell with Visual Studio C++ tools, Rust and vcpkg, prepare the OpenSSL headers and libraries before installing the agent extra. Set `VCPKG_ROOT` to your vcpkg installation. [Upstream Windows build instructions](https://cryptography.io/en/stable/installation/#building-cryptography-on-windows)

```powershell
vcpkg install openssl:arm64-windows-static-md --classic
$env:OPENSSL_DIR = Join-Path $env:VCPKG_ROOT "installed\arm64-windows-static-md"
$env:OPENSSL_STATIC = "1"
```

```powershell
python -c "import platform; print(platform.machine())"   # ARM64
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install 'torch==2.14.0+cu134' 'torchvision==0.29.0+cu134' --extra-index-url https://pypi.nvidia.com/nvtorch_oot/
& $py -m pip install '.[agent,models]'
& $py -m elephas doctor --check --json
```

A passing probe means this process ran the encoder's packed FP4 projection and returned the expected values. Continue with both checkpoints to exercise the vision processor, tokenizer, ranking and file recovery.

```powershell
$hf = ".\.venv\Scripts\hf.exe"
$env:ELEPHAS_EMBED_DIR = (& $hf download nvidia/Nemotron-3.5-Embed-1B-NVFP4 --revision 74be9a95780080480b909a4ee4a1d3a70a63d09f).Trim()
$env:ELEPHAS_RERANK_DIR = (& $hf download nvidia/Nemotron-3.5-Rerank-1B-NVFP4 --revision 0f4b9b908e6ea0ae6669e9158672f899ef9fb307).Trim()
& $py examples/check_blackwell.py
```

## Connect an agent to this GPU

Configure the MCP client to launch the `elephas` executable in the prepared environment with `["mcp", "--gpu"]`. Pass the two checkpoint environment variables to that process. On Windows the executable is `.venv\Scripts\elephas.exe`. When the agent runs on another machine, use the SSH launcher. [Workstation-to-Spark MCP configuration](agents.md#workstation-agent-with-a-gpu-server-on-spark)

## Inspect a sample notebook

Run `elephas demo --gpu`, open `http://127.0.0.1:7341`, select **Images** and search for *orange flight suit*. For a headless Spark, run `ssh -N -L 7341:127.0.0.1:7341 user@spark-host` from your client, then open the same address. Use matching ports if you change 7341. To keep your own notes use `elephas serve --gpu`. Run `elephas index` to precompute missing vectors in your personal notebook.

## Runtime choices

- **Shared VRAM & CPU rerank fallback.** Dual-NVFP4 runs both models on GPU in **2.62 GiB** allocated VRAM (`2.65 GiB` reserved) on GB10. If a shared workstation card needs even less GPU memory, point `ELEPHAS_RERANK_DIR` at the optional BF16 snapshot (`nvidia/Nemotron-3.5-Rerank-1B-BF16 --revision 3beced21c39e9b7749480654af0a73fa9b343d4d`) and set `ELEPHAS_RERANK_DEVICE=cpu` (PowerShell: `$env:ELEPHAS_RERANK_DEVICE = "cpu"`) so text reranking runs in host RAM while GPU embedding continues.
- **Packed FP4.** Linux uses the fused Triton activation packer when available. Windows defaults to CUDA tensor operations in PyTorch. Both feed the same packed NVIDIA weights to block-scaled `torch.nn.functional.scaled_mm`. To test a specific implementation, set `ELEPHAS_NVFP4_PACKER` to `torch` or `triton`. A failing kernel check reports an error and exits with status 1. `elephas doctor --json` alone lists the driver inventory and package versions.
- **Other Blackwell systems.** Use the PyTorch and torchvision builds for your driver, OS and architecture. On Jetson use the release appropriate to your JetPack stack. Run the same two checks before reporting a working configuration. The retrieval check needs the source checkout for its second image and uses a temporary notebook. [NVIDIA PyTorch for Jetson](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)
