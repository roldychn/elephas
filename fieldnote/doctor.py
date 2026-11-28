"""Identify the active runtime and exercise the same FP4 layer as the encoder."""

import csv
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version


def driver_inventory():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        dict(zip(("name", "compute_capability", "driver"), fields, strict=True))
        for fields in csv.reader(result.stdout.splitlines(), skipinitialspace=True)
        if len(fields) == 3
    ]


def check_kernel():
    import torch

    from .gpu.nvfp4_ops import NVFP4Linear

    # A packed identity matrix checks nibble order, sign, scale layout and row padding.
    # Every 16-element block contains a 6 so its expected activation scale is one.
    width = 128
    packed = torch.zeros(width, width // 2, dtype=torch.uint8)
    for i in range(width):
        packed[i, i // 2] = 0x20 if i % 2 else 0x02
    scales = torch.ones(width, width // 16).to(torch.float8_e4m3fn)
    unit = torch.ones(1)
    layer = NVFP4Linear(packed, scales, unit, unit)
    levels = torch.tensor(
        [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0],
        device="cuda:0",
        dtype=torch.bfloat16,
    )
    rows = torch.stack([levels.roll(i).repeat(width // 16) for i in range(19)])
    with torch.inference_mode():
        result = layer(rows)
    if not torch.equal(result, rows):
        raise RuntimeError("packed FP4 identity projection returned incorrect values")


def report(check):
    info = {
        "host": f"{platform.system()} {platform.machine()}",
        "driver_devices": driver_inventory(),
        "packages": {},
        "kernel": "untested",
    }
    for package in ("torch", "torchvision", "triton", "transformers"):
        try:
            info["packages"][package] = version(package)
        except PackageNotFoundError:
            info["packages"][package] = None
    if check:
        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch cannot access CUDA")
            info["device"] = torch.cuda.get_device_name(0)
            info["cuda_runtime"] = torch.version.cuda
            from .gpu.nvfp4_ops import packer_name

            info["packer"] = packer_name()
            check_kernel()
            info["kernel"] = "passed"
        except Exception as exc:
            info.update(kernel="failed", error=f"{type(exc).__name__}: {exc}")
    return info


def doctor(check, as_json):
    info = report(check)
    if as_json:
        print(json.dumps(info, indent=2))
    else:
        print(info["host"])
        for gpu in info["driver_devices"]:
            print(
                f"{gpu['name']}  ·  SM {gpu['compute_capability']}  ·  driver {gpu['driver']}"
            )
        print("  ".join(f"{p} {v or 'missing'}" for p, v in info["packages"].items()))
        if "device" in info:
            print(f"cuda:0  {info['device']}  ·  CUDA {info['cuda_runtime']}")
        print(f"NVFP4 kernel  {info['kernel']}  {info.get('packer', '')}".rstrip())
        if "error" in info:
            print(info["error"])
    if info["kernel"] == "failed":
        raise SystemExit(1)
