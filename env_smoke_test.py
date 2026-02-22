#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
env_smoke_test.py
A lightweight environment smoke test.

What it checks:
- Python version + executable path
- Platform info
- Import sanity for common libs
- CPU numeric compute (numpy)
- Torch basic compute + CUDA availability (if torch installed)
- HTTPS request + DNS resolution (optional; uses urllib only)
- File read/write in current directory
- Produces a deterministic SUCCESS fingerprint
"""

from __future__ import annotations

import os
import sys
import json
import time
import math
import hashlib
import platform
import traceback
from pathlib import Path
from datetime import datetime, timezone


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _try_import(name: str):
    try:
        module = __import__(name)
        return True, module, None
    except Exception as e:
        return False, None, f"{type(e).__name__}: {e}"


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _section(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main():
    started = time.time()

    # Collect results for a final fingerprint
    results = {
        "timestamp_utc": _now_utc_iso(),
        "python": {
            "version": sys.version.replace("\n", " "),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "checks": {},
    }

    _section("1) Python & Platform")
    print("Python version :", results["python"]["version"])
    print("Python exe     :", results["python"]["executable"])
    print("Platform       :", f'{results["platform"]["system"]} {results["platform"]["release"]}')
    print("Machine        :", results["platform"]["machine"])

    # -------------------------------------------------------------------------
    _section("2) Import Checks (optional libs)")
    libs_to_check = [
        "numpy",
        "pandas",
        "torch",
        "sklearn",
        "matplotlib",
        "scipy",
    ]
    import_status = {}
    for lib in libs_to_check:
        ok, mod, err = _try_import(lib)
        import_status[lib] = {"ok": ok, "error": err}
        if ok:
            ver = getattr(mod, "__version__", "unknown")
            print(f"[OK]   import {lib}  (version={ver})")
        else:
            print(f"[SKIP] import {lib}  ({err})")

    results["checks"]["imports"] = import_status

    # -------------------------------------------------------------------------
    _section("3) CPU Numeric Compute (NumPy)")
    ok_np, np, err_np = _try_import("numpy")
    if not ok_np:
        print("[FAIL] numpy not available, skipping CPU numeric test.")
        results["checks"]["numpy_compute"] = {"ok": False, "error": err_np}
    else:
        # Deterministic compute: build a small matrix and compute a checksum
        a = np.arange(1, 10001, dtype=np.float64).reshape(100, 100)
        b = np.sin(a) + np.cos(a / 3.0)
        c = a @ (b[:100, :100])
        checksum = float(np.sum(c))
        # Round to reduce tiny platform differences
        checksum_rounded = round(checksum, 6)
        print("[OK] numpy compute checksum (rounded) =", checksum_rounded)
        results["checks"]["numpy_compute"] = {"ok": True, "checksum_rounded": checksum_rounded}

    # -------------------------------------------------------------------------
    _section("4) PyTorch Basic Compute + CUDA (if available)")
    ok_torch, torch, err_torch = _try_import("torch")
    if not ok_torch:
        print("[SKIP] torch not available:", err_torch)
        results["checks"]["torch"] = {"ok": False, "error": err_torch}
    else:
        torch_info = {
            "ok": True,
            "version": getattr(torch, "__version__", "unknown"),
            "cuda_available": bool(torch.cuda.is_available()),
        }
        print("[OK] torch version         =", torch_info["version"])
        print("[OK] torch cuda available  =", torch_info["cuda_available"])

        # CPU tensor compute
        x = torch.arange(1, 10001, dtype=torch.float32).reshape(100, 100)
        y = torch.sin(x) + torch.cos(x / 3.0)
        z = x @ y
        cpu_sum = float(z.sum().item())
        torch_info["cpu_sum_rounded"] = round(cpu_sum, 4)
        print("[OK] torch CPU sum (rounded) =", torch_info["cpu_sum_rounded"])

        # Optional CUDA test
        if torch_info["cuda_available"]:
            try:
                device = torch.device("cuda:0")
                xg = x.to(device)
                yg = y.to(device)
                zg = xg @ yg
                gpu_sum = float(zg.sum().item())
                torch_info["gpu_sum_rounded"] = round(gpu_sum, 4)
                torch_info["cuda_device_name"] = torch.cuda.get_device_name(0)
                print("[OK] CUDA device            =", torch_info["cuda_device_name"])
                print("[OK] torch GPU sum (rounded) =", torch_info["gpu_sum_rounded"])
            except Exception as e:
                torch_info["cuda_test_error"] = f"{type(e).__name__}: {e}"
                print("[WARN] CUDA test failed:", torch_info["cuda_test_error"])

        results["checks"]["torch"] = torch_info

    # -------------------------------------------------------------------------
    _section("5) HTTPS & DNS (urllib only)")
    # This is optional; if your environment blocks outbound network, it will warn, not fail.
    net_ok = True
    net_detail = {}
    try:
        import socket
        import urllib.request

        host = "example.com"
        ip = socket.gethostbyname(host)
        net_detail["dns_example_com"] = ip
        print("[OK] DNS resolve example.com ->", ip)

        url = "https://example.com/"
        with urllib.request.urlopen(url, timeout=8) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            data = resp.read(64)
        net_detail["https_status"] = int(status)
        net_detail["https_first64_sha256"] = _sha256_text(data.decode("utf-8", errors="ignore"))
        print("[OK] HTTPS GET example.com status =", status)
    except Exception as e:
        net_ok = False
        net_detail["error"] = f"{type(e).__name__}: {e}"
        print("[WARN] Network check not available or blocked:", net_detail["error"])

    results["checks"]["network"] = {"ok": net_ok, **net_detail}

    # -------------------------------------------------------------------------
    _section("6) File Read/Write in CWD")
    file_ok = True
    file_detail = {}
    try:
        p = Path("env_smoke_test_output.txt")
        content = f"env_smoke_test ran at {results['timestamp_utc']}\n"
        p.write_text(content, encoding="utf-8")
        read_back = p.read_text(encoding="utf-8")
        file_detail["wrote_bytes"] = len(content.encode("utf-8"))
        file_detail["read_back_match"] = (read_back == content)
        print("[OK] wrote env_smoke_test_output.txt, read-back match =", file_detail["read_back_match"])
    except Exception as e:
        file_ok = False
        file_detail["error"] = f"{type(e).__name__}: {e}"
        print("[FAIL] File I/O test failed:", file_detail["error"])

    results["checks"]["file_io"] = {"ok": file_ok, **file_detail}

    # -------------------------------------------------------------------------
    _section("7) SUCCESS Fingerprint")
    elapsed = time.time() - started
    results["elapsed_seconds"] = round(elapsed, 3)

    # Create a stable fingerprint from key signals (avoid volatile fields like timestamp)
    fingerprint_payload = {
        "python_executable": results["python"]["executable"],
        "python_version": results["python"]["version"],
        "platform": results["platform"],
        "imports": results["checks"]["imports"],
        "numpy_compute": results["checks"].get("numpy_compute", {}),
        "torch": results["checks"].get("torch", {}),
        "network": results["checks"].get("network", {}),
        "file_io": results["checks"].get("file_io", {}),
    }
    fp_text = json.dumps(fingerprint_payload, sort_keys=True, ensure_ascii=False)
    fingerprint = hashlib.sha256(fp_text.encode("utf-8")).hexdigest()

    # Decide overall success:
    # - Must have file IO ok
    # - If numpy installed, numpy compute must be ok
    overall_ok = file_ok and (not ok_np or results["checks"]["numpy_compute"]["ok"])
    status = "SUCCESS" if overall_ok else "FAIL"

    print("STATUS      :", status)
    print("FINGERPRINT :", fingerprint)
    print("ELAPSED(s)  :", results["elapsed_seconds"])

    # Also dump a JSON report for debugging
    report_path = Path("env_smoke_test_report.json")
    results["status"] = status
    results["fingerprint"] = fingerprint
    report_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nWrote report :", str(report_path.resolve()))

    # Exit code: 0 for success, 1 for failure
    sys.exit(0 if status == "SUCCESS" else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        print("\n[UNCAUGHT ERROR]")
        traceback.print_exc()
        sys.exit(2)