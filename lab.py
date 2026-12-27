"""One synthetic linear layer, shared by both runtimes."""
import argparse
import importlib.metadata as metadata
import json
import platform
import shutil
import statistics
import subprocess
import time

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None

from adapters import Torch, Ort, Unverified

BACKENDS = {"torch": Torch, "onnxruntime": Ort}
SHAPES = {"decode": (1, 512, 256), "batch": (32, 512, 256)}


def diagnose():
    info = {"os": platform.system(), "python": platform.python_version(),
            "packages": {}, "gpu": "unverified",
            "nvcc_on_path": bool(shutil.which("nvcc"))}
    for name in ("numpy", "torch", "onnx", "onnxruntime", "onnxruntime-gpu"):
        try:
            info["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info["packages"][name] = None
    try:
        line = subprocess.check_output([
            "nvidia-smi", "-i", "0",
            "--query-gpu=name,compute_cap,driver_version,memory.total,memory.free",
            "--format=csv,noheader,nounits"], text=True, timeout=5,
            stderr=subprocess.DEVNULL)
        model, cc, driver, total, free = line.strip().split(", ")
        info["gpu"] = dict(model=model, capability=cc, driver=driver,
                           total_MiB=int(total), free_MiB=int(free))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return info


def workload(shape, seed):
    m, k, n = shape
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((k, n), dtype=np.float32) / np.float32(np.sqrt(k))
    return x, w, x.astype(np.float64) @ w.astype(np.float64)


def check(y, ref):
    report = dict(shape=list(y.shape), dtype=str(y.dtype), passed=False)
    if y.shape != ref.shape or y.dtype != np.float32 or not np.isfinite(y).all():
        return report
    error = np.abs(y - ref)
    report.update(max_abs=float(error.max()), rmse=float(np.sqrt((error**2).mean())),
                  passed=bool(np.all(error <= 1e-5 + 1e-5 * np.abs(ref))))
    return report


def benchmark(run, count):
    for _ in range(5):
        run()
    samples = []
    for _ in range(count):
        start = time.perf_counter_ns()
        run()
        samples.append((time.perf_counter_ns() - start) / 1000)
    return dict(unit="us", scope="host_input_to_host_output", warmup=5,
                samples=samples, median=statistics.median(samples),
                p90=float(np.percentile(samples, 90)))


def experiment(name, device, data, repeats):
    result = dict(adapter=name, requested=device, status="unverified")
    if data is None:
        return dict(result, status="missing_dependency", module="numpy")
    x, w, ref = data
    try:
        backend = BACKENDS[name](x, w, device)
        y, evidence = backend.verify()
        result["execution"] = evidence
        result["accuracy"] = check(y, ref)
        if evidence["device"] != device:
            result["status"] = "cpu_fallback" if evidence["device"] == "cpu" else "unverified"
        elif not result["accuracy"]["passed"]:
            result["status"] = "incorrect"
        else:
            if repeats:
                result["timing"] = benchmark(backend.run, repeats)
            result["status"] = "passed"
    except ModuleNotFoundError as exc:
        result.update(status="missing_dependency", module=exc.name)
    except Unverified as exc:
        result["reason"] = str(exc)
    except Exception as exc:
        result.update(status="error", reason=type(exc).__name__,
                      hint="Check wheel versions, DLLs and available memory.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--adapter", choices=[*BACKENDS, "both"], default="both")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--case", choices=SHAPES, default="batch")
    parser.add_argument("--repeats", type=int, default=0, metavar="0..100")
    args = parser.parse_args()
    if not 0 <= args.repeats <= 100:
        parser.error("repeats must be in [0, 100]")
    report = dict(schema=1, environment=diagnose(), results=[])
    if not args.diagnose:
        shape = SHAPES[args.case]
        report.update(stage="baseline", op="MatMul", dtype="float32",
                      mkn=shape, seed=120, reference="numpy.float64")
        data = workload(shape, 120) if np is not None else None
        names = BACKENDS if args.adapter == "both" else [args.adapter]
        for name in names:
            report["results"].append(experiment(name, args.device, data, args.repeats))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(any(r["status"] != "passed" for r in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
