# Blackwell Inference Lab

Check where PyTorch and ONNX Runtime (ORT) execute one FP32 matrix
multiplication and how closely each output matches a NumPy FP64 reference.
All inputs are synthetic. The two cases use (M, K, N) = (1, 512, 256)
for `decode` and (32, 512, 256) for `batch`. Neither runs a full model.

## Reproduce on Windows

Tested with 64-bit Python 3.12.14 on Windows, one GeForce RTX 5060 Laptop
GPU (SM120, 8151 MiB) and driver 616.56. The CUDA build of Torch supplies
libraries used by ORT. The installation downloads several GB.

From the repository root in PowerShell, use a Python 3.12 interpreter.
Run setup once in a fresh environment.

```powershell
. .\env.ps1
python -m venv .venv
& $python -m pip install --only-binary=:all: -r requirements-win.txt -c constraints-win.txt
& $python -m pip check
```

For subsequent runs, the first line selects the local interpreter, sets
process-local caches and limits CPU library threads to one.

```powershell
. .\env.ps1
& $python -m unittest -v
& $python lab.py --diagnose
foreach ($device in 'cuda','cpu') {
    foreach ($case in 'decode','batch') {
        & $python lab.py --device $device --case $case --repeats 20
        if ($LASTEXITCODE) { throw "Check the JSON status for $device $case" }
    }
}
```

Use `--adapter torch` or `--adapter onnxruntime` to isolate one runtime.
The default runs both in sequence on CPU without timing. In PowerShell,
append `| Set-Content -Encoding utf8 .local/run.json` to a single invocation
to save its stdout. Keep stderr and raw traces private.

## CPU-only tests

In a separate Python 3.12 environment, run `python -m pip install numpy==2.3.5`
and `python -m unittest -v`. These tests require neither runtime nor a GPU.
macOS hardware has not been tested.

For the separate Windows [CPU decode](results/cpu-decode.json) and
[CPU batch](results/cpu-batch.json) examples, run
`python -m pip install -r requirements-cpu.txt` in its own environment.
Run `python lab.py --adapter onnxruntime --device cpu --case decode --repeats 20`
and repeat with `--case batch`. Keep CPU and GPU ORT packages in separate environments.

## Windows measurements

Torch 2.9.1+cu128 (CUDA build 12.8, cuDNN 91002), ORT GPU 1.23.2,
ONNX 1.19.1 and NumPy 2.3.5. Both CUDA cases returned Torch tensors on
`cuda:0` and recorded `CUDAExecutionProvider` for the ORT MatMul node.
TF32 was disabled. CPU controls used the same wheels.

| Case | Torch median / p90 (µs) | ORT median / p90 (µs) | Max absolute error (Torch / ORT) |
| --- | ---: | ---: | ---: |
| [CUDA decode](results/cuda-decode-both.json) | 332.80 / 464.11 | 154.95 / 186.67 | 3.114e-7 / 3.114e-7 |
| [CUDA batch](results/cuda-batch-both.json) | 239.80 / 360.72 | 148.90 / 158.95 | 8.848e-7 / 8.848e-7 |
| [CPU decode](results/cpu-decode-both.json) | 17.25 / 21.66 | 14.25 / 14.55 | 1.199e-6 / 6.223e-7 |
| [CPU batch](results/cpu-batch-both.json) | 90.40 / 91.62 | 83.35 / 84.30 | 1.477e-6 / 1.098e-6 |

Each row is one run, Torch first, with five warmups and 20 synchronous
wall-clock samples per backend. Each call starts with both inputs in host
memory and ends with a host array. Transfers, including weights, and Python
overhead can dominate. Laptop clocks were uncontrolled. These numbers
measure host latency only. They do not establish kernel speed or model throughput.

In the [CPU-only environment](results/cpu-only-cuda-request.json), Torch
was missing and ORT had no CUDA provider. With the GPU wheel installed
[before Torch](results/ort-before-torch.json), a missing cuBLAS Lt DLL
caused actual CPU fallback. Importing CUDA-enabled Torch before creating
the ORT session resolved the dependency locally. Neither failure was timed.

## JSON schema 1

Each invocation prints one object. `environment` records package versions
and an optional GPU probe. Diagnostics have an empty `results` array.
Experiments add `stage`, `op`, `dtype`, `mkn`, `seed` and `reference`.
Seed 120 generates standard normal FP32 operands X and W with W scaled
by 1/√K. The reference multiplies the same operands after conversion to FP64.

- Each result has `adapter`, `requested` and `status`. Exit 1 means at least
  one result was `missing_dependency`, `unverified`, `cpu_fallback`,
  `incorrect` or `error`. Check `module`, `reason` or `execution` when present.
- `execution` records the Torch output device before copying or the ORT
  provider from a single profiled MatMul event. Profiling ends before timing.
- `accuracy` checks shape, finite FP32 output and elementwise error
  ≤ 1e-5 + 1e-5 × |reference|. Valid arrays include `max_abs` and `rmse`.
- Only `passed` results with 1–100 requested repeats include `timing`,
  with scope, unit, warmup count, raw samples, median and p90.

## Contributing

Keep changes focused. Include a synthetic reproducer, the command, package
versions, observed placement and a CPU-testable regression where possible.
Review JSON for private data before sharing. Compare identical shapes,
dtypes and timing scopes. Check existing upstream reports before attributing a failure.

## Development and license

AI assistance was used to write and review the code, run tests and
summarize measurements. The linked JSON files contain results from local
Windows runs with synthetic inputs.

Original project code is licensed under the [MIT License](LICENSE).
[External dependencies](DEPENDENCIES.md) retain their own licenses.
No runtime binaries or wheels are distributed here.
