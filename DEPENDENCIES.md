# External dependencies

The project license, once selected, applies only to original project code.
Dependencies retain their own licenses. This repository contains no wheels,
CUDA libraries, vendored runtime sources, weights or model files.

## Direct packages

| Package | Source and license |
| --- | --- |
| PyTorch 2.9.1+cu128 | [Official wheel index](https://download.pytorch.org/whl/cu128/torch/) · [BSD-3-Clause and third-party notices](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE) |
| NumPy 2.3.5 | [PyPI](https://pypi.org/project/numpy/2.3.5/) · [BSD-3-Clause and bundled components](https://github.com/numpy/numpy/blob/v2.3.5/LICENSE.txt) |
| ONNX 1.19.1 | [PyPI](https://pypi.org/project/onnx/1.19.1/) · [Apache-2.0](https://github.com/onnx/onnx/blob/v1.19.1/LICENSE) |
| ONNX Runtime GPU 1.23.2 | [PyPI](https://pypi.org/project/onnxruntime-gpu/1.23.2/) · [MIT](https://github.com/microsoft/onnxruntime/blob/v1.23.2/LICENSE) |

[Windows requirements](requirements-win.txt) pin four CPython 3.12 x64
wheels by URL and SHA-256. The separate [CPU examples](requirements-cpu.txt)
used cached PyPI packages [NumPy 2.5.5](https://pypi.org/project/numpy/2.5.5/)
(BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0),
[ONNX 1.24.0](https://pypi.org/project/onnx/1.24.0/) (Apache-2.0) and
[ORT 1.32.0](https://pypi.org/project/onnxruntime/1.32.0/) (MIT).
The CPU file specifies versions only.

## Windows environment

Top-level license summaries for [additional installed packages](constraints-win.txt)
come from the tested distributions' metadata and license files.

- MIT — coloredlogs, filelock, humanfriendly, setuptools
- BSD-3-Clause — fsspec, Jinja2, MarkupSafe, mpmath, networkx, protobuf, pyreadline3, sympy
- Apache-2.0 — flatbuffers, ml_dtypes (also ships Eigen notices)
- Apache-2.0 OR BSD-2-Clause — packaging
- PSF-2.0 — typing_extensions

These summaries do not replace package-specific notices. Check the installed
distribution for bundled components. NVIDIA software has separate terms for
[CUDA](https://docs.nvidia.com/cuda/eula/index.html) and
[cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html).

Implementation references include the ORT [CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
and [profiling guide](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html)
and PyTorch [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).
