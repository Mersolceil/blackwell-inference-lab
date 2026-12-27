$cache = Join-Path $PSScriptRoot '.local'
[void][IO.Directory]::CreateDirectory($cache)
$env:TEMP = $env:TMP = $env:TMPDIR = $cache
$env:CUDA_CACHE_PATH = $env:TORCH_HOME = $env:PIP_CACHE_DIR = $cache
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
