# Restructure TORCH_CHECK + #ifdef USE_ROCM so MSVC preprocessor accepts it
$ErrorActionPreference = "Stop"
$root = if ($env:GITHUB_WORKSPACE) { $env:GITHUB_WORKSPACE } else { Get-Location }
$f = Join-Path $root "aten/src/ATen/native/sparse/cuda/cuSPARSELtOps.cpp"
if (-not (Test-Path $f)) { throw "missing $f" }

$c = Get-Content -Raw -Path $f
$pattern = '(?s)TORCH_CHECK\(\s*false\s*,\s*#ifdef USE_ROCM\s*("[^"]*")\s*\)\s*;\s*#else\s*("[^"]*")\s*\)\s*;\s*#endif'
$nl = [Environment]::NewLine
$rep = '#ifdef USE_ROCM' + $nl +
       '          TORCH_CHECK(false, $1);' + $nl +
       '#else' + $nl +
       '          TORCH_CHECK(false, $2);' + $nl +
       '#endif'
$c2 = [regex]::Replace($c, $pattern, $rep)
if ($c2 -eq $c) {
  Write-Host "ERROR: pattern not found — lines 360-380:"
  $lines = Get-Content $f
  for ($i = 359; $i -lt [Math]::Min(380, $lines.Count); $i++) {
    Write-Host ("{0,4}|{1}" -f ($i + 1), $lines[$i])
  }
  throw "cuSPARSELtOps MSVC patch did not match"
}
Set-Content -Path $f -Value $c2 -NoNewline
Write-Host "Patched $f successfully"
Select-String -Path $f -Pattern "Unsupported out_dtype" -Context 3,3

3. py316cuda12/nvcc_msvc_pack_pragma.h

Create this on the branch (minimal stub if you already have a fuller one):
c

/* Forced include for nvcc + MSVC pack pragma issues */
#pragma once

(Put your real pack-pragma content here if you already drafted it.)
4. Full workflow
yaml

# Branch: py316cuda12
# Python 3.16.0a2 + CUDA (see NVIDIA_* knobs) + cuDNN + MKL + cuSPARSELt + cuDSS
# + MKLDNN + FBGEMM | Target: GTX 1070 (sm_61) | Runner: windows-2022

name: windows-py316-cu129

on:
  workflow_dispatch:

concurrency:
  group: windows-py316-cu129-${{ github.ref }}
  cancel-in-progress: true

env:
  MAXLOG: "0"

  # ========== CUDA version knobs (change these together) ==========
  # NVIDIA_CUDA_VER  → package suffixes (nvcc_12.9), toolkit folder v12.9, root name
  # NVIDIA_CUDA_FULL → network installer version in the URL
  # NVIDIA_CUDA_ROOT → install/cache path on the runner (keep in sync with VER)
  NVIDIA_CUDA_VER: "12.9"
  NVIDIA_CUDA_FULL: "12.9.2"
  NVIDIA_CUDA_ROOT: "C:\\cuda-12.9"
  NVIDIA_CUDA_CACHE_KEY: "cuda-win-12.9.2-C-cuda-12.9-v1"
  # Installer URL is built as:
  #   .../cuda/${NVIDIA_CUDA_FULL}/network_installers/cuda_${NVIDIA_CUDA_FULL}_windows_x86_64_network.exe
  # ================================================================

  PYTHON_VERSION: "3.16.0a2"
  PYTHON_ZIP_URL: "https://www.python.org/ftp/python/3.16.0/python-3.16.0a2-amd64.zip"
  PYTHON_HOME: "C:\\Python316"
  NUMPY_WHEEL: "py316cuda12/numpy-2.2.6-cp316-cp316-win_amd64.whl"
  BRANCH_REF: "py316cuda12"

  CUDNN_ROOT: "C:\\cudnn"
  CUDNN_ZIP_URL: "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-9.11.1.4_cuda12-archive.zip"
  CUSPARSELT_ZIP_URL: "https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/windows-x86_64/libcusparse_lt-windows-x86_64-0.6.2.3-archive.zip"
  CUDSS_ZIP_URL: "https://developer.download.nvidia.com/compute/cudss/redist/libcudss/windows-x86_64/libcudss-windows-x86_64-0.7.1.4_cuda12-archive.zip"
  MKL_7Z_URL: "https://s3.amazonaws.com/ossci-windows/mkl_2020.2.254.7z"

  TORCH_CUDA_ARCH_LIST: "6.1"
  CUTLASS_NVCC_ARCHS: "61"
  USE_CUDA: "1"
  USE_CUDNN: "1"
  USE_CUSPARSELT: "1"
  USE_CUDSS: "1"
  USE_CUFILE: "0"
  USE_NCCL: "0"
  USE_DISTRIBUTED: "0"
  USE_MKLDNN: "1"
  USE_NNPACK: "0"
  USE_QNNPACK: "0"
  USE_FBGEMM: "1"
  USE_KINETO: "0"
  USE_ITT: "0"
  BUILD_TEST: "0"
  CMAKE_GENERATOR: "Ninja"
  DISTUTILS_USE_SDK: "1"
  SRC_CACHE_KEY: "pytorch-src-submods-927218d1-v1"

jobs:
  build:
    name: wheel-only-win-py316-cu129
    runs-on: windows-2022
    defaults:
      run:
        shell: pwsh

    steps:
      - name: Enable long paths / git settings
        run: |
          New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
            -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force | Out-Null
          git config --global core.longpaths true
          git config --global core.symlinks true
          git config --global core.fsmonitor false

      - name: Checkout py316cuda12 branch (no submodules)
        uses: actions/checkout@v4
        with:
          ref: ${{ env.BRANCH_REF }}
          submodules: false
          fetch-depth: 1
          filter: blob:none
          show-progress: false

      - name: Restore source submodule cache
        id: cache-src
        uses: actions/cache/restore@v4
        with:
          path: |
            third_party
            android/libs/fbjni
          key: ${{ env.SRC_CACHE_KEY }}

      - name: Init ALL submodules (cache miss)
        if: steps.cache-src.outputs.cache-hit != 'true'
        run: |
          git submodule sync --recursive
          git submodule update --init --force --depth=1 --recursive

      - name: Save source submodule cache
        if: steps.cache-src.outputs.cache-hit != 'true'
        uses: actions/cache/save@v4
        with:
          path: |
            third_party
            android/libs/fbjni
          key: ${{ steps.cache-src.outputs.cache-primary-key }}

      - name: Patch CUTLASS atomics
        run: pwsh -File py316cuda12/patch_cutlass_atomic.ps1

      - name: Patch cuSPARSELtOps for MSVC
        run: pwsh -File py316cuda12/patch_cusparseltops_msvc.ps1

      - name: Install Ninja + 7zip
        run: choco install ninja 7zip -y --no-progress

      - name: Restore Python cache
        id: cache-python
        uses: actions/cache/restore@v4
        with:
          path: C:\Python316
          key: python-win-amd64-3.16.0a2-deps-v10-localnumpy

      - name: Install Python 3.16.0a2 + build deps
        if: steps.cache-python.outputs.cache-hit != 'true'
        run: |
          $dest = "C:\Python316"
          New-Item -ItemType Directory -Force -Path $dest | Out-Null
          $zip = Join-Path $env:RUNNER_TEMP "python316.zip"
          Invoke-WebRequest -Uri $env:PYTHON_ZIP_URL -OutFile $zip
          Expand-Archive -Path $zip -DestinationPath $dest -Force
          if (-not (Test-Path "$dest\python.exe")) { throw "python.exe missing under $dest" }
          & "$dest\python.exe" -m ensurepip --upgrade
          & "$dest\python.exe" -m pip install -U pip setuptools wheel build ninja `
            "scikit-build-core>=1.1.1" "packaging>=24.2" `
            pyyaml "typing-extensions>=4.15.0" `
            "sympy>=1.13.3" requests filelock jinja2 `
            "networkx==3.7" "fsspec==2026.9.0"

      - name: Install ONLY local numpy wheel
        run: |
          $py = "C:\Python316\python.exe"
          $whl = Join-Path $env:GITHUB_WORKSPACE $env:NUMPY_WHEEL
          if (-not (Test-Path $whl)) { throw "numpy wheel not found: $whl" }
          & $py -m pip uninstall -y numpy 2>$null
          & $py -m pip install --force-reinstall --no-deps $whl
          if ($LASTEXITCODE -ne 0) { throw "local numpy install failed: $LASTEXITCODE" }
          & $py -c "import numpy as np; print('numpy', np.__version__); print(np.__file__)"

      - name: Save Python cache
        if: steps.cache-python.outputs.cache-hit != 'true'
        uses: actions/cache/save@v4
        with:
          path: C:\Python316
          key: ${{ steps.cache-python.outputs.cache-primary-key }}

      - name: PATH — Python + system CMake; strip pip cmake
        run: |
          C:\Python316\python.exe -m pip uninstall -y cmake 2>$null
          Remove-Item -Force -ErrorAction SilentlyContinue `
            C:\Python316\Scripts\cmake.exe,
            C:\Python316\Scripts\cpack.exe,
            C:\Python316\Scripts\ctest.exe
          "C:\Python316" | Out-File $env:GITHUB_PATH -Append -Encoding utf8
          "C:\Python316\Scripts" | Out-File $env:GITHUB_PATH -Append -Encoding utf8
          "C:\Program Files\CMake\bin" | Out-File $env:GITHUB_PATH -Append -Encoding utf8

      - name: Restore MKL cache
        id: cache-mkl
        uses: actions/cache/restore@v4
        with:
          path: C:\mkl
          key: mkl-win-2020.2.254-v1

      - name: Install MKL
        if: steps.cache-mkl.outputs.cache-hit != 'true'
        run: |
          $7z = Join-Path $env:RUNNER_TEMP "mkl.7z"
          curl.exe -L --retry 3 -k -o $7z $env:MKL_7Z_URL
          if (Test-Path C:\mkl) { Remove-Item -Recurse -Force C:\mkl }
          New-Item -ItemType Directory -Force -Path C:\mkl | Out-Null
          & "C:\Program Files\7-Zip\7z.exe" x -aoa $7z "-oC:\mkl"
          if (-not (Test-Path "C:\mkl\include")) {
            $top = Get-ChildItem C:\mkl -Directory | Select-Object -First 1
            if ($top) {
              Get-ChildItem $top.FullName | Move-Item -Destination C:\mkl -Force
              Remove-Item $top.FullName -Recurse -Force -ErrorAction SilentlyContinue
            }
          }

      - name: Save MKL cache
        if: steps.cache-mkl.outputs.cache-hit != 'true'
        uses: actions/cache/save@v4
        with:
          path: C:\mkl
          key: ${{ steps.cache-mkl.outputs.cache-primary-key }}

      - name: Export MKL env
        run: |
          "CMAKE_INCLUDE_PATH=C:\mkl\include" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          "MKLROOT=C:\mkl" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          "BLAS=MKL" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          "LIB=C:\mkl\lib;$env:LIB" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          "C:\mkl\lib" | Out-File $env:GITHUB_PATH -Append -Encoding utf8

      - name: Restore CUDA cache
        id: cache-cuda
        uses: actions/cache/restore@v4
        with:
          path: ${{ env.NVIDIA_CUDA_ROOT }}
          key: ${{ env.NVIDIA_CUDA_CACHE_KEY }}

      - name: Install CUDA → NVIDIA_CUDA_ROOT
        if: steps.cache-cuda.outputs.cache-hit != 'true'
        run: |
          $ver  = $env:NVIDIA_CUDA_VER
          $full = $env:NVIDIA_CUDA_FULL
          $dst  = $env:NVIDIA_CUDA_ROOT
          $url  = "https://developer.download.nvidia.com/compute/cuda/$full/network_installers/cuda_${full}_windows_x86_64_network.exe"
          $installer = Join-Path $env:RUNNER_TEMP "cuda_network.exe"
          Write-Host "Downloading $url"
          curl.exe -L --retry 3 --retry-all-errors -o $installer $url
          if (-not (Test-Path $installer)) { throw "CUDA installer download failed" }

          $packages = @(
            "nvcc_$ver", "cudart_$ver",
            "cublas_$ver", "cublas_dev_$ver",
            "cufft_$ver", "cufft_dev_$ver",
            "curand_$ver", "curand_dev_$ver",
            "cusolver_$ver", "cusolver_dev_$ver",
            "cusparse_$ver", "cusparse_dev_$ver",
            "npp_$ver", "npp_dev_$ver",
            "nvjpeg_$ver", "nvjpeg_dev_$ver",
            "nvrtc_$ver", "nvrtc_dev_$ver",
            "nvml_dev_$ver", "thrust_$ver",
            "cuda_profiler_api_$ver", "cupti_$ver", "nvtx_$ver",
            "nvjitlink_$ver", "nvfatbin_$ver",
            "cuobjdump_$ver", "cuxxfilt_$ver", "nvdisasm_$ver", "nvprune_$ver",
            "nvprof_$ver", "opencl_$ver", "sanitizer_$ver"
          ) -join " "

          $p = Start-Process -FilePath $installer -ArgumentList "-s $packages" -Wait -PassThru -NoNewWindow
          Write-Host "Installer exit: $($p.ExitCode)"
          if ($p.ExitCode -ne 0) { throw "CUDA silent install failed with exit $($p.ExitCode)" }

          $src = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v$ver"
          if (-not (Test-Path "$src\bin\nvcc.exe")) { throw "nvcc missing under $src" }
          if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
          New-Item -ItemType Directory -Force -Path $dst | Out-Null
          cmd /c "robocopy `"$src`" `"$dst`" /E /NFL /NDL /NJH /NJS /nc /ns /np"
          if ($LASTEXITCODE -ge 8) { throw "robocopy failed: $LASTEXITCODE" }
          $global:LASTEXITCODE = 0

      - name: Save CUDA cache
        if: steps.cache-cuda.outputs.cache-hit != 'true'
        uses: actions/cache/save@v4
        with:
          path: ${{ env.NVIDIA_CUDA_ROOT }}
          key: ${{ steps.cache-cuda.outputs.cache-primary-key }}

      - name: Export CUDA env
        run: |
          $cudaRoot = $env:NVIDIA_CUDA_ROOT
          "CUDA_PATH=$cudaRoot" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          "CUDA_HOME=$cudaRoot" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          "CUDA_TOOLKIT_ROOT_DIR=$cudaRoot" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          (Join-Path $cudaRoot "bin") | Out-File $env:GITHUB_PATH -Append -Encoding utf8

      - name: Restore cuDNN cache
        id: cache-cudnn
        uses: actions/cache/restore@v4
        with:
          path: C:\cudnn
          key: cudnn-windows-9.11.1.4-cuda12-v1

      - name: Install cuDNN 9.11.1
        if: steps.cache-cudnn.outputs.cache-hit != 'true'
        run: |
          $zip = Join-Path $env:RUNNER_TEMP "cudnn.zip"
          curl.exe -L --retry 3 --retry-all-errors -o $zip $env:CUDNN_ZIP_URL
          if (Test-Path C:\cudnn) { Remove-Item -Recurse -Force C:\cudnn }
          New-Item -ItemType Directory -Force -Path C:\cudnn | Out-Null
          tar -xf $zip -C C:\cudnn
          $top = Get-ChildItem C:\cudnn -Directory | Select-Object -First 1
          if ($top -and -not (Test-Path "C:\cudnn\include")) {
            Get-ChildItem $top.FullName | Move-Item -Destination C:\cudnn -Force
            Remove-Item $top.FullName -Recurse -Force
          }
          if (-not (Test-Path "C:\cudnn\include\cudnn.h")) { throw "cudnn.h not found" }

      - name: Save cuDNN cache
        if: steps.cache-cudnn.outputs.cache-hit != 'true'
        uses: actions/cache/save@v4
        with:
          path: C:\cudnn
          key: ${{ steps.cache-cudnn.outputs.cache-primary-key }}

      - name: Export cuDNN env
        run: |
          "CUDNN_ROOT=C:\cudnn" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          "CUDNN_INCLUDE_DIR=C:\cudnn\include" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          $lib = @("C:\cudnn\lib\x64\cudnn.lib","C:\cudnn\lib\cudnn.lib") |
            Where-Object { Test-Path $_ } | Select-Object -First 1
          if (-not $lib) { throw "cudnn.lib not found" }
          "CUDNN_LIBRARY=$lib" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          if (Test-Path "C:\cudnn\bin") { "C:\cudnn\bin" | Out-File $env:GITHUB_PATH -Append -Encoding utf8 }

      - name: Restore cuSPARSELt cache
        id: cache-cusparselt
        uses: actions/cache/restore@v4
        with:
          path: C:\cusparselt
          key: cusparselt-win-0.6.2.3-v1

      - name: Install cuSPARSELt
        if: steps.cache-cusparselt.outputs.cache-hit != 'true'
        run: |
          $zip = Join-Path $env:RUNNER_TEMP "cusparselt.zip"
          curl.exe -L --retry 3 --retry-all-errors -o $zip $env:CUSPARSELT_ZIP_URL
          if (Test-Path C:\cusparselt) { Remove-Item -Recurse -Force C:\cusparselt }
          New-Item -ItemType Directory -Force -Path C:\cusparselt | Out-Null
          tar -xf $zip -C C:\cusparselt
          $top = Get-ChildItem C:\cusparselt -Directory | Select-Object -First 1
          if ($top -and -not (Test-Path "C:\cusparselt\include")) {
            Get-ChildItem $top.FullName | Move-Item -Destination C:\cusparselt -Force
            Remove-Item $top.FullName -Recurse -Force
          }
          if (-not (Test-Path "C:\cusparselt\include\cusparseLt.h")) { throw "cusparseLt.h not found" }

      - name: Save cuSPARSELt cache
        if: steps.cache-cusparselt.outputs.cache-hit != 'true'
        uses: actions/cache/save@v4
        with:
          path: C:\cusparselt
          key: ${{ steps.cache-cusparselt.outputs.cache-primary-key }}

      - name: Export cuSPARSELt env
        run: |
          "CUSPARSELT_ROOT=C:\cusparselt" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          "CUSPARSELT_INCLUDE_PATH=C:\cusparselt\include" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          $lib = @(
            "C:\cusparselt\lib\cusparseLt.lib",
            "C:\cusparselt\lib\x64\cusparseLt.lib"
          ) | Where-Object { Test-Path $_ } | Select-Object -First 1
          if (-not $lib) { throw "cusparseLt.lib not found" }
          "CUSPARSELT_LIBRARY_PATH=$lib" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          if (Test-Path "C:\cusparselt\bin") { "C:\cusparselt\bin" | Out-File $env:GITHUB_PATH -Append -Encoding utf8 }

      - name: Restore cuDSS cache
        id: cache-cudss
        uses: actions/cache/restore@v4
        with:
          path: C:\cudss
          key: cudss-win-0.7.1.4-cuda12-v1

      - name: Install cuDSS
        if: steps.cache-cudss.outputs.cache-hit != 'true'
        run: |
          $zip = Join-Path $env:RUNNER_TEMP "cudss.zip"
          curl.exe -L --retry 3 --retry-all-errors -o $zip $env:CUDSS_ZIP_URL
          if (Test-Path C:\cudss) { Remove-Item -Recurse -Force C:\cudss }
          New-Item -ItemType Directory -Force -Path C:\cudss | Out-Null
          tar -xf $zip -C C:\cudss
          $top = Get-ChildItem C:\cudss -Directory | Select-Object -First 1
          if ($top -and -not (Test-Path "C:\cudss\include")) {
            Get-ChildItem $top.FullName | Move-Item -Destination C:\cudss -Force
            Remove-Item $top.FullName -Recurse -Force
          }

      - name: Save cuDSS cache
        if: steps.cache-cudss.outputs.cache-hit != 'true'
        uses: actions/cache/save@v4
        with:
          path: C:\cudss
          key: ${{ steps.cache-cudss.outputs.cache-primary-key }}

      - name: Export cuDSS env
        run: |
          "CUDSS_ROOT=C:\cudss" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          $inc = @("C:\cudss\include","C:\cudss\include\cudss") |
            Where-Object { Test-Path $_ } | Select-Object -First 1
          if ($inc) { "CUDSS_INCLUDE_PATH=$inc" | Out-File $env:GITHUB_ENV -Append -Encoding utf8 }
          $lib = @(
            "C:\cudss\lib\cudss.lib",
            "C:\cudss\lib\x64\cudss.lib"
          ) | Where-Object { Test-Path $_ } | Select-Object -First 1
          if (-not $lib) {
            $lib = Get-ChildItem C:\cudss -Recurse -Filter "cudss.lib" -EA SilentlyContinue |
              Select-Object -First 1 -ExpandProperty FullName
          }
          if (-not $lib) {
            $lib = Get-ChildItem C:\cudss -Recurse -Filter "cudss*.lib" -EA SilentlyContinue |
              Where-Object { $_.Name -notmatch 'mtlayer' } |
              Select-Object -First 1 -ExpandProperty FullName
          }
          if (-not $lib) { throw "cudss.lib not found" }
          "CUDSS_LIBRARY_PATH=$lib" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
          $bin = Get-ChildItem C:\cudss -Recurse -Directory -Filter bin -EA SilentlyContinue |
            Select-Object -First 1 -ExpandProperty FullName
          if ($bin) { $bin | Out-File $env:GITHUB_PATH -Append -Encoding utf8 }

      - name: Show toolchain
        run: |
          Write-Host "NVIDIA_CUDA_VER=$env:NVIDIA_CUDA_VER FULL=$env:NVIDIA_CUDA_FULL ROOT=$env:NVIDIA_CUDA_ROOT"
          Write-Host "USE_MKLDNN=$env:USE_MKLDNN USE_FBGEMM=$env:USE_FBGEMM"
          nvcc --version
          C:\Python316\python.exe --version
          C:\Python316\python.exe -c "import numpy as np; print('numpy', np.__version__, np.__file__)"
          cmake --version
          Get-PSDrive C | Format-List

      - name: pip wheel only (scikit-build-core)
        env:
          CUDNN_ROOT: C:\cudnn
          CUDNN_INCLUDE_DIR: C:\cudnn\include
          CUSPARSELT_ROOT: C:\cusparselt
          CUDSS_ROOT: C:\cudss
          MKLROOT: C:\mkl
          CUTLASS_NVCC_ARCHS: "61"
          TORCH_CUDA_ARCH_LIST: "6.1"
          CMAKE_GENERATOR: "Ninja"
          SKBUILD_VERBOSE: "1"
          USE_MKLDNN: "1"
          USE_FBGEMM: "1"
        run: |
          $ErrorActionPreference = "Stop"
          New-Item -ItemType Directory -Force -Path dist | Out-Null

          $maxlog = ($env:MAXLOG -eq "1")
          $jobs = [int]$env:NUMBER_OF_PROCESSORS
          if ($jobs -lt 1) { $jobs = 4 }
          $env:CMAKE_BUILD_PARALLEL_LEVEL = "$jobs"
          $env:MAX_JOBS = "$jobs"
          Write-Host "Parallel jobs: $jobs MAXLOG: $maxlog"

          $cudaRootNative = $env:NVIDIA_CUDA_ROOT
          $env:CUDA_HOME = $cudaRootNative
          $env:CUDA_PATH = $cudaRootNative
          $env:CUDA_TOOLKIT_ROOT_DIR = $cudaRootNative

          $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
          $vsPath = & $vswhere -latest -products * `
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
            -property installationPath
          if (-not $vsPath) { throw "Visual Studio with C++ toolset not found" }
          $vsDevCmd = Join-Path $vsPath "Common7\Tools\VsDevCmd.bat"
          cmd /c "`"$vsDevCmd`" -arch=amd64 -host_arch=amd64 >nul && set" | ForEach-Object {
            if ($_ -match '^(.*?)=(.*)$') {
              [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
            }
          }

          $sdkVer = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin" -Directory -EA SilentlyContinue |
            Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } |
            Sort-Object { [version]$_.Name } -Descending |
            Select-Object -First 1
          if (-not $sdkVer) { throw "Windows SDK bin version not found" }
          $sdkX64 = Join-Path $sdkVer.FullName "x64"
          $rcNative = Join-Path $sdkX64 "rc.exe"
          $mtNative = Join-Path $sdkX64 "mt.exe"
          if (-not (Test-Path $rcNative)) { throw "rc.exe missing: $rcNative" }
          if (-not (Test-Path $mtNative)) { throw "mt.exe missing: $mtNative" }

          $env:Path = @(
            $sdkX64
            "C:\Program Files\CMake\bin"
            (Join-Path $cudaRootNative "bin")
            "C:\cudnn\bin"
            "C:\cusparselt\bin"
            "C:\mkl\lib"
            $env:Path
          ) -join ";"
          $env:LIB = "C:\mkl\lib;$env:LIB"

          C:\Python316\python.exe -m pip uninstall -y cmake 2>$null
          Remove-Item -Force -EA SilentlyContinue `
            C:\Python316\Scripts\cmake.exe,
            C:\Python316\Scripts\cpack.exe,
            C:\Python316\Scripts\ctest.exe

          $cmake = "C:/Program Files/CMake/bin/cmake.exe"
          $py    = "C:/Python316/python.exe"
          $cuda  = ($cudaRootNative -replace '\\', '/')
          $cudnn = "C:/cudnn"
          $cslt  = "C:/cusparselt"
          $cudss = "C:/cudss"
          $mkl   = "C:/mkl"

          $rc = $rcNative -replace '\\', '/'
          $mt = $mtNative -replace '\\', '/'
          if ($rc -match ' ' -or $mt -match ' ') {
            $fso = New-Object -ComObject Scripting.FileSystemObject
            $rc = ($fso.GetFile($rcNative).ShortPath) -replace '\\', '/'
            $mt = ($fso.GetFile($mtNative).ShortPath) -replace '\\', '/'
            Write-Host "Using short paths for rc/mt"
          }

          $numpyWhl = Join-Path $env:GITHUB_WORKSPACE $env:NUMPY_WHEEL
          if (-not (Test-Path $numpyWhl)) { throw "numpy wheel missing: $numpyWhl" }
          & $py -m pip uninstall -y numpy 2>$null
          & $py -m pip install --force-reinstall --no-deps $numpyWhl
          if ($LASTEXITCODE -ne 0) { throw "local numpy reinstall failed: $LASTEXITCODE" }

          $cudnnLib = @("C:/cudnn/lib/x64/cudnn.lib","C:/cudnn/lib/cudnn.lib") |
            Where-Object { Test-Path ($_ -replace '/','\') } | Select-Object -First 1
          $csltLib = @("C:/cusparselt/lib/cusparseLt.lib","C:/cusparselt/lib/x64/cusparseLt.lib") |
            Where-Object { Test-Path ($_ -replace '/','\') } | Select-Object -First 1
          $cudssLib = $env:CUDSS_LIBRARY_PATH -replace '\\','/'
          if (-not $cudssLib -or -not (Test-Path ($cudssLib -replace '/','\'))) {
            $cudssLib = @("C:/cudss/lib/cudss.lib","C:/cudss/lib/x64/cudss.lib") |
              Where-Object { Test-Path ($_ -replace '/','\') } | Select-Object -First 1
          }
          if (-not $cudnnLib) { throw "cudnn.lib not found" }
          if (-not $csltLib) { throw "cusparseLt.lib not found" }
          if (-not $cudssLib) { throw "cudss.lib not found" }

          foreach ($d in @("build", "skbuild", "_skbuild")) {
            if (Test-Path $d) { Remove-Item -Recurse -Force $d }
          }

          # Absolute forward-slash path so nvcc finds the header from any build dir
          $preInclude = (Join-Path $env:GITHUB_WORKSPACE "py316cuda12/nvcc_msvc_pack_pragma.h") -replace '\\', '/'
          if (-not (Test-Path ($preInclude -replace '/','\'))) {
            throw "Missing pre-include header: $preInclude"
          }
          # Space-free flags for CMAKE_ARGS splitting; quote path if needed
          $cudaFlags = "-Wno-deprecated-gpu-targets --pre-include=$preInclude"

          $env:CMAKE = $cmake
          $env:CMAKE_EXECUTABLE = $cmake
          $env:CMAKE_GENERATOR = "Ninja"
          $env:CMAKE_MAKE_PROGRAM = "ninja"
          $env:SKBUILD_BUILD_DIR = "D:/a/pytorch/pytorch/skbuild"
          $env:SKBUILD_VERBOSE = "1"
          $env:CMAKE_RC_COMPILER = ($rc -replace '/','\')
          $env:CMAKE_MT = ($mt -replace '/','\')

          $env:USE_CUDA = "1"
          $env:USE_CUDNN = "1"
          $env:USE_CUSPARSELT = "1"
          $env:USE_CUDSS = "1"
          $env:USE_CUFILE = "0"
          $env:USE_DISTRIBUTED = "0"
          $env:USE_NCCL = "0"
          $env:USE_MKLDNN = "1"
          $env:USE_NNPACK = "0"
          $env:USE_QNNPACK = "0"
          $env:USE_FBGEMM = "1"
          $env:USE_KINETO = "0"
          $env:USE_ITT = "0"
          $env:BUILD_TEST = "0"
          $env:BLAS = "MKL"
          $env:MKLROOT = "C:\mkl"
          $env:TORCH_CUDA_ARCH_LIST = "6.1"
          $env:CUTLASS_NVCC_ARCHS = "61"
          $env:CUDNN_LIBRARY = ($cudnnLib -replace '/','\')
          $env:CUDNN_INCLUDE_DIR = "C:\cudnn\include"
          $env:CUSPARSELT_LIBRARY_PATH = ($csltLib -replace '/','\')
          $env:CUSPARSELT_INCLUDE_PATH = "C:\cusparselt\include"
          $env:CUDSS_LIBRARY_PATH = ($cudssLib -replace '/','\')
          $env:CUDSS_INCLUDE_PATH = "C:\cudss\include"

          if ($rc -match ' ') { $rcArg = "-DCMAKE_RC_COMPILER=`"$rc`"" } else { $rcArg = "-DCMAKE_RC_COMPILER=$rc" }
          if ($mt -match ' ') { $mtArg = "-DCMAKE_MT=`"$mt`"" } else { $mtArg = "-DCMAKE_MT=$mt" }

          $env:CMAKE_ARGS = @(
            "-DPython_EXECUTABLE=$py"
            "-DPython3_EXECUTABLE=$py"
            $rcArg
            $mtArg
            "-DCUDAToolkit_ROOT=$cuda"
            "-DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc.exe"
            "-DCMAKE_CUDA_FLAGS=$cudaFlags"
            "-DUSE_CUDA=ON"
            "-DUSE_CUDNN=ON"
            "-DCUDNN_INCLUDE_DIR=$cudnn/include"
            "-DCUDNN_LIBRARY=$cudnnLib"
            "-DCUDNN_ROOT=$cudnn"
            "-DUSE_CUSPARSELT=ON"
            "-DCUSPARSELT_INCLUDE_PATH=$cslt/include"
            "-DCUSPARSELT_LIBRARY_PATH=$csltLib"
            "-DUSE_CUDSS=ON"
            "-DCUDSS_LIBRARY_PATH=$cudssLib"
            "-DCUDSS_INCLUDE_PATH=$cudss/include"
            "-DUSE_CUFILE=OFF"
            "-DUSE_DISTRIBUTED=OFF"
            "-DUSE_NCCL=OFF"
            "-DUSE_MKLDNN=ON"
            "-DUSE_NNPACK=OFF"
            "-DUSE_QNNPACK=OFF"
            "-DUSE_FBGEMM=ON"
            "-DUSE_KINETO=OFF"
            "-DUSE_ITT=OFF"
            "-DBUILD_TEST=OFF"
            "-DBUILD_BINARY=OFF"
            "-DBUILD_PYTHON=ON"
            "-DBLAS=MKL"
            "-DMKL_INCLUDE_DIR=$mkl/include"
            "-DTORCH_CUDA_ARCH_LIST=6.1"
            "-DCMAKE_CUDA_ARCHITECTURES=61"
            "-DCUTLASS_NVCC_ARCHS=61"
          ) -join " "

          Write-Host "CMAKE_CUDA_FLAGS=$cudaFlags"
          Write-Host "CMAKE_ARGS=$env:CMAKE_ARGS"

          if ($maxlog) {
            $env:CMAKE_EXPORT_COMPILE_COMMANDS = "ON"
            $pyfile = Join-Path $env:RUNNER_TEMP "skbuild_maxlog.py"
            @(
              'import os, sys, traceback'
              'def log(msg):'
              '    print(msg, flush=True)'
              'try:'
              '    from scikit_build_core.build import build_wheel'
              '    log("calling build_wheel...")'
              '    log(repr(build_wheel("dist")))'
              'except BaseException:'
              '    traceback.print_exc()'
              '    sys.exit(1)'
            ) | Set-Content -Path $pyfile -Encoding utf8
            & $py $pyfile
            if ($LASTEXITCODE -ne 0) { throw "MAXLOG build_wheel failed: $LASTEXITCODE" }
          } else {
            & $py -m pip wheel . -w dist --no-build-isolation -v
            if ($LASTEXITCODE -ne 0) { throw "pip wheel failed: $LASTEXITCODE" }
          }

          Get-ChildItem dist -Filter torch*.whl | Format-Table Name, Length, LastWriteTime
          if (-not (Get-ChildItem dist -Filter torch*.whl -EA SilentlyContinue)) {
            throw "No torch*.whl in dist/"
          }

      - name: Split wheel into 500MB 7z parts
        id: split
        run: |
          $whl = Get-ChildItem dist -Filter torch*.whl | Select-Object -First 1
          if (-not $whl) { throw "no wheel" }
          Write-Host "Wheel size: $($whl.Length) bytes"
          New-Item -ItemType Directory -Force -Path wheel_parts | Out-Null
          & "C:\Program Files\7-Zip\7z.exe" a -v500m "wheel_parts\torch-win-py316-cu129.7z" $whl.FullName
          Get-ChildItem wheel_parts | Format-Table Name, Length

      - name: Upload wheel parts
        id: upload-parts
        continue-on-error: true
        uses: actions/upload-artifact@v4
        with:
          name: torch-win-py316-cu129-parts
          path: wheel_parts/*
          if-no-files-found: error
          retention-days: 14

      - name: Upload whole wheel (if under limit)
        id: upload-whole
        continue-on-error: true
        uses: actions/upload-artifact@v4
        with:
          name: torch-win-py316-cu129
          path: dist/torch*.whl
          if-no-files-found: error
          retention-days: 14
          compression-level: 0

      - name: Timestamp for emergency wheel cache
        if: steps.upload-parts.outcome == 'failure' && steps.upload-whole.outcome == 'failure'
        id: ts
        run: |
          $t = Get-Date -Format "yyyyMMdd-HHmmss"
          "ts=$t" | Out-File $env:GITHUB_OUTPUT -Append -Encoding utf8

      - name: Cache wheel (artifact upload failed only)
        if: steps.upload-parts.outcome == 'failure' && steps.upload-whole.outcome == 'failure'
        uses: actions/cache/save@v4
        with:
          path: |
            dist/torch*.whl
            wheel_parts/*
          key: torch-win-py316-cu129-wheel-${{ steps.ts.outputs.ts }}

      - name: Fail if neither artifact nor cache path available
        if: steps.upload-parts.outcome == 'failure' && steps.upload-whole.outcome == 'failure'
        run: |
          Write-Host "Artifact uploads failed; wheel in cache key torch-win-py316-cu129-wheel-${{ steps.ts.outputs.ts }}"

