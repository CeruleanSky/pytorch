# Patch CUTLASS __nv_atomic_load_n for CUDA 12.8+/12.9 (2-arg → 3-arg)
$ErrorActionPreference = "Stop"
$root = if ($env:GITHUB_WORKSPACE) { $env:GITHUB_WORKSPACE } else { Get-Location }
$f = Join-Path $root "third_party/cutlass/include/cutlass/subbyte_reference.h"
if (-not (Test-Path $f)) { throw "missing $f" }

$c = Get-Content -Raw -Path $f
$c2 = [regex]::Replace(
  $c,
  '__nv_atomic_load_n\(([^,]+),\s*__NV_ATOMIC_RELAXED\)',
  '__nv_atomic_load_n($1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_SYSTEM)'
)
if ($c2 -eq $c) {
  if ($c -match '__nv_atomic_load_n\([^)]+__NV_THREAD_SCOPE_SYSTEM') {
    Write-Host "Already patched (3-arg form present)"
  } else {
    Write-Host "No 2-arg __nv_atomic_load_n matches (continuing)"
  }
} else {
  Set-Content -Path $f -Value $c2 -NoNewline
  Write-Host "Patched $f for CUDA atomics"
}
