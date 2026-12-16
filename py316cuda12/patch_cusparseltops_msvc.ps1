$ErrorActionPreference = "Stop"
$f = "aten/src/ATen/native/sparse/cuda/cuSPARSELtOps.cpp"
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
