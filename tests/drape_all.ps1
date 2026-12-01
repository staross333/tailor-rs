# every preset combination on both jobs: start statistics + drape numbers (compact).  powershell -File tests\drape_all.ps1 [frames=300]
param([int]$frames = 300)
$env:VIRTUAL_ENV = 'D:\Dev\tailor-rs\.venv'
$py = 'D:\Dev\tailor-rs\.venv\Scripts\python.exe'
$s = Join-Path $PSScriptRoot 'drape_combo.py'
foreach ($j in '48a4f2b9', 'e58c9beb') {
    foreach ($c in 'shirt,skirt', 'blouse,pleated', 'mshirt,trousers', 'mshirt,trousers,socks') {
        "== $j $c"
        & $py $s $j $c $frames | Select-String -Pattern '^  start|avg_strain|seam gap' | Select-Object -First 7
    }
}
