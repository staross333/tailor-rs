$env:VIRTUAL_ENV='D:\Dev\tailor-rs\.venv'
$py='D:\Dev\tailor-rs\.venv\Scripts\python.exe'
$s='D:\Dev\tailor-rs\tests\drape_combo.py'
foreach ($j in '48a4f2b9','e58c9beb') {
  foreach ($rig in 0,1) { foreach ($old in 0,1) { foreach ($cap in 0,1) {
    Remove-Item Env:TAILOR_NO_RIG -ErrorAction SilentlyContinue; Remove-Item Env:TAILOR_OLD_FRAME -ErrorAction SilentlyContinue; Remove-Item Env:TAILOR_NO_CAPFIT -ErrorAction SilentlyContinue
    if ($rig -eq 0) { $env:TAILOR_NO_RIG='1' }
    if ($old -eq 1) { $env:TAILOR_OLD_FRAME='1' }
    if ($cap -eq 0) { $env:TAILOR_NO_CAPFIT='1' }
    $out = & $py $s $j shirt,skirt 300
    $avg = ($out | Select-String "avg_strain").ToString() -replace ".*'avg_strain': ([0-9.]+).*'max_seam_gap_cm': ([0-9.]+).*",'$1 gap $2'
    $sl = ($out | Select-String "sleeveA").ToString() -replace ".*end mean +([0-9.]+)%.*",'$1'
    $sb = ($out | Select-String "shirtF").ToString() -replace ".*end mean +([0-9.]+)%.*",'$1'
    "$j rig=$rig oldframe=$old capfit=$cap -> avg $avg | sleeveA $sl% shirtF $sb%"
  } } }
}
Remove-Item Env:TAILOR_NO_RIG -ErrorAction SilentlyContinue; Remove-Item Env:TAILOR_OLD_FRAME -ErrorAction SilentlyContinue; Remove-Item Env:TAILOR_NO_CAPFIT -ErrorAction SilentlyContinue
