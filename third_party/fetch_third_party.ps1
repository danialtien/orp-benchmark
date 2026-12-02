# Fetch the third-party models for ORP v2 / plan B (run on a machine with internet).
#
#   cd "D:\Tiendoit\Tai_Lieu_GNU\ResearchLab\Project\26.06.03 PersonIdentify\ORP_release\third_party"
#   powershell -ExecutionPolicy Bypass -File .\fetch_third_party.ps1
#
# Safe to re-run: finished steps are skipped. Needs git, python (with pip) and
# the Windows built-in tar (Windows 10+). Downloads ~8 GB in total (RDE tar is 6.41 GB).
# Writes fetch_log.txt next to this script; send it back if anything fails.

$ErrorActionPreference = "Continue"
$TP = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $TP
Start-Transcript -Path (Join-Path $TP "fetch_log.txt") -Append | Out-Null

function Need($cmd) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        Write-Host "!! '$cmd' not found on PATH -- install it first" -ForegroundColor Red; exit 1 }
}
Need git; Need python; Need tar

# ---- 1. code -------------------------------------------------------------------
$repos = @{
    "RDE"       = "https://github.com/QinYang79/RDE.git";
    "TBPS-CLIP" = "https://github.com/Flame-Chasers/TBPS-CLIP.git";
    "RaSa"      = "https://github.com/Flame-Chasers/RaSa.git"
}
foreach ($name in $repos.Keys) {
    if (Test-Path (Join-Path $TP "$name\.git")) { Write-Host "[skip] $name already cloned" }
    else { git clone $repos[$name] $name }
    git -C $name rev-parse HEAD | Out-File -Encoding ascii "$name.commit"
    Write-Host "[ok] $name @ $(Get-Content "$name.commit")"
}

# ---- 2. download helpers ---------------------------------------------------------
python -m pip install -q -U huggingface_hub gdown

# ---- 3. RDE weights (Hugging Face Yangsss/RDE, 0% noise, weights + logs) ----------
$rdeTar = Join-Path $TP "RDE\weights_dl\RDE_weights_and_logs.tar"
if (-not (Test-Path $rdeTar)) {
    python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Yangsss/RDE', 'RDE_weights_and_logs.tar', local_dir=r'$TP\RDE\weights_dl'))"
}
$rdeOut = Join-Path $TP "RDE\weights"
if (-not (Test-Path $rdeOut)) {
    New-Item -ItemType Directory -Force $rdeOut | Out-Null
    tar -xf $rdeTar -C $rdeOut
}
Write-Host "[ok] RDE weights extracted to RDE\weights:"
Get-ChildItem -Recurse $rdeOut -Include *.pth, *.yaml | Select-Object -First 20 FullName, Length | Format-Table -AutoSize

# ---- 4. RaSa checkpoints (Google Drive links from the RaSa README) + ALBEF base ----
$rasaCk = Join-Path $TP "RaSa\checkpoints"
New-Item -ItemType Directory -Force $rasaCk | Out-Null
$rasa = @{
    "cuhk" = "1BC1L-5JuIXHt6NR_l2ENHG3NZhncU91s";
    "icfg" = "1lLB332ANq87v2jV2bLdsV7rQ7OBAnP9X";
    "rstp" = "1e5KPmfoij22J2zZOZxhSodU4SNz76BjX"
}
foreach ($d in $rasa.Keys) {
    $dst = Join-Path $rasaCk $d
    if ((Test-Path $dst) -and (Get-ChildItem $dst).Count -gt 0) { Write-Host "[skip] RaSa $d"; continue }
    New-Item -ItemType Directory -Force $dst | Out-Null
    Push-Location $dst
    python -m gdown "$($rasa[$d])"
    Pop-Location
}
$albef = Join-Path $rasaCk "ALBEF.pth"
if (-not (Test-Path $albef)) {
    Invoke-WebRequest "https://storage.googleapis.com/sfr-pcl-data-research/ALBEF/ALBEF.pth" -OutFile $albef
}

# ---- 5. TBPS-CLIP checkpoints ------------------------------------------------------
# The current TBPS-CLIP README no longer lists them; these Drive ids are from the
# table added in its commit 6160a87 ("release model checkpoints", 2024-04-15).
$tbpsCk = Join-Path $TP "TBPS-CLIP\checkpoints"
$tbps = [ordered]@{
    "cuhk\full"        = "1m_3pKanUWHQHeJ-zt-QeRXs7bmay-U5P";
    "icfg\full"        = "1az4z5b_ADXR7DcysPB5giOl52LjWDCSu";
    "rstp\full"        = "1qMUAsH-1lzkWUFQsUvUKTY0J6ZuGkYd6";
    "cuhk\simplified"  = "1W5oFZK9WNHMfy0OOaYQBzPsP1LZR80bT";
    "icfg\simplified"  = "1UoLd-MQ8tYJ7YPgCbh3nVSVYnJ9a_TG5";
    "rstp\simplified"  = "18zlc3q3Sze5rx3TqcfEeZEjrQXUTpcQF"
}
foreach ($k in $tbps.Keys) {
    $dst = Join-Path $tbpsCk $k
    if ((Test-Path $dst) -and (Get-ChildItem $dst).Count -gt 0) { Write-Host "[skip] TBPS-CLIP $k"; continue }
    New-Item -ItemType Directory -Force $dst | Out-Null
    Push-Location $dst
    python -m gdown "$($tbps[$k])"
    Pop-Location
}
# annotation json files used by TBPS-CLIP's own loaders (not needed by ORP v2)
# https://drive.google.com/file/d/1C5bgGCABtuzZMaa2n4Sc0qclUvZ-mqG9/view

# ---- 6. summary ------------------------------------------------------------------
Write-Host "`n==== what is on disk ===="
Get-ChildItem -Recurse $TP -Include *.pth, *.pt, *.tar, *.zip, *.yaml -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notmatch "\\.git\\" } |
    Select-Object @{n="file";e={$_.FullName.Replace($TP + "\", "")}}, @{n="MB";e={[math]::Round($_.Length/1MB,1)}} |
    Format-Table -AutoSize
Stop-Transcript | Out-Null
Write-Host "done -- log: $TP\fetch_log.txt"
