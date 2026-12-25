# DeFormer web UI bootstrap installer (Windows / PowerShell).
#
#   irm https://github.com/sorryhyun/deformer/releases/latest/download/install.ps1 | iex
#
# Installs uv if missing, downloads the latest release (no git or make needed),
# then runs `python tasks.py download`: upstream DeFormer at the pinned commit,
# .venv (torch 2.16 + CUDA 13.5, triton-windows, FastAPI,
# yt-dlp + deno, PyAV, the FlashAttention and int8 kernels), the checksum-verified DeFormer-M
# checkpoint and its int8 GPTQ weights ($env:DEFORMER_INT8 = '0' skips the int8 parts).
# Then puts a DeFormer shortcut (to start.bat) on the desktop and in the folder this was run from.
# Run again (next to the deformer folder, or in it) it updates: the release's files are replaced, the old ones
# kept in .previous\, and jobs\, checkpoints\, hf_token, cookies.txt and .venv stay.
# Mirrors install.sh, except for the shortcuts: keep the two in sync.
#
# Options (env vars, since args don't pass through `irm | iex`):
#   $env:DEFORMER_VERSION = 'v0.1.0'   release tag, or a branch   (default: latest release, else main)
#   $env:DEFORMER_DIR     = 'C:\path'  target directory           (default: .\deformer)

$ErrorActionPreference = 'Stop'
$Repo    = 'sorryhyun/deformer'
$Version = $env:DEFORMER_VERSION
$Dir     = $env:DEFORMER_DIR

function Say($m)  { Write-Host "==> $m" -ForegroundColor Cyan }
function Die($m)  { throw $m }   # not `exit`: under `irm | iex` that closes the window, and the message with it
function Warn($m) { Write-Host "warning: $m" -ForegroundColor Yellow }
function Test-Install($d) { (Test-Path (Join-Path $d 'tasks.py')) -and (Test-Path (Join-Path $d 'app/server.py')) }

if (-not $Dir) { $Dir = if (Test-Install '.') { '.' } else { 'deformer' } }

# An existing folder is updated only if it is an install that nothing else manages or runs.
$Update = $false
if ((Test-Path $Dir) -and (Get-ChildItem -Force $Dir | Select-Object -First 1)) {
  if (-not (Test-Install $Dir)) { Die "$Dir\ already exists and is not a DeFormer install - set `$env:DEFORMER_DIR to a different path" }
  if (Test-Path (Join-Path $Dir '.git')) { Die "$Dir\ is a git clone - update it with: git pull, then python tasks.py download" }
  $venv = Join-Path (Resolve-Path $Dir).ProviderPath '.venv'
  if (Get-Process | Where-Object { $_.Path -and $_.Path.StartsWith($venv, [StringComparison]::OrdinalIgnoreCase) }) {
    Die "DeFormer is running from $Dir\ - close it, then run this again"   # its files in .venv are locked
  }
  $Update = $true
}

$StartedIn = (Get-Location -PSProvider FileSystem).ProviderPath   # before Set-Location below

if (-not (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
  Warn 'nvidia-smi not found: DeFormer-M needs an NVIDIA GPU with 16 GB (CPU works, very slowly)'
}

# 1. uv ----------------------------------------------------------------------
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Say 'installing uv (https://astral.sh/uv)'
  irm https://astral.sh/uv/install.ps1 | iex
  $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  Die 'uv install failed; open a new PowerShell and re-run'
}

# 2. resolve the release tag -------------------------------------------------
if (-not $Version) {
  Say "resolving latest release of $Repo"
  try {
    $rel = irm "https://api.github.com/repos/$Repo/releases/latest" `
              -Headers @{ Accept = 'application/vnd.github+json' }
    $Version = $rel.tag_name
  } catch { }
  if (-not $Version) { Warn 'no release found, installing main'; $Version = 'main' }
}
if ($Update) { Say "updating $Dir\ to $Repo @ $Version" } else { Say "installing $Repo @ $Version -> $Dir\" }

# 3. download + extract ------------------------------------------------------
$Tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("deformer-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $Tmp | Out-Null
try {
  # zipball + .NET unzip (UTF-8 entry names), not bsdtar: same choice as anima_lora's installer
  $Zipball = "https://github.com/$Repo/archive/$Version.zip"
  Say "downloading $Zipball"
  $zip = Join-Path $Tmp 'src.zip'
  $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
  if ($curl) {
    & $curl.Source -L --fail --retry 5 --retry-all-errors --retry-delay 2 -o $zip $Zipball
    if ($LASTEXITCODE -ne 0) { Die "download failed (curl exit $LASTEXITCODE): $Zipball" }
  } else {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest -Uri $Zipball -OutFile $zip -UseBasicParsing
  }
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $Tmp, [System.Text.Encoding]::UTF8)
  $top = Get-ChildItem -Directory $Tmp | Select-Object -First 1
  if (-not $top) { Die 'unexpected archive layout' }
  New-Item -ItemType Directory -Force -Path $Dir | Out-Null
  $old = Join-Path $Dir '.previous'
  if ($Update) {
    if (Test-Path $old) { Remove-Item -Recurse -Force $old }
    New-Item -ItemType Directory -Path $old | Out-Null
  }
  # each top-level entry of the release, after moving the one it replaces away
  foreach ($src in Get-ChildItem -Force $top.FullName) {
    $dst = Join-Path $Dir $src.Name
    if ($Update -and (Test-Path $dst)) { Move-Item -Path $dst -Destination $old -Force }
    Copy-Item -Path $src.FullName -Destination $dst -Recurse -Force
  }
} finally {
  Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
}

Set-Location $Dir

# 4. upstream code + .venv + checkpoint ----------------------------------------
# Best-effort Defender exclusions: real-time scanning often locks uv's freshly
# written .exe trampolines ("Access is denied"). Needs elevation; no-ops
# otherwise, and tasks.py retries the install anyway.
$uvCache = Join-Path $env:LOCALAPPDATA 'uv'
try {
  Add-MpPreference -ExclusionPath (Resolve-Path '.').Path, $uvCache -ErrorAction Stop
  Say 'added Windows Defender exclusions for the install dir + uv cache'
} catch { }

Say 'running tasks.py download (CUDA torch + DeFormer-M checkpoint; may take a while)'
uv run --no-project --python 3.12 python tasks.py download
if ($LASTEXITCODE -ne 0) {
  Write-Host @"

tasks.py download failed (exit $LASTEXITCODE). If the error says "Access is denied",
antivirus blocked uv's .exe files: add folder exclusions for
    $((Resolve-Path '.').Path)
    $uvCache
then re-run, from $((Resolve-Path '.').Path):
    uv run --no-project --python 3.12 python tasks.py download
"@ -ForegroundColor Yellow
  Die 'install incomplete'
}

# 5. shortcuts to start.bat ----------------------------------------------------
function Add-StartShortcut($Folder, $AppDir) {
  $lnk = Join-Path $Folder 'DeFormer.lnk'
  try {
    $s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
    $s.TargetPath = Join-Path $AppDir 'start.bat'
    $s.WorkingDirectory = $AppDir
    $s.Description = 'DeFormer web UI'
    $s.Save()
    Say "shortcut: $lnk"
  } catch { Warn "could not create ${lnk}: $_" }   # the install itself is fine
}
$AppDir = (Get-Location -PSProvider FileSystem).ProviderPath
# GetFolderPath follows a desktop that OneDrive has moved
@([Environment]::GetFolderPath('Desktop'), $StartedIn) | Where-Object { $_ -and $_ -ne $AppDir } | Select-Object -Unique |
  ForEach-Object { Add-StartShortcut $_ $AppDir }

Write-Host ""
Write-Host "[OK] $(if ($Update) { 'updated' } else { 'installed to' }) $Dir\ ($Version)" -ForegroundColor Green
Write-Host @"

Start it with the DeFormer shortcut (desktop, or the folder you ran this in), or:
  cd $Dir; .venv\Scripts\python.exe tasks.py start
Opens http://127.0.0.1:8417 (or the next free port); the first start compiles the model (~1 min).

Drop an audio file or paste a YouTube link in the page.
Model weights are CC-BY-NC 4.0 (non-commercial).
"@
