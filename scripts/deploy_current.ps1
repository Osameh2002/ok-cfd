param(
    [Parameter(Mandatory = $false)]
    [string]$VersionDir = "dist\v0.9.3-rc1",

    [Parameter(Mandatory = $false)]
    [string]$ReleaseLabel = "v0.9.3-rc1",

    [Parameter(Mandatory = $false)]
    [string]$RepoRoot = "E:\ok-cfd",

    [Parameter(Mandatory = $false)]
    [switch]$StageFromTarget,

    [Parameter(Mandatory = $false)]
    [switch]$CreateZip
)

$ErrorActionPreference = "Stop"

# Resolve paths relative to RepoRoot when relative paths are supplied.
$ResolvedRepo = (Resolve-Path -LiteralPath $RepoRoot).Path
$VersionPath = if ([System.IO.Path]::IsPathRooted($VersionDir)) {
    $VersionDir
} else {
    Join-Path $ResolvedRepo $VersionDir
}
$CurrentPath = Join-Path $ResolvedRepo "dist\current"
$TargetExe = Join-Path $ResolvedRepo "target\release\ok-cfd.exe"
$IconSrc = Join-Path $ResolvedRepo "assets\ok-cfd-icon.ico"

# Helper to fail safely with clear bilingual (FA/EN) message when ok-cfd.exe is running or locked.
function Assert-BinaryNotLocked {
    param(
        [string]$ExePath
    )
    $running = @(Get-Process -Name "ok-cfd" -ErrorAction SilentlyContinue)
    if ($running.Count -gt 0) {
        $pids = ($running | ForEach-Object { $_.Id }) -join ", "
        Write-Error ("ERROR / خطا: فرآیند ok-cfd.exe در حال اجرا است (PID: $pids). لطفاً ابتدا پنجره برنامه را ببندید و دوباره deploy_current.ps1 را اجرا کنید. / ok-cfd.exe is currently running (PID: $pids); close it before deploying.")
        exit 1
    }
    if (Test-Path -LiteralPath $ExePath) {
        try {
            $fs = [System.IO.File]::Open(
                $ExePath,
                [System.IO.FileMode]::Open,
                [System.IO.FileAccess]::ReadWrite,
                [System.IO.FileShare]::None
            )
            $fs.Close()
            $fs.Dispose()
        } catch {
            Write-Error ("ERROR / خطا: فایل '$ExePath' قفل است و امکان جایگزینی آن وجود ندارد. اگر برنامه باز است آن را ببندید. / File '$ExePath' is locked and cannot be overwritten. Detail: $($_.Exception.Message)")
            exit 1
        }
    }
}

# Optionally stage release directory from target\release + repo assets.
if ($StageFromTarget -or -not (Test-Path -LiteralPath (Join-Path $VersionPath "ok-cfd.exe"))) {
    if (-not (Test-Path -LiteralPath $TargetExe)) {
        Write-Error ("ERROR / خطا: باینری منبع '$TargetExe' یافت نشد. ابتدا بیلد --release را اجرا کنید. / Source binary not found: $TargetExe")
        exit 1
    }
    New-Item -ItemType Directory -Force -Path $VersionPath | Out-Null
    Copy-Item -LiteralPath $TargetExe -Destination (Join-Path $VersionPath "ok-cfd.exe") -Force
    if (Test-Path -LiteralPath $IconSrc) {
        Copy-Item -LiteralPath $IconSrc -Destination (Join-Path $VersionPath "ok-cfd-icon.ico") -Force
    }
    foreach ($lic in @("LICENSE", "LICENSE-MIT", "LICENSE-APACHE", "README.md")) {
        $src = Join-Path $ResolvedRepo $lic
        if (Test-Path -LiteralPath $src) {
            Copy-Item -LiteralPath $src -Destination (Join-Path $VersionPath $lic) -Force
        }
    }
}

$ReleaseExe = Join-Path $VersionPath "ok-cfd.exe"
if (-not (Test-Path -LiteralPath $ReleaseExe)) {
    Write-Error ("ERROR / خطا: فایل '$ReleaseExe' وجود ندارد. / Missing release executable: $ReleaseExe")
    exit 1
}

# Abort safely if dist\current\ok-cfd.exe is running or locked.
New-Item -ItemType Directory -Force -Path $CurrentPath | Out-Null
$CurrentExe = Join-Path $CurrentPath "ok-cfd.exe"
Assert-BinaryNotLocked -ExePath $CurrentExe

# Build ordered list of files to sync into dist\current (and hash for SHA256SUMS.txt).
$SyncNames = @("ok-cfd.exe", "ok-cfd-icon.ico", "LICENSE", "LICENSE-MIT", "LICENSE-APACHE", "README.md")
$ExistingSync = @()
foreach ($name in $SyncNames) {
    $srcFile = Join-Path $VersionPath $name
    if (Test-Path -LiteralPath $srcFile) {
        $ExistingSync += $name
    }
}

# Write deterministic SHA256SUMS.txt in VersionPath first (matching synced deliverables).
$SumLines = @()
foreach ($name in $ExistingSync) {
    $srcFile = Join-Path $VersionPath $name
    $h = (Get-FileHash -LiteralPath $srcFile -Algorithm SHA256).Hash.ToLowerInvariant()
    $SumLines += "$h  $name"
}
$VersionSumsPath = Join-Path $VersionPath "SHA256SUMS.txt"
[System.IO.File]::WriteAllLines($VersionSumsPath, $SumLines, [System.Text.UTF8Encoding]::new($false))

# Optional release zip archive inside VersionPath.
if ($CreateZip) {
    $ZipName = "ok-cfd-$ReleaseLabel-windows-x64.zip"
    $ZipPath = Join-Path $VersionPath $ZipName
    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }
    $FilesForZip = @($ExistingSync + "SHA256SUMS.txt") | ForEach-Object { Join-Path $VersionPath $_ }
    Compress-Archive -Path $FilesForZip -DestinationPath $ZipPath -CompressionLevel Optimal
    Write-Host "ZIP_CREATED: $ZipPath ($((Get-Item -LiteralPath $ZipPath).Length) bytes)"
}

# Copy all deliverables + SHA256SUMS.txt into dist\current.
foreach ($name in ($ExistingSync + "SHA256SUMS.txt")) {
    $srcFile = Join-Path $VersionPath $name
    $dstFile = Join-Path $CurrentPath $name
    try {
        Copy-Item -LiteralPath $srcFile -Destination $dstFile -Force
    } catch {
        Write-Error ("ERROR / خطا: کپی '$name' به '$CurrentPath' ناموفق بود (احتمالاً فایل قفل است). / Failed to copy '$name' to '$CurrentPath': $($_.Exception.Message)")
        exit 1
    }
}

# Verify SHA256(dist\current\ok-cfd.exe) == SHA256(dist\<release>\ok-cfd.exe).
$ReleaseHash = (Get-FileHash -LiteralPath $ReleaseExe -Algorithm SHA256).Hash.ToLowerInvariant()
$CurrentHash = (Get-FileHash -LiteralPath $CurrentExe -Algorithm SHA256).Hash.ToLowerInvariant()
if ($ReleaseHash -ne $CurrentHash) {
    Write-Error ("ERROR / خطا: عدم تطابق SHA256 پس از همگام‌سازی! release=$ReleaseHash current=$CurrentHash")
    exit 1
}

# Rewrite both Windows shortcuts to stable E:\ok-cfd\dist\current target.
$IconCurrent = Join-Path $CurrentPath "ok-cfd-icon.ico"
$DesktopLnk = Join-Path $env:USERPROFILE "Desktop\OK CFD.lnk"
$StartMenuLnk = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\OK CFD.lnk"
$Description = "OK CFD ($ReleaseLabel) - Unified Rust CFD Studio (CPU+GPU+MCP)"

$WsShell = New-Object -ComObject WScript.Shell
foreach ($LnkPath in @($DesktopLnk, $StartMenuLnk)) {
    $ParentDir = Split-Path -Path $LnkPath -Parent
    if (-not (Test-Path -LiteralPath $ParentDir)) {
        New-Item -ItemType Directory -Force -Path $ParentDir | Out-Null
    }
    $Sc = $WsShell.CreateShortcut($LnkPath)
    $Sc.TargetPath = $CurrentExe
    $Sc.WorkingDirectory = $CurrentPath
    $Sc.IconLocation = "$IconCurrent,0"
    $Sc.Description = $Description
    $Sc.Save()
}

# Refresh Windows shell icon cache (best effort).
$ie4 = Join-Path $env:SystemRoot "System32\ie4uinit.exe"
if (Test-Path -LiteralPath $ie4) {
    Start-Process -FilePath $ie4 -ArgumentList "-show" -NoNewWindow -Wait -ErrorAction SilentlyContinue
}

# Report verified hashes and read back both .lnk shortcuts.
Write-Host "=== deploy_current.ps1 ($ReleaseLabel) ==="
Write-Host "VersionDir: $VersionPath"
Write-Host "CurrentDir: $CurrentPath"
Write-Host "SHA256_RELEASE: $ReleaseHash"
Write-Host "SHA256_CURRENT: $CurrentHash"
Write-Host "SHA256_MATCH: PASS"
Write-Host ""
Write-Host "=== Shortcut Readback ==="
foreach ($LnkPath in @($DesktopLnk, $StartMenuLnk)) {
    $Rb = $WsShell.CreateShortcut($LnkPath)
    Write-Host "SHORTCUT: $LnkPath"
    Write-Host "  TargetPath      : $($Rb.TargetPath)"
    Write-Host "  WorkingDirectory: $($Rb.WorkingDirectory)"
    Write-Host "  IconLocation    : $($Rb.IconLocation)"
    Write-Host "  Description     : $($Rb.Description)"
}
