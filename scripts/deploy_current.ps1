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

# Helper to copy clean student bundle subdirectories (no temp files or raw screenshots).
function Sync-BundledAssets {
    param(
        [string]$SourceRoot,
        [string]$DestRoot
    )
    $AssetGroups = @(
        @{ Rel = "assets\showcase";            Patterns = @("*.png") },
        @{ Rel = "docs";                       Patterns = @("VV_PLAN.md", "VALIDATION.md", "ARCHITECTURE.md", "BENCHMARKS.md", "PROFESSOR_BRIEF_FA.md", "PROFESSOR_BRIEF_EN.md", "OUTREACH_TEMPLATE_FA.md") },
        @{ Rel = "examples\airfoil";           Patterns = @("*.json", "README.md") },
        @{ Rel = "examples\cht";               Patterns = @("*.json", "README.md") },
        @{ Rel = "examples\compressible";      Patterns = @("*.json", "README.md") },
        @{ Rel = "examples\euler2d";           Patterns = @("*.json", "README.md") },
        @{ Rel = "examples\heatsink";          Patterns = @("*.json", "README.md") },
        @{ Rel = "examples\multiphysics";      Patterns = @("*.json", "README.md") },
        @{ Rel = "examples\extended_labs";     Patterns = @("*.json", "*.html") },
        @{ Rel = "examples\scripts";           Patterns = @("*.okscript") },
        @{ Rel = "examples\lab_manual";        Patterns = @("*.okproj", "lab_handbook_fa.html", "lab_handbook_en.html") },
        @{ Rel = "examples\student_templates"; Patterns = @("*.json", "*.geo", "README.md") },
        @{ Rel = "validation";                 Patterns = @("README.md", "schema.json") },
        @{ Rel = "validation\datasets";        Patterns = @("*.json") },
        @{ Rel = "validation\datasets\raw";    Patterns = @("*.dat", "SHA256SUMS.txt") }
    )
    foreach ($grp in $AssetGroups) {
        $srcDir = Join-Path $SourceRoot $grp.Rel
        if (-not (Test-Path -LiteralPath $srcDir)) { continue }
        $dstDir = Join-Path $DestRoot $grp.Rel
        if (Test-Path -LiteralPath $dstDir) {
            Remove-Item -LiteralPath $dstDir -Recurse -Force
        }
        New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
        foreach ($pat in $grp.Patterns) {
            Get-ChildItem -LiteralPath $srcDir -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
                Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $dstDir $_.Name) -Force
            }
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
    foreach ($lic in @("LICENSE", "LICENSE-MIT", "LICENSE-APACHE", "README.md", "CITATION.cff")) {
        $src = Join-Path $ResolvedRepo $lic
        if (Test-Path -LiteralPath $src) {
            Copy-Item -LiteralPath $src -Destination (Join-Path $VersionPath $lic) -Force
        }
    }
    Sync-BundledAssets -SourceRoot $ResolvedRepo -DestRoot $VersionPath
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

# Build ordered list of root files to sync into dist\current (and hash for SHA256SUMS.txt).
$SyncNames = @("ok-cfd.exe", "ok-cfd-icon.ico", "LICENSE", "LICENSE-MIT", "LICENSE-APACHE", "README.md", "CITATION.cff")
$ExistingSync = @()
foreach ($name in $SyncNames) {
    $srcFile = Join-Path $VersionPath $name
    if (Test-Path -LiteralPath $srcFile) {
        $ExistingSync += $name
    }
}

# Write deterministic SHA256SUMS.txt in VersionPath first (matching root deliverables).
$SumLines = @()
foreach ($name in $ExistingSync) {
    $srcFile = Join-Path $VersionPath $name
    $h = (Get-FileHash -LiteralPath $srcFile -Algorithm SHA256).Hash.ToLowerInvariant()
    $SumLines += "$h  $name"
}
$VersionSumsPath = Join-Path $VersionPath "SHA256SUMS.txt"
[System.IO.File]::WriteAllLines($VersionSumsPath, $SumLines, [System.Text.UTF8Encoding]::new($false))

# Write FULL_PACKAGE_SHA256.txt covering every packaged file (docs/, examples/, validation/, root).
$FullPkgSumsPath = Join-Path $VersionPath "FULL_PACKAGE_SHA256.txt"
$ZipName = "ok-cfd-$ReleaseLabel-windows-x64.zip"
$FullLines = New-Object System.Collections.Generic.List[string]
Get-ChildItem -LiteralPath $VersionPath -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($VersionPath.Length + 1).Replace('\', '/')
    if ($rel -eq $ZipName -or $rel -eq "FULL_PACKAGE_SHA256.txt") { return }
    $h = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $FullLines.Add("$h  $rel")
}
$FullSorted = @($FullLines | Sort-Object { $_.Substring(66) })
[System.IO.File]::WriteAllLines($FullPkgSumsPath, $FullSorted, [System.Text.UTF8Encoding]::new($false))
Write-Host "FULL_PACKAGE_SHA256_COUNT=$($FullSorted.Count)"

# Optional self-contained student release zip archive inside VersionPath (includes docs/, examples/ & validation/).
if ($CreateZip) {
    $ZipPath = Join-Path $VersionPath $ZipName
    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }
    $ArchiveInputs = @($ExistingSync + @("SHA256SUMS.txt", "FULL_PACKAGE_SHA256.txt")) | ForEach-Object { Join-Path $VersionPath $_ }
    foreach ($sub in @("assets", "docs", "examples", "validation")) {
        $subPath = Join-Path $VersionPath $sub
        if (Test-Path -LiteralPath $subPath) {
            $ArchiveInputs += $subPath
        }
    }
    Compress-Archive -Path $ArchiveInputs -DestinationPath $ZipPath -CompressionLevel Optimal
    Write-Host "ZIP_CREATED: $ZipPath ($((Get-Item -LiteralPath $ZipPath).Length) bytes)"
}

# Copy all root deliverables + SHA256SUMS.txt + FULL_PACKAGE_SHA256.txt + clean docs/examples/validation into dist\current.
foreach ($name in ($ExistingSync + @("SHA256SUMS.txt", "FULL_PACKAGE_SHA256.txt"))) {
    $srcFile = Join-Path $VersionPath $name
    $dstFile = Join-Path $CurrentPath $name
    try {
        Copy-Item -LiteralPath $srcFile -Destination $dstFile -Force
    } catch {
        Write-Error ("ERROR / خطا: کپی '$name' به '$CurrentPath' ناموفق بود (احتمالاً فایل قفل است). / Failed to copy '$name' to '$CurrentPath': $($_.Exception.Message)")
        exit 1
    }
}
Sync-BundledAssets -SourceRoot $VersionPath -DestRoot $CurrentPath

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
