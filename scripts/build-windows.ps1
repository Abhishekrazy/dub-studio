# Build pure native Rust Dub Studio (.exe + .msi + setup .exe — zero WebView2).
#
#   .\scripts\build-windows.ps1            # .exe + .msi + setup .exe
#   .\scripts\build-windows.ps1 -NoBundle  # just the .exe, for a quick test

param(
    [switch]$NoBundle
)

$ErrorActionPreference = "Continue"
# cargo / candle / makensis write progress to stderr. Under "Stop" (and on
# Windows PowerShell 5.1) the first stderr line aborts the build, so the script
# keeps going and checks $LASTEXITCODE after every native call instead.
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $root
try {
    $toml = Get-Content "$root\Cargo.toml" -Raw
    if ($toml -match 'version\s*=\s*"([^"]+)"') { $ver = $Matches[1] } else { $ver = "0.3.0" }

    & cargo build --release 2>&1 | ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed ($LASTEXITCODE)" }

    $exe = "$root\target\release\audio8-dub-app.exe"
    if ($NoBundle) {
        Write-Host "`nBinary: $exe"
        exit 0
    }

    $msiDir = "$root\target\release\bundle\msi"
    $nsisDir = "$root\target\release\bundle\nsis"
    New-Item -ItemType Directory -Force -Path $msiDir, $nsisDir | Out-Null

    $candle = "$env:LOCALAPPDATA\tauri\WixTools314\candle.exe"
    $light = "$env:LOCALAPPDATA\tauri\WixTools314\light.exe"
    $makensis = "$env:LOCALAPPDATA\tauri\NSIS\Bin\makensis.exe"

    if ((Test-Path $candle) -and (Test-Path $light)) {
        $wixObj = "$root\target\release\bundle\main.wixobj"
        & $candle -nologo -arch x64 -ext WixUIExtension "-dVersion=$ver" "-dExePath=$exe" "-dIconPath=$root\icons\icon.ico" -out $wixObj "$root\installer\main.wxs"
        if ($LASTEXITCODE -ne 0) { throw "candle.exe failed ($LASTEXITCODE)" }
        $msiOut = "$msiDir\Dub Studio_${ver}_x64_en-US.msi"
        & $light -nologo -ext WixUIExtension -cultures:en-us -loc "$root\installer\locale.wxl" -out $msiOut $wixObj
        if ($LASTEXITCODE -ne 0) { throw "light.exe failed ($LASTEXITCODE)" }
        Write-Host "MSI: $msiOut"
    }

    if (Test-Path $makensis) {
        $nsisOut = "$nsisDir\Dub Studio_${ver}_x64-setup.exe"
        & $makensis /V2 "/DVERSION=$ver" "/DEXEPATH=$exe" "/DICONPATH=$root\icons\icon.ico" "/DOUTFILE=$nsisOut" "$root\installer\setup.nsi"
        if ($LASTEXITCODE -ne 0) { throw "makensis.exe failed ($LASTEXITCODE)" }
        Write-Host "NSIS: $nsisOut"
    }

    Write-Host "`nLatest v$ver Installers:"
    Get-ChildItem "$root\target\release\bundle" -Recurse -File -Include "*${ver}*.msi", "*${ver}*.exe" |
        Select-Object @{ n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } }, FullName |
        Format-Table -AutoSize
}
finally {
    Pop-Location
}
