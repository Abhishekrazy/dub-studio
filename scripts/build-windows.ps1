# Build pure native Rust Dub Studio (.exe + .msi + setup .exe — zero WebView2).
#
#   .\scripts\build-windows.ps1            # .exe + .msi + setup .exe
#   .\scripts\build-windows.ps1 -NoBundle  # just the .exe, for a quick test

param(
    [switch]$NoBundle,
    [switch]$NoSign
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

    function Get-SignTool {
        $cmd = Get-Command signtool.exe -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        $kits = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin"
        if (Test-Path $kits) {
            $tool = Get-ChildItem $kits -Directory |
                Sort-Object { try { [version]$_.Name } catch { [version]"0.0" } } -Descending |
                ForEach-Object { Join-Path $_.FullName "x64\signtool.exe" } |
                Where-Object { Test-Path $_ } |
                Select-Object -First 1
            if ($tool) { return $tool }
        }
        return $null
    }

    $signingCert = $null
    $signtool = $null
    if (-not $NoSign) {
        $signtool = Get-SignTool
        if (-not $signtool) {
            throw "signtool.exe not found. Install the Windows SDK, or pass -NoSign to build unsigned."
        }
        $subject = "CN=Dub Studio (Self-Signed), O=Dub Studio"
        $signingCert = Get-ChildItem Cert:\CurrentUser\My |
            Where-Object {
                $_.Subject -eq $subject -and
                $_.HasPrivateKey -and
                $_.NotAfter -gt (Get-Date).AddDays(30) -and
                ($_.EnhancedKeyUsageList.ObjectId -contains "1.3.6.1.5.5.7.3.3")
            } |
            Sort-Object NotAfter -Descending |
            Select-Object -First 1
        if (-not $signingCert) {
            Write-Host "Creating self-signed code-signing certificate '$subject' in Cert:\CurrentUser\My ..."
            $signingCert = New-SelfSignedCertificate `
                -Type CodeSigningCert `
                -Subject $subject `
                -KeyUsage DigitalSignature `
                -KeyAlgorithm RSA `
                -KeyLength 3072 `
                -HashAlgorithm SHA256 `
                -KeyExportPolicy NonExportable `
                -CertStoreLocation "Cert:\CurrentUser\My" `
                -NotAfter (Get-Date).AddYears(5)
        }
        if (-not $signingCert) { throw "Could not create or find the Dub Studio self-signed certificate." }
        $certsDir = Join-Path $root "certs"
        New-Item -ItemType Directory -Force -Path $certsDir | Out-Null
        $cerPath = Join-Path $certsDir "DubStudio-SelfSigned.cer"
        Export-Certificate -Cert $signingCert -FilePath $cerPath -Force | Out-Null
        Write-Host "Code-signing certificate: $($signingCert.Subject) [$($signingCert.Thumbprint)]"
    }

    function Sign-DubFile([string]$PathToSign) {
        if ($NoSign) { return }
        & $signtool sign /fd SHA256 /sha1 $signingCert.Thumbprint /d "Dub Studio" $PathToSign
        if ($LASTEXITCODE -ne 0) { throw "signtool sign failed for $PathToSign ($LASTEXITCODE)" }
        $sig = Get-AuthenticodeSignature -FilePath $PathToSign
        Write-Host "Signed: $PathToSign [$($sig.Status)]"
        if ($sig.Status -ne "Valid") {
            Write-Host "  Note: signature is embedded, but this PC has not trusted the self-signed certificate yet."
            Write-Host "  Run scripts\trust-self-signed.ps1 once to make the chain valid on this PC."
        }
    }

    Sign-DubFile $exe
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
        Sign-DubFile $msiOut
        Write-Host "MSI: $msiOut"
    }

    if (Test-Path $makensis) {
        $nsisOut = "$nsisDir\Dub Studio_${ver}_x64-setup.exe"
        & $makensis /V2 "/DVERSION=$ver" "/DEXEPATH=$exe" "/DICONPATH=$root\icons\icon.ico" "/DOUTFILE=$nsisOut" "$root\installer\setup.nsi"
        if ($LASTEXITCODE -ne 0) { throw "makensis.exe failed ($LASTEXITCODE)" }
        Sign-DubFile $nsisOut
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
