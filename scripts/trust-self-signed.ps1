# Trust the public Dub Studio self-signed code-signing certificate for the
# current Windows user only. Run this once on a PC where you want Windows to
# show "Dub Studio" as the verified publisher instead of "Unknown publisher".
param(
    [string]$CertificatePath = ""
)

$ErrorActionPreference = "Stop"
if (-not $CertificatePath) {
    $candidates = @(
        (Join-Path $PSScriptRoot "DubStudio-SelfSigned.cer"),
        (Join-Path (Split-Path -Parent $PSScriptRoot) "certs\DubStudio-SelfSigned.cer")
    )
    $CertificatePath = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $CertificatePath) {
        throw "DubStudio-SelfSigned.cer was not found next to this script or in ..\certs\. Pass -CertificatePath explicitly."
    }
}
$resolved = (Resolve-Path -LiteralPath $CertificatePath).Path
$cert = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2($resolved)
if ($cert.Subject -notlike "CN=Dub Studio (Self-Signed)*") {
    throw "Unexpected certificate subject: $($cert.Subject)"
}
if ($cert.NotAfter -le (Get-Date)) {
    throw "The Dub Studio certificate has expired ($($cert.NotAfter))."
}

Write-Host "Certificate: $($cert.Subject)"
Write-Host "Thumbprint:  $($cert.Thumbprint)"
Write-Host "Valid until: $($cert.NotAfter)"
Write-Host ""
Write-Host "Adding to current user's Trusted Root and Trusted Publishers stores..."

foreach ($store in @("Root", "TrustedPublisher")) {
    if (-not (Test-Path "Cert:\CurrentUser\$store\$($cert.Thumbprint)")) {
        & certutil.exe -user -addstore $store $resolved | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "certutil failed to add the certificate to CurrentUser\$store ($LASTEXITCODE)."
        }
    } else {
        Write-Host "Already trusted in CurrentUser\$store."
    }
}

Write-Host "Trusted. Windows should now recognize the publisher 'Dub Studio'."
Write-Host "To remove it later, delete this certificate from Cert:\CurrentUser\Root and Cert:\CurrentUser\TrustedPublisher (certmgr.msc)."
