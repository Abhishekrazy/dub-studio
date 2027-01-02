# Code signing Dub Studio installers

## What v0.3.36 does

`scripts/build-windows.ps1` looks for a code-signing certificate in
`Cert:\CurrentUser\My` with subject `CN=Dub Studio (Self-Signed), O=Dub Studio`
and the Code Signing EKU (`1.3.6.1.5.5.7.3.3`). If none exists it creates a
self-signed RSA-3072 / SHA-256 code-signing certificate valid for five years with a
**non-exportable** private key (`-KeyExportPolicy NonExportable`).
The public certificate is exported to `certs/DubStudio-SelfSigned.cer`; the
private key stays in the certificate store and is never written to the repo.

The build then signs, in order, with Windows SDK `signtool.exe`:

1. `target/release/audio8-dub-app.exe`
2. the WiX MSI in `target/release/bundle/msi/`
3. the NSIS setup EXE in `target/release/bundle/nsis/`

Pass `-NoSign` to skip signing. If `signtool.exe` is not installed, the build
fails with a clear message unless `-NoSign` is given.

The certificate created for the v0.3.36 release has thumbprint:
`93DBCCA63FBDB3074B5B6C7FF7FFAFC3F6072C01`.

Its RSA private key is non-exportable (verified: `Export-PfxCertificate` fails with
`Cannot export non-exportable private key.`); only the public `.cer` is distributed.

## Making Windows trust it on a PC

Run once, as the user who will launch the installer:

```powershell
.\scripts\trust-self-signed.ps1
```

The script reads `certs\DubStudio-SelfSigned.cer`, checks its subject and expiry,
and adds it to the current user's `Root` and `TrustedPublisher` stores with
`certutil -user -addstore`. No administrator elevation is required. Afterwards:

```powershell
Get-AuthenticodeSignature '.\target\release\bundle\nsis\Dub Studio_0.3.36_x64-setup.exe'
```

should report `Status : Valid`. The installed app EXE, MSI and setup EXE carry
`CN=Dub Studio (Self-Signed), O=Dub Studio` as the signer.

If only the release assets were downloaded, put `DubStudio-SelfSigned.cer` and
`trust-self-signed.ps1` in the same folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\trust-self-signed.ps1
```

To remove the trust later, delete the certificate with matching thumbprint from
`Cert:\CurrentUser\Root` and `Cert:\CurrentUser\TrustedPublisher` (`certmgr.msc`).

## Important limits

- A self-signed certificate is **not a publicly trusted code-signing
  certificate**. Windows only recognizes `Dub Studio` as publisher after the
  public certificate is trusted on that PC. Other PCs will still say unknown
  publisher until they run the trust script (or the certificate is distributed
  and trusted there).
- Windows Defender SmartScreen uses cloud reputation and Microsoft's trusted
  root program. It can still show “Windows protected your PC” for a new
  self-signed installer, even where the Authenticode signature is `Valid`.
  Self-signing removes the unsigned status and gives the publisher a stable
  name after local trust; it does not buy SmartScreen reputation. For
  zero-warning downloads on arbitrary PCs, use a publicly trusted OV/EV
  code-signing certificate and build reputation, or distribute privately.
- The certificate is generated per build machine/user store. Rebuilding on a
  different PC creates a different certificate, so recipients must trust that
  PC's exported `.cer` (or you must share the same private-key-backed
  certificate securely). This repo never stores the private key.
