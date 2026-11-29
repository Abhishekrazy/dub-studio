"""Download and unpack a static ffmpeg build to J: (curl/Invoke-WebRequest are broken on this box; urllib works)."""
import os
import shutil
import urllib.request
import zipfile

ROOT = r"J:\Audio8-TTS"
DEST = os.path.join(ROOT, "ffmpeg")
ZIP = os.path.join(ROOT, "ffmpeg-release-essentials.zip")
URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"

if os.path.isfile(os.path.join(DEST, "bin", "ffmpeg.exe")):
    print("ffmpeg already present")
else:
    if not os.path.isfile(ZIP) or os.path.getsize(ZIP) < 10_000_000:
        print(f"downloading {URL} ...", flush=True)
        with urllib.request.urlopen(URL, timeout=300) as r, open(ZIP, "wb") as f:
            shutil.copyfileobj(r, f)
        print(f"downloaded {os.path.getsize(ZIP)/1e6:.1f} MB", flush=True)

    print("extracting ...", flush=True)
    with zipfile.ZipFile(ZIP) as z:
        names = z.namelist()
        inner = [n for n in names if n.endswith("bin/ffmpeg.exe")]
        if not inner:
            raise RuntimeError("ffmpeg.exe not found in archive")
        prefix = inner[0].split("bin/ffmpeg.exe")[0]
        if os.path.isdir(DEST):
            shutil.rmtree(DEST)
        for n in names:
            if n.startswith(prefix):
                rel = n[len(prefix):]
                if not rel:
                    continue
                target = os.path.join(DEST, rel.replace("/", os.sep))
                if n.endswith("/"):
                    os.makedirs(target, exist_ok=True)
                else:
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with z.open(n) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)
    os.remove(ZIP)

for exe in ("ffmpeg.exe", "ffprobe.exe"):
    p = os.path.join(DEST, "bin", exe)
    print(f"{exe}: {'OK ' if os.path.isfile(p) else 'MISSING'} {p}")
    if not os.path.isfile(p):
        raise SystemExit(1)
