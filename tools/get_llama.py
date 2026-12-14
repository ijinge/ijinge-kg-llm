import requests, hashlib, zipfile, time
from pathlib import Path

root = Path("models/llama")
root.mkdir(exist_ok=True, parents=True)
for name, digest in [
    (
        "llama-b7550-bin-win-cuda-12.4-x64.zip",
        "80ffefb284575d00c33fd8d075571f84539ed96a13fcaf1eba11fcbcad8c3666",
    ),
    (
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
        "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    ),
]:
    p = root / name
    for attempt in range(3):
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == digest:
            break
        try:
            with requests.get(
                "https://github.com/ggml-org/llama.cpp/releases/download/b7550/" + name,
                stream=True,
                timeout=60,
            ) as r:
                r.raise_for_status()
                with p.open("wb") as f:
                    for data in r.iter_content(262144):
                        f.write(data)
        except requests.RequestException as e:
            print(type(e).__name__, str(e)[:60], flush=True)
            time.sleep(4)
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
    with zipfile.ZipFile(p) as z:
        z.extractall(root)
    print(name, "verified", flush=True)
