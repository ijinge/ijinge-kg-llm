"""Launch a loopback-only, private llama.cpp subprocess for one experiment."""

import argparse, subprocess, time, socket
from contextlib import contextmanager
from pathlib import Path
import requests
from .views import generate, port, cache
from .data import read, key
from .progress import report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["webqsp", "cwq", "domain"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--gpu-layers", type=int, default=99)
    p.add_argument(
        "--check-cache",
        action="store_true",
        help="Exit 3 when view generation is required.",
    )
    a = p.parse_args()
    tasks = [("train", a.limit), ("validation", a.eval_limit)]
    if a.include_test:
        tasks.append(("test", a.eval_limit))

    def complete(split, n):
        have = cache(a.name, split)
        return all(
            have.get(key(q), {}).get("valid") for q in read(a.name, split, n, True)
        )

    report(f"Checking view cache for {a.name}")
    if all(complete(split, n) for split, n in tasks):
        print("Reusing local views", a.name)
        return
    if a.check_cache:
        print("Views needed:", a.name)
        raise SystemExit(3)
    with server(a.name, a.gpu_layers):
        generate(a.name, "train", a.limit)
        generate(a.name, "validation", a.eval_limit)
        if a.include_test:
            generate(a.name, "test", a.eval_limit)


@contextmanager
def server(name, gpu_layers=99, context=2048):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port()))
    model = next(Path("models/qwen").glob("*00001*.gguf"))
    import shutil, os

    binary = (
        "models/llama/llama-server.exe"
        if os.name == "nt"
        else (shutil.which("llama-server") or "models/llama/llama-server")
    )
    exe = Path(os.environ.get("LLAMA_SERVER") or binary)
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise SystemExit(
            f"Missing executable {exe}. Run bash scripts/ensure_llama.sh or set LLAMA_SERVER."
        )
    exe = exe.resolve(strict=True)
    Path("logs").mkdir(exist_ok=True)
    cmd = [
        str(exe),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port()),
        "-c",
        str(context),
        "-np",
        "1",
        "-ngl",
        str(gpu_layers),
        "--no-webui",
    ]
    s = requests.Session()
    s.trust_env = False
    report(f"Starting Qwen, see logs/llama-{name}.log")
    with open(f"logs/llama-{name}.log", "w") as f:
        proc = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("check logs/llama-*.log")
                try:
                    if s.get(f"http://127.0.0.1:{port()}/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("server not ready")
            yield s, f"http://127.0.0.1:{port()}/v1/chat/completions"
        finally:
            s.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)


if __name__ == "__main__":
    main()
