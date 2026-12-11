import argparse
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
from secrets import token_urlsafe
import subprocess
from time import monotonic, sleep

import httpx
import uvicorn

from .claims import DEFAULT_ROWS, Claims, generate
from .web import build_app


REPO = Path(__file__).resolve().parent.parent
DEFAULT_RUNTIME = REPO.parent / "internal" / "runtime"


@contextmanager
def server(runtime: Path, model: str, port: int, slots: int, key: str):
    executable = runtime / "llama" / "llama-server"
    weights = runtime / "models" / f"{model}.gguf"
    url = f"http://127.0.0.1:{port}"
    log_path = runtime / f"llama-{model}.log"
    command = [
        str(executable), "--model", str(weights), "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", str(2048 * slots), "--parallel", str(slots),
        "--threads", "3", "--threads-batch", "4", "--cont-batching", "--jinja",
    ]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, cwd=runtime,
            env={**os.environ, "LLAMA_API_KEY": key},
        )
        try:
            yield url, process, log_path
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def wait_ready(url, process, log):
    end = monotonic() + 90
    with httpx.Client(timeout=1.0, trust_env=False) as client:
        while monotonic() < end and process.poll() is None:
            try:
                if client.get(url + "/health").status_code == 200 and process.poll() is None:
                    return
            except httpx.HTTPError:
                pass
            sleep(0.25)
    raise RuntimeError(f"Local model failed to start. See {log}.")


def main():
    parser = argparse.ArgumentParser(description="Run Hospital Claims QA on this computer.")
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--work-dir", default=DEFAULT_RUNTIME, type=Path)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Row count for prepare.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-port", type=int, default=8770)
    parser.add_argument("--slots", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    runtime = args.work_dir.resolve()
    database = runtime / "claims.duckdb"
    if args.command == "prepare":
        generate(database, args.rows)
        print(Claims(database).overview())
        return
    if not 1024 <= args.port <= 65535 or not 1024 <= args.model_port <= 65534:
        parser.error("Use ports between 1024 and 65535.")
    if args.port in {args.model_port, args.model_port + 1}:
        parser.error("Choose distinct web and model ports.")
    if not database.exists():
        generate(database)
    key = token_urlsafe(32)
    with ExitStack() as stack:
        small = stack.enter_context(server(runtime, "small", args.model_port, args.slots, key))
        large = stack.enter_context(server(runtime, "large", args.model_port + 1, args.slots, key))
        wait_ready(*small)
        wait_ready(*large)
        uvicorn.run(build_app(runtime, small[0], large[0], key), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
