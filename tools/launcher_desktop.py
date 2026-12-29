"""Run the API and Streamlit interface together."""

import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wait_until_ready(url: str, process: subprocess.Popen, timeout: int = 60) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Service exited before it was ready: {url}")
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.5)
    raise RuntimeError(f"Service did not become ready: {url}")


def main() -> None:
    processes = []
    try:
        backend = subprocess.Popen([
            sys.executable, "-m", "uvicorn", "api.learning_path_api:app",
            "--host", "127.0.0.1", "--port", "8000",
        ], cwd=ROOT)
        processes.append(backend)
        wait_until_ready("http://127.0.0.1:8000/health", backend)
        frontend = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run",
            str(ROOT / "interface" / "streamlit_frontend.py"),
            "--server.headless=true", "--server.port=8501",
            "--browser.gatherUsageStats=false",
        ], cwd=ROOT)
        processes.append(frontend)
        wait_until_ready("http://127.0.0.1:8501/_stcore/health", frontend)
        webbrowser.open("http://127.0.0.1:8501")
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    main()
