"""Windows desktop shell and bundled service entry point."""

from __future__ import annotations

import html
import json
import multiprocessing
import os
from pathlib import Path
import runpy
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
TITLE = "Learning Path"


def profile_directory() -> Path:
    return Path(os.environ["LOCALAPPDATA"]) / "LearningPath"


def prepare_profile(profile: Path) -> None:
    profile.mkdir(parents=True, exist_ok=True)
    (profile / "logs").mkdir(exist_ok=True)
    if not (profile / ".env").exists():
        shutil.copyfile(ROOT / ".env.example", profile / ".env")


def connect_output(profile: Path) -> None:
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, (profile / "logs" / f"process-{os.getpid()}.log").open(
                "a", encoding="utf-8", buffering=1,
            ))


def available_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def worker_command(*arguments: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, *arguments]
    return [sys.executable, str(Path(__file__).resolve()), *arguments]


class Services:
    def __init__(self, profile: Path):
        self.profile = profile
        self.processes: list[subprocess.Popen] = []
        self.logs = []
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.api_port = available_port()
        self.ui_port = available_port()
        while self.ui_port == self.api_port:
            self.ui_port = available_port()

    def start_worker(self, role: str, port: int) -> subprocess.Popen:
        environment = os.environ.copy()
        environment["LEARNING_PATH_API_URL"] = f"http://127.0.0.1:{self.api_port}"
        with self.lock:
            if self.stopped.is_set():
                raise RuntimeError("Application was closed during startup.")
            log = (self.profile / "logs" / f"{role}.log").open("a", encoding="utf-8")
            self.logs.append(log)
            process = subprocess.Popen(
                worker_command(f"--{role}", str(port), str(self.profile)),
                cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self.processes.append(process)
            return process

    def wait_for(self, url: str, process: subprocess.Popen) -> None:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and not self.stopped.is_set():
            if process.poll() is not None:
                raise RuntimeError(f"A service stopped during startup. See {self.profile / 'logs'}.")
            try:
                with urllib.request.urlopen(url, timeout=1) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                self.stopped.wait(0.3)
        raise RuntimeError("Application startup was cancelled or timed out.")

    def start(self) -> str:
        backend = self.start_worker("backend", self.api_port)
        self.wait_for(f"http://127.0.0.1:{self.api_port}/health", backend)
        frontend = self.start_worker("frontend", self.ui_port)
        self.wait_for(f"http://127.0.0.1:{self.ui_port}/_stcore/health", frontend)
        return f"http://127.0.0.1:{self.ui_port}"

    def stop(self) -> None:
        with self.lock:
            self.stopped.set()
            for process in reversed(self.processes):
                if process.poll() is None:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW,
                        )
                    else:
                        process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            for log in self.logs:
                log.close()


def run_backend(port: int, profile: Path) -> None:
    from dotenv import load_dotenv
    import uvicorn

    load_dotenv(profile / ".env")
    from api import learning_path_api as api

    api.RECOMMENDATION_OUTPUT_DIR = profile / "outputs" / "recommendations"
    api.PATH_OUTPUT_DIR = profile / "outputs" / "branched_paths"
    uvicorn.run(api.app, host="127.0.0.1", port=port, log_config=None)


def run_frontend(port: int, profile: Path) -> None:
    from dotenv import load_dotenv
    from streamlit.web import cli

    load_dotenv(profile / ".env")
    sys.argv = [
        "streamlit", "run", str(ROOT / "interface" / "streamlit_frontend.py"),
        "--server.address=127.0.0.1", f"--server.port={port}",
        "--server.headless=true", "--global.developmentMode=false",
        "--browser.gatherUsageStats=false", "--server.fileWatcherType=none",
    ]
    cli.main()


def status_page(message: str) -> str:
    return ('<html><body style="background:#f7f8fa;color:#183048;font-family:Segoe UI;'
            'padding:64px"><h1>Learning Path</h1><p>' + html.escape(message) + '</p></body></html>')


def run_desktop(profile: Path, test_report: Path | None = None) -> None:
    import webview
    from webview.menu import Menu, MenuAction

    services = Services(profile)
    window = webview.create_window(
        TITLE, html=status_page("Starting your learning workspace…"),
        width=1280, height=850, min_size=(900, 650), hidden=test_report is not None,
    )
    window.events.closed += services.stop

    def load_application() -> None:
        try:
            address = services.start()
            if not services.stopped.is_set():
                window.load_url(address)
            if test_report is not None:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    content = window.evaluate_js("document.body.innerText") or ""
                    if "Backend connecté" in content and "Concepts déjà connus" in content:
                        test_report.write_text(json.dumps({"status": "passed", "native_window": "passed", "connected_interface": "passed"}), encoding="utf-8")
                        window.destroy()
                        return
                    if "Backend inaccessible" in content or "Traceback" in content:
                        raise RuntimeError(content)
                    time.sleep(0.5)
                raise RuntimeError("The desktop interface did not finish rendering.")
            while not services.stopped.wait(1):
                if any(process.poll() is not None for process in services.processes):
                    raise RuntimeError(f"A service stopped. Restart the app or inspect {profile / 'logs'}.")
        except Exception as exc:
            traceback.print_exc()
            if test_report is not None:
                test_report.write_text(json.dumps({"status": "failed", "error": str(exc)}), encoding="utf-8")
                window.destroy()
            if not services.stopped.is_set():
                window.load_html(status_page(str(exc)))
            services.stop()

    try:
        webview.start(
            load_application, gui="edgechromium", private_mode=True,
            menu=[Menu("Application", [
                MenuAction("Settings and output folder", lambda: os.startfile(str(profile))),
                MenuAction("Exit", window.destroy),
            ])],
        )
    finally:
        services.stop()


def self_test(report: Path) -> None:
    import tempfile

    os.environ["OPENAI_API_KEY"] = ""
    os.environ["TAVILY_API_KEY"] = ""
    with tempfile.TemporaryDirectory() as temporary:
        profile = Path(temporary)
        prepare_profile(profile)
        services = Services(profile)
        try:
            url = services.start()
            with urllib.request.urlopen(url, timeout=10) as response:
                assert response.status == 200
                assert b"<html" in response.read().lower()
            runpy.run_path(str(ROOT / "tools" / "smoke_test.py"), run_name="__main__")
            report.write_text(json.dumps({"status": "passed", "frontend": "passed", "ranking": "passed"}), encoding="utf-8")
        finally:
            services.stop()


def main() -> None:
    arguments = sys.argv[1:]
    if arguments and arguments[0].endswith(".py"):
        for name, descriptor in (("stdout", 1), ("stderr", 2)):
            if getattr(sys, name) is None:
                try:
                    stream = os.fdopen(os.dup(descriptor), "w", encoding="utf-8", buffering=1)
                except OSError:
                    stream = open(os.devnull, "w", encoding="utf-8")
                setattr(sys, name, stream)
        script = Path(arguments[0]).resolve()
        if not script.is_relative_to(ROOT / "scripts"):
            raise ValueError("Only packaged recommendation scripts may run as workers.")
        sys.argv = [str(script), *arguments[1:]]
        runpy.run_path(str(script), run_name="__main__")
        return
    if arguments and arguments[0] in {"--self-test", "--window-test"}:
        report = Path(arguments[1]).resolve()
        report.parent.mkdir(parents=True, exist_ok=True)
        connect_output_for_test = report.parent
        prepare_profile(connect_output_for_test)
        connect_output(connect_output_for_test)
        try:
            if arguments[0] == "--window-test":
                os.environ["OPENAI_API_KEY"] = ""
                os.environ["TAVILY_API_KEY"] = ""
                run_desktop(connect_output_for_test, report)
            else:
                self_test(report)
        except Exception:
            report.write_text(json.dumps({"status": "failed", "error": traceback.format_exc()}), encoding="utf-8")
            raise
        return
    profile = Path(arguments[2]) if arguments else profile_directory()
    prepare_profile(profile)
    connect_output(profile)
    if arguments and arguments[0] == "--backend":
        run_backend(int(arguments[1]), profile)
    elif arguments and arguments[0] == "--frontend":
        run_frontend(int(arguments[1]), profile)
    else:
        run_desktop(profile)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except Exception:
        traceback.print_exc()
        if len(sys.argv) == 1 and os.name == "nt":
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                0, "Learning Path could not start. Check the logs in your local LearningPath folder. "
                "The desktop window requires Microsoft Edge WebView2 Runtime.", TITLE, 0x10,
            )
        raise SystemExit(1)
