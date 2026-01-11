# sony_cli.py
import subprocess
import threading
import queue
import re
import time
import glob
import os
from pathlib import Path
from datetime import datetime
from typing import Optional

class SonyCLIError(Exception):
    pass


class SonyRemoteCLI:
    def __init__(self, exe_path: str, timeout_sec: int = 40, download_dir: str = "."):
        """
        exe_path: path to RemoteCli.exe built from Sony SDK samples
        download_dir: directory where RemoteCli.exe saves captured images
        """
        self.exe_path = exe_path
        self.timeout_sec = timeout_sec
        self.download_dir = Path(download_dir)
        self.process: Optional[subprocess.Popen] = None
        self.output_queue = queue.Queue()
        self.reader_thread: Optional[threading.Thread] = None
        self._running = False

    def start(self):
        """Start the RemoteCli process and wait for the main menu."""
        if self.process is not None:
            return

        self.download_dir.mkdir(parents=True, exist_ok=True)

        self.process = subprocess.Popen(
            [self.exe_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(self.download_dir)  # so JPGs land here
        )

        self._running = True
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()

        # Wait until we see the "(x) Exit" menu line or timeout
        start_time = time.time()
        while True:
            if time.time() - start_time > self.timeout_sec:
                self.stop()
                raise SonyCLIError("Timeout waiting for RemoteCli menu")

            try:
                line = self.output_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # print("CLI:", line.strip())  # debug
            if "(x) Exit" in line:
                # menu ready
                break

    def _reader_loop(self):
        assert self.process is not None
        for line in iter(self.process.stdout.readline, ""):
            self.output_queue.put(line)
        self._running = False

    def stop(self):
        """Tell the CLI to exit and clean up."""
        if self.process is None:
            return
        try:
            if self.process.stdin:
                self.process.stdin.write("x\n")
                self.process.stdin.flush()
        except Exception:
            pass
        try:
            self.process.terminate()
        except Exception:
            pass
        self.process = None
        self._running = False

    def _send_command(self, cmd: str):
        if not self.process or not self.process.stdin:
            raise SonyCLIError("CLI process not running")
        self.process.stdin.write(cmd + "\n")
        self.process.stdin.flush()

    def take_picture_and_download(self) -> Path:
        """
        Trigger a capture via CLI (menu option 4) and wait for download.
        Returns the path to the newest JPG file.
        """
        if not self._running:
            raise SonyCLIError("CLI not running")

        # Before capture, remember existing JPG files
        before_files = set(self._list_jpg_files())

        # Send "4" = "Take picture" (like in the reference script)
        self._send_command("4")

        start_time = time.time()
        download_confirmed = False

        while True:
            if time.time() - start_time > self.timeout_sec:
                # try to back out
                try:
                    self._send_command("0")
                    time.sleep(0.2)
                    self._send_command("x")
                except Exception:
                    pass
                raise SonyCLIError("Timeout waiting for download confirmation")

            try:
                line = self.output_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            # print("CLI:", line.strip())  # debug

            if re.search(r"Download confirmed\. Proceeding", line):
                download_confirmed = True
                break
            elif "A connection failed" in line:
                raise SonyCLIError("Camera not ready (connection failed)")
            elif "Download timed out" in line:
                raise SonyCLIError("Download timed out")

        if not download_confirmed:
            raise SonyCLIError("Did not receive download confirmation")

        # Find the newest JPG that wasn't there before
        after_files = set(self._list_jpg_files())
        new_files = list(after_files - before_files)
        if not new_files:
            # Fallback: just pick newest JPG overall
            jpgs = self._list_jpg_files()
            if not jpgs:
                raise SonyCLIError("No JPGs found after capture")
            latest = max(jpgs, key=os.path.getmtime)
            return latest

        # If multiple new files, pick the most recently modified
        latest = max(new_files, key=os.path.getmtime)
        return latest

    def _list_jpg_files(self):
        return [Path(p) for p in glob.glob(str(self.download_dir / "*.JPG"))]


# Convenience function for one-shot usage
def capture_still(exe_path: str, download_dir: str = ".") -> Path:
    cli = SonyRemoteCLI(exe_path=exe_path, download_dir=download_dir)
    try:
        cli.start()
        img_path = cli.take_picture_and_download()
        return img_path
    finally:
        cli.stop()
