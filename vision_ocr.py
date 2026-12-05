"""Read words and their positions with the local Windows OCR engine."""

import base64
import io
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Word:
    text: str
    x: float
    y: float
    w: float
    h: float

    @property
    def center(self):
        return self.x + self.w / 2, self.y + self.h / 2


class WindowsOCR:
    def __init__(self):
        worker = Path(__file__).with_name("windows_ocr.ps1")
        self.process = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-Command", worker.read_text(encoding="utf-8-sig")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            encoding="utf-8", bufsize=1,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        self.process.wait()
        self.process.stdout.close()

    def read(self, image):
        buffer = io.BytesIO()
        image.save(buffer, format='PNG', compress_level=1)
        request = base64.b64encode(buffer.getbuffer()).decode('ascii')
        self.process.stdin.write(json.dumps(request) + "\n")
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError("The Windows OCR process exited before returning text.")
        data = json.loads(response)
        if "error" in data:
            raise RuntimeError(data["error"])
        return [Word(**word) for word in data["words"]]
