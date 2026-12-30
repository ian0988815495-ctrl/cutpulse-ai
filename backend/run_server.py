"""CutPulse AI (精剪 AI Studio) 統一啟動入口。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import uvicorn  # noqa: E402


def main() -> None:
    host = os.getenv("CUTPULSE_HOST", "0.0.0.0")
    port = int(os.getenv("CUTPULSE_PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
