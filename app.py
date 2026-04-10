"""
HuggingFace Spaces entry point.
This file is required for HF Spaces to run the server.
"""

import os
import subprocess
import sys

def main():
    """Start the FastAPI server for HF Spaces."""
    port = int(os.environ.get("PORT", 8080))
    host = os.environ.get("HOST", "0.0.0.0")

    # Run uvicorn server
    cmd = [
        sys.executable, "-m", "uvicorn",
        "server:app",
        "--host", host,
        "--port", str(port),
        "--factory",
    ]

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
