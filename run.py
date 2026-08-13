import os
import subprocess
import time

port = os.environ.get("PORT", "7860")

backend = subprocess.Popen([
    "uvicorn",
    "api.main:app",
    "--host",
    "0.0.0.0",
    "--port",
    "8000"
])

time.sleep(3)

frontend = subprocess.Popen([
    "python",
    "-m",
    "app.gradio_app"
])

try:
    frontend.wait()
finally:
    backend.terminate()