import uvicorn
from app.main import app
import threading
import time
import requests
import sys

sys.argv = ["app.main", "--source", "/home/christoper/vision-aerea-movilidad/test_video.mp4"]

def run_server():
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="error")

server_thread = threading.Thread(target=run_server, daemon=True)
server_thread.start()
time.sleep(4)

try:
    r = requests.get("http://localhost:8001/health", timeout=5)
    print(f"Health: {r.status_code} - {r.json()}")
    
    r = requests.get("http://localhost:8001/video_feed", timeout=5, stream=True)
    print(f"Video feed: {r.status_code}, Content-Type: {r.headers.get('content-type')}")
    for chunk in r.iter_content(chunk_size=1024):
        if b"--frame" in chunk:
            print("MJPEG boundary detected ✓")
            break
except Exception as e:
    print(f"Error: {e}")