import uvicorn
from app.main import app
import threading
import time
import requests

# Start server in background
def run_server():
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="error")

server_thread = threading.Thread(target=run_server, daemon=True)
server_thread.start()
time.sleep(3)

# Test endpoints
try:
    r = requests.get("http://localhost:8001/health", timeout=5)
    print(f"Health: {r.status_code} - {r.json()}")
    
    r = requests.get("http://localhost:8001/", timeout=5)
    print(f"Root: {r.status_code}")
    
    # Test video feed (just check it responds)
    r = requests.get("http://localhost:8001/video_feed", timeout=5, stream=True)
    print(f"Video feed: {r.status_code}, Content-Type: {r.headers.get('content-type')}")
    # Read a few bytes
    for chunk in r.iter_content(chunk_size=1024):
        if b"--frame" in chunk:
            print("MJPEG boundary detected ✓")
            break
except Exception as e:
    print(f"Error: {e}")