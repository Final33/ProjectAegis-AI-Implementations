import cv2
import numpy as np
import threading
import time
from typing import Generator, Optional, Dict, Any
from contextlib import asynccontextmanager
from enum import Enum

from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn


class Config:
    CAMERA_INDEX = 0
    FRAME_WIDTH = 256
    FRAME_HEIGHT = 192
    JPEG_QUALITY = 80
    TARGET_FPS = 30
    SERVER_HOST = "0.0.0.0"
    SERVER_PORT = 8000


class FeedType(str, Enum):
    RAW = "raw"
    THERMAL = "thermal"
    EDGE = "edge"


class CameraManager:
    _instance: Optional['CameraManager'] = None
    _lock = threading.Lock()
    
    def __new__(cls) -> 'CameraManager':
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        self._running = False
        self._capture_thread: Optional[threading.Thread] = None
        self._initialized = True
        self._last_capture_time = 0
        
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    
    def start(self) -> bool:
        if self._running:
            return True
        
        self._cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        
        if not self._cap.isOpened():
            try:
                self._cap = cv2.VideoCapture(Config.CAMERA_INDEX, cv2.CAP_V4L2)
            except:
                pass
        
        if not self._cap.isOpened():
            print("[ERROR] Failed to open camera")
            return False
        
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        try:
            self._cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        except:
            pass
        
        self._running = True
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()
        
        print(f"[INFO] Camera started: {Config.FRAME_WIDTH}x{Config.FRAME_HEIGHT}")
        return True
    
    def stop(self):
        self._running = False
        if self._capture_thread:
            self._capture_thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
            self._cap = None
        print("[INFO] Camera stopped")
    
    def _capture_loop(self):
        frame_delay = 1.0 / Config.TARGET_FPS
        
        while self._running:
            start = time.time()
            
            if self._cap and self._cap.isOpened():
                ret, frame = self._cap.read()
                if ret:
                    with self._frame_lock:
                        self._frame = frame
                        self._last_capture_time = time.time()
            
            elapsed = time.time() - start
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)
    
    def get_raw_frame(self) -> Optional[np.ndarray]:
        with self._frame_lock:
            return self._frame.copy() if self._frame is not None else None
    
    def get_processed_frame(self, feed_type: FeedType) -> Optional[np.ndarray]:
        raw = self.get_raw_frame()
        if raw is None:
            return None
        
        # handle thermal camera format
        if raw.shape[0] > 200 and len(raw.shape) == 3 and raw.shape[2] >= 2:
            try:
                raw_16 = (raw[192:, :, 1].astype(np.uint16) << 8) + raw[192:, :, 0].astype(np.uint16)
                temp_map = (raw_16 / 64.0) - 273.15
                norm = cv2.normalize(temp_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                gray = self._clahe.apply(norm)
            except:
                gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if len(raw.shape) == 3 else raw
                gray = self._clahe.apply(gray)
        else:
            gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if len(raw.shape) == 3 else raw
            gray = self._clahe.apply(gray)
        
        if feed_type == FeedType.RAW:
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        
        elif feed_type == FeedType.THERMAL:
            return cv2.applyColorMap(gray, cv2.COLORMAP_MAGMA)
        
        elif feed_type == FeedType.EDGE:
            heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_MAGMA)
            edges = cv2.Canny(gray, 50, 120)
            result = heatmap.copy()
            result[edges > 0] = [255, 255, 0]
            return result
        
        return None
    
    @property
    def is_active(self) -> bool:
        return self._running and self._cap is not None and self._cap.isOpened()


camera = CameraManager()


def generate_mjpeg(feed_type: FeedType) -> Generator[bytes, None, None]:
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, Config.JPEG_QUALITY]
    frame_delay = 1.0 / Config.TARGET_FPS
    
    while True:
        start = time.time()
        
        frame = camera.get_processed_frame(feed_type)
        
        if frame is not None:
            ret, buffer = cv2.imencode('.jpg', frame, encode_params)
            if ret:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + 
                    buffer.tobytes() + 
                    b'\r\n'
                )
        
        elapsed = time.time() - start
        if elapsed < frame_delay:
            time.sleep(frame_delay - elapsed)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[INFO] Starting Camera Stream API...")
    camera.start()
    yield
    print("[INFO] Shutting down...")
    camera.stop()


app = FastAPI(
    title="Camera Stream API",
    description="Live camera streaming for Jetson Nano Orin",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "camera": "active" if camera.is_active else "inactive",
        "timestamp": time.time()
    }


@app.get("/feeds")
async def list_feeds() -> Dict[str, Any]:
    return {
        "feeds": [
            {"type": "raw", "endpoint": "/video/raw", "description": "Raw camera feed"},
            {"type": "thermal", "endpoint": "/video/thermal", "description": "Colorized thermal (MAGMA)"},
            {"type": "edge", "endpoint": "/video/edge", "description": "Edge detection overlay"},
        ]
    }


@app.get("/video/raw")
async def video_raw():
    return StreamingResponse(
        generate_mjpeg(FeedType.RAW),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/video/thermal")
async def video_thermal():
    return StreamingResponse(
        generate_mjpeg(FeedType.THERMAL),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/video/edge")
async def video_edge():
    return StreamingResponse(
        generate_mjpeg(FeedType.EDGE),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    print("=" * 60)
    print("  Camera Stream API for Jetson Nano Orin")
    print("=" * 60)
    print(f"\nServer starting on http://{Config.SERVER_HOST}:{Config.SERVER_PORT}")
    print("\nAvailable endpoints:")
    print(f"  • http://localhost:{Config.SERVER_PORT}/video/raw     - Raw feed")
    print(f"  • http://localhost:{Config.SERVER_PORT}/video/thermal - Thermal colorized")
    print(f"  • http://localhost:{Config.SERVER_PORT}/video/edge    - Edge detection")
    print(f"  • http://localhost:{Config.SERVER_PORT}/health        - Health check")
    print(f"  • http://localhost:{Config.SERVER_PORT}/feeds         - List feeds")
    print("\nPress Ctrl+C to stop\n")
    
    uvicorn.run(
        app,
        host=Config.SERVER_HOST,
        port=Config.SERVER_PORT,
        log_level="info"
    )
