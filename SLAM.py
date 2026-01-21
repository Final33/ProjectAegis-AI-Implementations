"""
Enhanced 3D Thermal SLAM with Real-Time Point Cloud Mapping & FastAPI Streaming
=============================================================================
A production-grade monocular thermal SLAM system with:
- Visual odometry using Lucas-Kanade optical flow
- 3D point triangulation from camera motion
- Persistent point cloud accumulation with outlier filtering
- Dual-window visualization (Live Camera + 3D Map)
- Temperature-encoded colors for 3D points
- FastAPI MJPEG streaming for remote monitoring

Uses OpenCV for 2D display and Matplotlib for stable 3D visualization.
"""

import cv2
import numpy as np
import time
import threading
import multiprocessing
import queue
import sys
import os
from typing import Generator, Optional

# FastAPI Imports (optional)
try:
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

# Set multiprocessing start method
if sys.platform != 'win32':
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

# Matplotlib for 3D visualization (stable across platforms)
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# GPU/CUDA availability check
print("[INFO] Checking GPU availability...")
try:
    import torch
    HAS_TORCH = True
    if torch.cuda.is_available():
        CUDA_DEVICE = 'cuda:0'
        gpu_name = torch.cuda.get_device_name(0)
        print("\n" + "=" * 60)
        print(f"  [STATUS] HARDWARE ACCELERATION: ENABLED (GPU)")
        print(f"  [DEVICE] {gpu_name}")
        print(f"  [CUDA  ] v{torch.version.cuda}")
        print("=" * 60 + "\n")
    else:
        CUDA_DEVICE = 'cpu'
        print("\n" + "!" * 60)
        print("  [STATUS] HARDWARE ACCELERATION: DISABLED (CPU ONLY)")
        print("  [WARN  ] Performance will be limited.")
        print("!" * 60 + "\n")
except ImportError:
    HAS_TORCH = False
    CUDA_DEVICE = 'cpu'
    print("\n" + "!" * 60)
    print("  [STATUS] PYTORCH NOT FOUND")
    print("  [WARN  ] Running in CPU-only mode.")
    print("!" * 60 + "\n")


# Global running flag
running = True


# =============================================================================
# GLOBAL STREAMING STATE (for FastAPI)
# =============================================================================
_streaming_frames = {"raw": None, "thermal": None, "edge": None, "fused": None}
_streaming_lock = threading.Lock()

def update_streaming_frame(feed_type: str, frame: np.ndarray):
    """Update a specific feed for the MJPEG stream."""
    if frame is not None:
        with _streaming_lock:
            _streaming_frames[feed_type] = frame.copy()


# =============================================================================
# TEMPERATURE TO COLOR MAPPING
# =============================================================================
def temperature_to_rgb(temp, temp_min=20.0, temp_max=40.0):
    """
    Maps temperature values to RGB colors using the Magma colormap.
    Returns normalized RGB values (0-1) for visualization.
    """
    normalized = np.clip((temp - temp_min) / (temp_max - temp_min), 0, 1)
    color_bgr = cv2.applyColorMap(
        np.array([[int(normalized * 255)]], dtype=np.uint8),
        cv2.COLORMAP_MAGMA
    )[0, 0]
    return color_bgr[::-1] / 255.0


def batch_temperature_to_rgb(temps, temp_min=20.0, temp_max=40.0):
    """Vectorized temperature to RGB conversion for multiple points."""
    if len(temps) == 0:
        return np.empty((0, 3))
    normalized = np.clip((temps - temp_min) / (temp_max - temp_min), 0, 1)
    indices = (normalized * 255).astype(np.uint8)
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_MAGMA)
    colors_bgr = lut[indices, 0]
    return colors_bgr[:, ::-1] / 255.0


# =============================================================================
# 3D POINT CLOUD MANAGER
# =============================================================================
class PointCloudManager:
    """
    Manages the accumulating 3D point cloud from triangulated features.
    Handles outlier removal, downsampling, and visualization updates.
    """
    def __init__(self, max_points=50000):
        self.max_points = max_points
        
        # Point storage
        self.points = np.empty((0, 3), dtype=np.float64)
        self.colors = np.empty((0, 3), dtype=np.float64)
        self.temperatures = np.empty((0,), dtype=np.float64)
        
        # Statistics
        self.point_count = 0
    
    def add_points(self, new_points, new_temps, temp_min=20.0, temp_max=40.0):
        """
        Add new triangulated 3D points with their temperatures.
        Applies basic outlier filtering based on distance from camera.
        """
        if len(new_points) == 0:
            return
        
        new_points = np.asarray(new_points, dtype=np.float64)
        new_temps = np.asarray(new_temps, dtype=np.float64)
        
        # Filter points that are too far, too close, or behind camera
        distances = np.linalg.norm(new_points, axis=1)
        valid_mask = (distances > 0.1) & (distances < 100.0) & (new_points[:, 2] > 0.01)
        
        # Also filter NaN and Inf values
        valid_mask &= ~np.isnan(new_points).any(axis=1)
        valid_mask &= ~np.isinf(new_points).any(axis=1)
        
        if not np.any(valid_mask):
            return
        
        filtered_points = new_points[valid_mask]
        filtered_temps = new_temps[valid_mask]
        
        # Convert temperatures to colors
        new_colors = batch_temperature_to_rgb(filtered_temps, temp_min, temp_max)
        
        # Append to storage
        self.points = np.vstack([self.points, filtered_points])
        self.colors = np.vstack([self.colors, new_colors])
        self.temperatures = np.concatenate([self.temperatures, filtered_temps])
        
        self.point_count = len(self.points)
        
        # Downsample if exceeding max points (random subsampling)
        if self.point_count > self.max_points:
            indices = np.random.choice(len(self.points), self.max_points // 2, replace=False)
            self.points = self.points[indices]
            self.colors = self.colors[indices]
            self.temperatures = self.temperatures[indices]
            self.point_count = len(self.points)

    def reset(self):
        """Clear all points."""
        self.points = np.empty((0, 3), dtype=np.float64)
        self.colors = np.empty((0, 3), dtype=np.float64)
        self.temperatures = np.empty((0,), dtype=np.float64)
        self.point_count = 0

    def save_to_ply(self, filename="thermal_map.ply"):
        """Export point cloud to PLY file."""
        if len(self.points) == 0:
            print("[WARNING] No points to save")
            return False
        
        with open(filename, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(self.points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            for i in range(len(self.points)):
                p = self.points[i]
                c = (self.colors[i] * 255).astype(int)
                f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]}\n")
        
        print(f"[INFO] Saved {len(self.points)} points to {filename}")
        return True


# =============================================================================
# ENHANCED THERMAL SLAM WITH 3D TRIANGULATION
# =============================================================================
class ThermalSLAM3D:
    """
    Enhanced Thermal SLAM with 3D point triangulation.
    
    Features:
    - Lucas-Kanade optical flow for feature tracking
    - Essential matrix decomposition for pose estimation
    - Keyframe-based triangulation for 3D points
    - Robust outlier rejection using RANSAC
    """
    def __init__(self, focal_length=240, pp=(128, 96), image_size=(256, 192)):
        # Camera intrinsics
        self.focal_length = focal_length
        self.pp = pp
        self.image_size = image_size
        
        # Camera matrix K
        self.K = np.array([
            [focal_length, 0, pp[0]],
            [0, focal_length, pp[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # Lucas-Kanade parameters - tuned for thermal imagery
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        
        # FAST detector with low threshold for thermal
        self.detector = cv2.FastFeatureDetector_create(threshold=10, nonmaxSuppression=True)
        
        # State variables
        self.old_frame = None
        self.p0 = None
        self.p0_orig = None
        
        # Pose state (world frame)
        self.cur_R = np.eye(3, dtype=np.float64)
        self.cur_t = np.zeros((3, 1), dtype=np.float64)
        
        # Keyframe management
        self.keyframe = None
        self.keyframe_R = np.eye(3, dtype=np.float64)
        self.keyframe_t = np.zeros((3, 1), dtype=np.float64)
        self.keyframe_points = None
        self.min_parallax_deg = 1.5
        self.min_translation = 0.2
        
        # Trajectory history
        self.trajectory = []
        
        # Point cloud manager
        self.cloud_manager = PointCloudManager(max_points=30000)
        
        # Frame counter
        self.frame_count = 0
    
    def _detect_features(self, frame):
        """Detect FAST features in the frame."""
        feats = self.detector.detect(frame)
        if feats:
            return np.array([x.pt for x in feats], dtype=np.float32).reshape(-1, 1, 2)
        return None

    def _compute_parallax(self, pts1, pts2):
        """Compute average parallax angle between two point sets."""
        if pts1 is None or pts2 is None or len(pts1) < 5:
            return 0.0
        
        diff = pts2.reshape(-1, 2) - pts1.reshape(-1, 2)
        distances = np.linalg.norm(diff, axis=1)
        avg_parallax = np.mean(distances)
        
        angle_rad = np.arctan(avg_parallax / self.focal_length)
        return np.degrees(angle_rad)

    def _triangulate_points(self, pts1, pts2, R1, t1, R2, t2, temp_map):
        """Triangulate 3D points from two views."""
        if len(pts1) < 8 or len(pts2) < 8:
            return np.array([]), np.array([])
        
        try:
            P1 = self.K @ np.hstack([R1, t1])
            P2 = self.K @ np.hstack([R2, t2])
            
            pts1_h = pts1.reshape(-1, 2).T.astype(np.float64)
            pts2_h = pts2.reshape(-1, 2).T.astype(np.float64)
            
            points_4d = cv2.triangulatePoints(P1, P2, pts1_h, pts2_h)
            
            w = points_4d[3]
            w[np.abs(w) < 1e-10] = 1e-10
            points_3d = (points_4d[:3] / w).T
            
            temperatures = []
            h, w_img = temp_map.shape[:2]
            for pt in pts2.reshape(-1, 2):
                x, y = int(pt[0]), int(pt[1])
                if 0 <= x < w_img and 0 <= y < h:
                    temperatures.append(temp_map[y, x])
                else:
                    temperatures.append(25.0)
            
            return points_3d, np.array(temperatures)
        except Exception:
            return np.array([]), np.array([])

    def _should_create_keyframe(self, good_new):
        """Determine if we should create a new keyframe."""
        if self.keyframe is None:
            return True
        
        translation = np.linalg.norm(self.cur_t - self.keyframe_t)
        if translation > self.min_translation:
            return True
        
        if self.keyframe_points is not None:
            if len(good_new) < len(self.keyframe_points) * 0.4:
                return True
        
        return False

    def reset(self):
        """Reset SLAM state."""
        self.old_frame = None
        self.p0 = None
        self.p0_orig = None
        self.cur_R = np.eye(3, dtype=np.float64)
        self.cur_t = np.zeros((3, 1), dtype=np.float64)
        self.keyframe = None
        self.keyframe_R = np.eye(3, dtype=np.float64)
        self.keyframe_t = np.zeros((3, 1), dtype=np.float64)
        self.keyframe_points = None
        self.trajectory = []
        self.cloud_manager.reset()
        self.frame_count = 0

    def process(self, gray_frame, temp_map=None):
        """Process a new frame through the SLAM pipeline."""
        self.frame_count += 1
        new_3d_points = np.array([])
        point_temps = np.array([])
        
        if temp_map is None:
            temp_map = gray_frame.astype(np.float32) / 255.0 * 20 + 20
        
        if self.old_frame is None:
            self.old_frame = gray_frame.copy()
            self.p0 = self._detect_features(self.old_frame)
            self.keyframe = gray_frame.copy()
            self.keyframe_points = self.p0.copy() if self.p0 is not None else None
            self.p0_orig = self.p0.copy() if self.p0 is not None else None
            self.trajectory.append(self.cur_t.flatten().copy())
            return 0, 0, 0, self.cur_R.copy(), [], new_3d_points, point_temps
        
        if self.p0 is None or len(self.p0) < 20:
            self.p0 = self._detect_features(self.old_frame)
            self.p0_orig = self.p0.copy() if self.p0 is not None else None
            if self.p0 is None:
                return (self.cur_t[0, 0], self.cur_t[1, 0], self.cur_t[2, 0],
                        self.cur_R.copy(), [], new_3d_points, point_temps)
        
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            self.old_frame, gray_frame, self.p0, None, **self.lk_params
        )
        
        tracked_dots = []
        
        if p1 is not None and st is not None:
            st = st.flatten()
            good_new = p1[st == 1]
            good_old = self.p0[st == 1]
            tracked_dots = good_new.tolist()
            
            if self.p0_orig is not None and len(self.p0_orig) == len(self.p0):
                good_orig = self.p0_orig[st == 1]
            else:
                good_orig = good_old
            
            if len(good_new) > 10:
                try:
                    E, mask = cv2.findEssentialMat(
                        good_new, good_old,
                        self.focal_length, self.pp,
                        cv2.RANSAC, 0.999, 1.0
                    )
                    
                    if E is not None and E.shape == (3, 3):
                        _, R, t, pose_mask = cv2.recoverPose(
                            E, good_new, good_old,
                            focal=self.focal_length, pp=self.pp
                        )
                        
                        scale = 0.3
                        self.cur_t = self.cur_t + scale * self.cur_R @ t
                        self.cur_R = R @ self.cur_R
                        
                        self.trajectory.append(self.cur_t.flatten().copy())
                        
                        parallax = self._compute_parallax(good_orig, good_new)
                        
                        if parallax > self.min_parallax_deg and len(good_new) >= 8:
                            new_3d_points, point_temps = self._triangulate_points(
                                good_orig, good_new,
                                self.keyframe_R, self.keyframe_t,
                                self.cur_R, self.cur_t,
                                temp_map
                            )
                            
                            if len(new_3d_points) > 0:
                                self.cloud_manager.add_points(new_3d_points, point_temps)
                        
                        if self._should_create_keyframe(good_new):
                            self.keyframe = gray_frame.copy()
                            self.keyframe_R = self.cur_R.copy()
                            self.keyframe_t = self.cur_t.copy()
                            self.keyframe_points = good_new.reshape(-1, 1, 2)
                            self.p0_orig = good_new.reshape(-1, 1, 2)
                        
                except Exception:
                    pass
            
            self.old_frame = gray_frame.copy()
            self.p0 = good_new.reshape(-1, 1, 2)
            if len(good_orig) > 0:
                self.p0_orig = good_orig.reshape(-1, 1, 2)
        
        return (self.cur_t[0, 0], self.cur_t[1, 0], self.cur_t[2, 0],
                self.cur_R.copy(), tracked_dots, new_3d_points, point_temps)


# =============================================================================
# MJPEG STREAM GENERATOR (for FastAPI)
# =============================================================================
def generate_mjpeg(feed_type: str) -> Generator[bytes, None, None]:
    """Generator for MJPEG video streaming."""
    while True:
        with _streaming_lock:
            frame = _streaming_frames.get(feed_type)
        if frame is not None:
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.04)


# =============================================================================
# FASTAPI APP DEFINITION
# =============================================================================
if HAS_FASTAPI:
    app = FastAPI(title="Thermal SLAM Stream API")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

    @app.get("/health")
    async def health_check():
        return {"status": "active", "time": time.time()}

    @app.get("/video/raw")
    async def video_raw():
        return StreamingResponse(generate_mjpeg("raw"), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/video/thermal")
    async def video_thermal():
        return StreamingResponse(generate_mjpeg("thermal"), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/video/edge")
    async def video_edge():
        return StreamingResponse(generate_mjpeg("edge"), media_type="multipart/x-mixed-replace; boundary=frame")
    
    @app.get("/video/fused")
    async def video_fused():
        return StreamingResponse(generate_mjpeg("fused"), media_type="multipart/x-mixed-replace; boundary=frame")

    def run_fastapi_server():
        try:
            print("[INFO] Starting FastAPI stream server on http://0.0.0.0:8000")
            uvicorn.run(app, host="0.0.0.0", port=8000, log_level="error")
        except Exception as e:
            print(f"[ERROR] FastAPI server failed: {e}")


# =============================================================================
# MATPLOTLIB 3D VISUALIZER (STABLE & PORTABLE)
# =============================================================================
class Map3DVisualizer:
    """Real-time 3D point cloud visualization using Matplotlib."""
    
    def __init__(self):
        plt.ion()
        self.fig = plt.figure(figsize=(10, 8))
        self.fig.canvas.manager.set_window_title('3D Environment Map')
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        self.ax.set_facecolor('#1a1a2e')
        self.fig.patch.set_facecolor('#0f0f23')
        
        self.ax.set_xlabel('X', color='white')
        self.ax.set_ylabel('Y', color='white')
        self.ax.set_zlabel('Z', color='white')
        self.ax.tick_params(colors='white')
        
        self.ax.view_init(elev=30, azim=45)
        
        self.scatter = None
        self.trajectory_line = None
        self.camera_point = None
        
        plt.show(block=False)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
        self.last_update = time.time()
        self.update_interval = 0.1
    
    def update(self, cloud_manager, trajectory, current_pos):
        now = time.time()
        if now - self.last_update < self.update_interval:
            return
        self.last_update = now
        
        try:
            self.ax.clear()
            
            self.ax.set_facecolor('#1a1a2e')
            self.ax.set_xlabel('X', color='white', fontsize=10)
            self.ax.set_ylabel('Y', color='white', fontsize=10)
            self.ax.set_zlabel('Z', color='white', fontsize=10)
            self.ax.tick_params(colors='white')
            
            axis_length = 1.0
            self.ax.quiver(0, 0, 0, axis_length, 0, 0, color='red', arrow_length_ratio=0.1, linewidth=2)
            self.ax.quiver(0, 0, 0, 0, axis_length, 0, color='green', arrow_length_ratio=0.1, linewidth=2)
            self.ax.quiver(0, 0, 0, 0, 0, axis_length, color='blue', arrow_length_ratio=0.1, linewidth=2)
            
            if len(cloud_manager.points) > 0:
                pts = cloud_manager.points
                colors = cloud_manager.colors
                
                max_display = 5000
                if len(pts) > max_display:
                    idx = np.random.choice(len(pts), max_display, replace=False)
                    pts = pts[idx]
                    colors = colors[idx]
                
                self.ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, s=2, alpha=0.8)
            
            if len(trajectory) > 1:
                traj = np.array(trajectory)
                self.ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], 'g-', linewidth=2, label='Trajectory')
            
            if current_pos is not None:
                self.ax.scatter([current_pos[0]], [current_pos[1]], [current_pos[2]], c='red', s=100, marker='o', label='Camera')
            
            if len(cloud_manager.points) > 0:
                pts = cloud_manager.points
                max_range = np.max([
                    pts[:, 0].max() - pts[:, 0].min(),
                    pts[:, 1].max() - pts[:, 1].min(),
                    pts[:, 2].max() - pts[:, 2].min()
                ]) / 2.0
                
                if max_range > 0:
                    mid = [pts[:, 0].mean(), pts[:, 1].mean(), pts[:, 2].mean()]
                    self.ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
                    self.ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
                    self.ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
            else:
                self.ax.set_xlim(-5, 5)
                self.ax.set_ylim(-5, 5)
                self.ax.set_zlim(0, 10)
            
            info = f"Points: {cloud_manager.point_count}"
            self.ax.text2D(0.02, 0.98, info, transform=self.ax.transAxes,
                          color='white', fontsize=10, verticalalignment='top')
            
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            
        except Exception:
            pass

    def close(self):
        try:
            plt.close(self.fig)
        except:
            pass


# =============================================================================
# VISUALIZATION PROCESS
# =============================================================================
def visualizer_process_func(input_queue):
    """Independent process for 3D visualization."""
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        import numpy as np
        
        vis = Map3DVisualizer()
        
        while True:
            try:
                try:
                    data = input_queue.get(timeout=0.05)
                except queue.Empty:
                    try:
                        vis.fig.canvas.flush_events()
                        vis.fig.canvas.draw_idle()
                    except:
                        pass
                    continue
                
                if data == "STOP":
                    break
                
                points, colors, trajectory, cam_pos = data
                
                if not plt.fignum_exists(vis.fig.number):
                    break

                vis.ax.clear()
                vis.ax.set_facecolor('#1a1a2e')
                vis.ax.set_xlabel('X', color='white')
                vis.ax.set_ylabel('Y', color='white')
                vis.ax.set_zlabel('Z', color='white')
                vis.ax.tick_params(colors='white')
                
                vis.ax.quiver(0, 0, 0, 1, 0, 0, color='red')
                vis.ax.quiver(0, 0, 0, 0, 1, 0, color='green')
                vis.ax.quiver(0, 0, 0, 0, 0, 1, color='blue')
                
                if len(points) > 0:
                    max_display = 20000
                    if len(points) > max_display:
                        step = len(points) // max_display + 1
                        vis.ax.scatter(points[::step, 0], points[::step, 1], points[::step, 2],
                                      c=colors[::step], s=2, alpha=0.8)
                    else:
                        vis.ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                                      c=colors, s=2, alpha=0.8)
                
                if len(trajectory) > 1:
                    traj = np.array(trajectory)
                    if len(traj) > 1000:
                        traj = traj[-1000:]
                    vis.ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], 'g-', linewidth=2)
                
                vis.ax.scatter([cam_pos[0]], [cam_pos[1]], [cam_pos[2]], c='red', s=100, marker='o')
                
                if len(points) > 0:
                    max_range = np.max([
                        points[:, 0].max() - points[:, 0].min(),
                        points[:, 1].max() - points[:, 1].min(),
                        points[:, 2].max() - points[:, 2].min()
                    ]) / 2.0
                    mid = [points[:, 0].mean(), points[:, 1].mean(), points[:, 2].mean()]
                    vis.ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
                    vis.ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
                    vis.ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
                else:
                    vis.ax.set_xlim(-5, 5)
                    vis.ax.set_ylim(-5, 5)
                    vis.ax.set_zlim(0, 10)

                vis.fig.canvas.draw()
                
            except Exception:
                pass
        
        vis.close()
    except Exception as e:
        print(f"[PROCESS ERROR] {e}")


# =============================================================================
# MAIN THERMAL SLAM SYSTEM
# =============================================================================
def start_thermal_slam_3d():
    """Main entry point for the 3D Thermal SLAM system."""
    global running
    
    print("=" * 60)
    print("  Enhanced 3D Thermal SLAM System")
    print("=" * 60)
    print("\nControls:")
    print("  [M] - Cycle display modes (Fused/Thermal/Edge)")
    print("  [S] - Save point cloud to PLY file")
    print("  [R] - Reset map")
    print("  [Q] - Quit")
    print("\nInitializing...")
    
    # Start FastAPI Server if available
    if HAS_FASTAPI:
        api_thread = threading.Thread(target=run_fastapi_server, daemon=True)
        api_thread.start()
        print("[INFO] Streaming API: http://<device-ip>:8000/video/fused")
    else:
        print("[WARN] FastAPI not installed - streaming disabled")
        print("       Install with: pip install fastapi uvicorn")
    
    # Initialize camera FIRST before any visualization
    cap = cv2.VideoCapture(0)
    
    # Try V4L2 backend for thermal cameras on Linux
    if not cap.isOpened():
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        except:
            pass
    
    use_synthetic = False
    if not cap.isOpened():
        print("[WARNING] Cannot open camera. Using synthetic data for demo.")
        use_synthetic = True
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 256)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 384)
        try:
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        except:
            pass
    
    # Test capture a frame before proceeding
    if not use_synthetic:
        ret, test_frame = cap.read()
        if not ret:
            print("[WARNING] Camera opened but failed to capture. Using synthetic data.")
            use_synthetic = True
        else:
            print(f"[INFO] Camera initialized: {test_frame.shape}")
    
    # Initialize SLAM
    slam = ThermalSLAM3D(focal_length=240, pp=(128, 96))
    print("[INFO] SLAM engine initialized")
    
    # CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    
    # Create OpenCV windows
    cv2.namedWindow("Thermal SLAM View", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Thermal SLAM View", 640, 480)
    
    # Initialize 3D visualizer PROCESS
    print("[INFO] Initializing 3D visualization process...")
    vis_queue = multiprocessing.Queue(maxsize=1)
    vis_process = multiprocessing.Process(target=visualizer_process_func, args=(vis_queue,))
    vis_process.daemon = True
    vis_process.start()
    print("[INFO] 3D visualization process started")
    
    map_vis = None
    
    display_mode = 0
    mode_names = ["FUSED", "THERMAL", "EDGE"]
    last_time = time.time()
    frame_count = 0
    
    print("[INFO] System ready. Starting capture...")
    print("-" * 60)
    
    # Synthetic data generator
    synthetic_y = 0
    
    try:
        while running:
            # Capture frame
            if not use_synthetic:
                ret, frame = cap.read()
                if not ret:
                    print("[WARNING] Frame capture failed, retrying...")
                    time.sleep(0.1)
                    continue
                
                # Check if this is a thermal camera with radiometric data
                if frame.shape[0] > 200 and len(frame.shape) == 3 and frame.shape[2] >= 2:
                    # Extract radiometric data from lower half
                    try:
                        raw_16 = (frame[192:, :, 1].astype(np.uint16) << 8) + frame[192:, :, 0].astype(np.uint16)
                        temp_map = (raw_16 / 64.0) - 273.15
                        norm = cv2.normalize(temp_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                        enhanced = clahe.apply(norm)
                    except:
                        if len(frame.shape) == 3:
                            enhanced = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        else:
                            enhanced = frame.astype(np.uint8)
                        enhanced = clahe.apply(enhanced)
                        temp_map = enhanced.astype(np.float32) / 255.0 * 20 + 20
                else:
                    # Regular camera - use grayscale
                    if len(frame.shape) == 3:
                        enhanced = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    else:
                        enhanced = frame.astype(np.uint8)
                    enhanced = clahe.apply(enhanced)
                    temp_map = enhanced.astype(np.float32) / 255.0 * 20 + 20
            else:
                # Generate synthetic demo frame with moving pattern
                enhanced = np.zeros((192, 256), dtype=np.uint8)
                synthetic_y = (synthetic_y + 2) % 192
                cv2.circle(enhanced, (128, synthetic_y), 30, 200, -1)
                cv2.circle(enhanced, (80, (synthetic_y + 50) % 192), 20, 150, -1)
                cv2.circle(enhanced, (180, (synthetic_y + 100) % 192), 25, 180, -1)
                enhanced = cv2.GaussianBlur(enhanced, (15, 15), 0)
                temp_map = enhanced.astype(np.float32) / 255.0 * 20 + 20
            
            # Process through SLAM
            tx, ty, tz, R, dots, new_pts, new_temps = slam.process(enhanced, temp_map)
            
            # Create display image based on mode
            if display_mode == 0:  # Fused
                heatmap = cv2.applyColorMap(enhanced, cv2.COLORMAP_MAGMA)
                edges = cv2.Canny(enhanced, 50, 120)
                display_img = heatmap.copy()
                display_img[edges > 0] = [255, 255, 0]
            elif display_mode == 1:  # Thermal
                display_img = cv2.applyColorMap(enhanced, cv2.COLORMAP_MAGMA)
            else:  # Edge
                edges = cv2.Canny(enhanced, 50, 120)
                display_img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            
            # Update streaming frames for API
            if HAS_FASTAPI:
                update_streaming_frame("raw", cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR))
                update_streaming_frame("thermal", cv2.applyColorMap(enhanced, cv2.COLORMAP_MAGMA))
                update_streaming_frame("edge", cv2.cvtColor(cv2.Canny(enhanced, 50, 120), cv2.COLOR_GRAY2BGR))
                update_streaming_frame("fused", display_img)
            
            # Draw tracked feature points
            if dots:
                for pt in dots:
                    try:
                        if isinstance(pt, (list, np.ndarray)) and len(pt) > 0:
                            if isinstance(pt[0], (list, np.ndarray)):
                                x, y = int(pt[0][0]), int(pt[0][1])
                            else:
                                x, y = int(pt[0]), int(pt[1])
                            cv2.circle(display_img, (x, y), 3, (0, 255, 0), -1)
                    except (IndexError, TypeError, ValueError):
                        continue
            
            # Calculate FPS
            now = time.time()
            fps = 1.0 / max(now - last_time, 0.001)
            last_time = now
            frame_count += 1
            
            # Draw UI overlay
            hw_status = f"HW: {CUDA_DEVICE.upper()}"
            hw_color = (0, 255, 0) if "CUDA" in hw_status else (0, 255, 255)
            
            cv2.putText(display_img, f"MODE: {mode_names[display_mode]} | FPS: {fps:.1f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(display_img, hw_status,
                        (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hw_color, 1)
            cv2.putText(display_img, f"Pos: ({tx:.2f}, {ty:.2f}, {tz:.2f})",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            cv2.putText(display_img, f"3D Points: {slam.cloud_manager.point_count}",
                        (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            cv2.putText(display_img, f"Features: {len(dots) if dots else 0}",
                        (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Show camera view
            cv2.imshow("Thermal SLAM View", display_img)
            
            # Update 3D visualization process
            if frame_count % 5 == 0:
                current_pos = np.array([tx, ty, tz])
                try:
                    if not vis_queue.full():
                        vis_queue.put_nowait((
                            slam.cloud_manager.points.copy(),
                            slam.cloud_manager.colors.copy(),
                            list(slam.trajectory),
                            current_pos.copy()
                        ))
                except Exception:
                    pass
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[INFO] Shutting down...")
                running = False
                break
            elif key == ord('m'):
                display_mode = (display_mode + 1) % 3
                print(f"[INFO] Display mode: {mode_names[display_mode]}")
            elif key == ord('s'):
                filename = f"thermal_map_{int(time.time())}.ply"
                slam.cloud_manager.save_to_ply(filename)
            elif key == ord('r'):
                slam.reset()
                print("[INFO] Map reset")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
        running = False
    
    finally:
        running = False
        if not use_synthetic:
            cap.release()
        cv2.destroyAllWindows()
        if map_vis is not None:
            map_vis.close()
        
        try:
            vis_queue.put("STOP")
            vis_process.join(timeout=1.0)
        except:
            pass
        
        if slam.cloud_manager.point_count > 0:
            print(f"\n[INFO] Session ended with {slam.cloud_manager.point_count} points mapped")
            slam.cloud_manager.save_to_ply("thermal_map_final.ply")
        
        print("[INFO] Goodbye!")


if __name__ == "__main__":
    start_thermal_slam_3d()
