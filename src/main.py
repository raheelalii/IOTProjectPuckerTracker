import os
import json
import time
from typing import Optional, Tuple

import numpy as np
import cv2

try:
	import pyrealsense2 as rs
except ImportError as _e:
	rs = None

from .detector import GreenBallDetector
from .physics import KalmanFilterCV


class RealSenseRunner:
	def __init__(self, config_path: str) -> None:
		with open(config_path, 'r') as f:
			cfg = json.load(f)

		self.use_gpu: bool = bool(cfg.get('use_gpu', True))
		self.show_depth: bool = bool(cfg.get('show_depth', False))
		self.min_ball_radius_px: int = int(cfg.get('min_ball_radius_px', 8))
		self.max_ball_radius_px: int = int(cfg.get('max_ball_radius_px', 120))
		self.camera_fps: int = int(cfg.get('camera_fps', 60))

		self.detector = GreenBallDetector(use_gpu=self.use_gpu,
											min_radius_px=self.min_ball_radius_px,
											max_radius_px=self.max_ball_radius_px)
		self.kf: Optional[KalmanFilterCV] = None

		self.pipeline = None
		self.align = None
		self.frame_width = 1280
		self.frame_height = 720

	def _init_realsense(self) -> None:
		if rs is None:
			raise RuntimeError('pyrealsense2 not installed. Install Intel RealSense SDK and pyrealsense2.')

		ctx = rs.context()
		if len(ctx.devices) == 0:
			raise RuntimeError('No RealSense device found. Plug in D435i and try again.')

		# Preferred + fallbacks
		color_candidates = [
			(self.frame_width, self.frame_height, self.camera_fps),
			(1280, 720, 30),
			(848, 480, 60),
			(848, 480, 30),
			(640, 480, 60),
			(640, 480, 30),
		]
		depth_candidates = [
			(848, 480, 60),
			(848, 480, 30),
			(640, 480, 90),
			(640, 480, 60),
			(640, 480, 30),
		]

		last_err: Optional[Exception] = None
		for cw, ch, cfps in color_candidates:
			try:
				pipeline = rs.pipeline()
				cfg = rs.config()
				cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cfps)
				if self.show_depth:
					# try to pick a depth profile reasonably close
					for dw, dh, dfps in depth_candidates:
						cfg2 = rs.config()
						cfg2.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cfps)
						cfg2.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, dfps)
						try:
							profile = pipeline.start(cfg2)
							self.align = rs.align(rs.stream.color)
							self.frame_width, self.frame_height = cw, ch
							# small warm-up
							time.sleep(1.0)
							self.pipeline = pipeline
							print(f"Using color {cw}x{ch}@{cfps} and depth {dw}x{dh}@{dfps}")
							return
						except Exception as e2:
							last_err = e2
							try:
								pipeline.stop()
							except Exception:
								pass
				else:
					# color only
					profile = pipeline.start(cfg)
					self.frame_width, self.frame_height = cw, ch
					self.pipeline = pipeline
					print(f"Using color {cw}x{ch}@{cfps}")
					# Auto-exposure stabilization
					time.sleep(1.0)
					return
			except Exception as e:
				last_err = e
				try:
					pipeline.stop()
				except Exception:
					pass

		raise RuntimeError(f"Couldn't resolve requests for any supported profile. Last error: {last_err}")

	def _shutdown_realsense(self) -> None:
		if self.pipeline is not None:
			self.pipeline.stop()
			self.pipeline = None

	def run(self) -> None:
		self._init_realsense()
		window_name = 'RealSense Green Ball Velocity (px/s)'
		cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
		cv2.resizeWindow(window_name, 1280, 720)

		last_timestamp_s: Optional[float] = None
		dt_s: float = 1.0 / float(self.camera_fps)

		try:
			while True:
				frames = self.pipeline.wait_for_frames()
				if self.align is not None:
					frames = self.align.process(frames)

				color_frame = frames.get_color_frame()
				if not color_frame:
					continue

				frame_time_s = color_frame.get_timestamp() / 1000.0
				if last_timestamp_s is None:
					last_timestamp_s = frame_time_s
				dt_s = max(1e-3, frame_time_s - last_timestamp_s)
				last_timestamp_s = frame_time_s

				color = np.asanyarray(color_frame.get_data())

				# Overlay to draw on
				overlay = color.copy()

				# Detection
				ball_px: Optional[Tuple[float, float, float]] = self.detector.detect_ball(color)
				# ball_px = (cx, cy, radius_px) or None

				if ball_px is not None:
					cx, cy, r_px = ball_px
					pos_px = np.array([cx, cy], dtype=np.float32)

					# Initialize Kalman (pixel units) if needed
					if self.kf is None:
						self.kf = KalmanFilterCV(
							initial_position=pos_px,
							initial_velocity=np.array([0.0, 0.0], dtype=np.float32),
							measurement_variance=2.25,  # ~1.5 px std
							q_position_var=1e-2,
							q_velocity_var=1.0,
						)

					self.kf.predict(dt_s)
					self.kf.update(pos_px)

					position_px = self.kf.state[:2]
					velocity_pxps = self.kf.state[2:]

					speed_pxps = float(np.linalg.norm(velocity_pxps))

					# Draw ball center and velocity vector (pixels)
					cv2.circle(overlay, (int(cx), int(cy)), int(max(6, r_px)), (0, 255, 0), 2)

					v_vis_scale = 0.15  # seconds worth of motion for arrow length
					if speed_pxps > 1e-3:
						p0 = (int(round(position_px[0])), int(round(position_px[1])))
						p1 = (int(round(position_px[0] + velocity_pxps[0] * v_vis_scale)),
						      int(round(position_px[1] + velocity_pxps[1] * v_vis_scale)))
						cv2.arrowedLine(overlay, p0, p1, (0, 255, 255), 2, tipLength=0.3)

					# HUD text (pixels)
					cv2.putText(overlay, f'Pos [px]: ({position_px[0]:.1f}, {position_px[1]:.1f})', (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
					cv2.putText(overlay, f'Vel [px/s]: ({velocity_pxps[0]:.1f}, {velocity_pxps[1]:.1f}) | |v|={speed_pxps:.1f}', (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
				else:
					# If no detection, slowly fade velocity estimate
					if self.kf is not None:
						self.kf.predict(dt_s)

				# Compose info text
				cv2.putText(overlay, '[q] quit', (12, overlay.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)

				cv2.imshow(window_name, overlay)

				key = cv2.waitKey(1) & 0xFF
				if key == ord('q'):
					break
		finally:
			self._shutdown_realsense()
			cv2.destroyAllWindows()


def main() -> None:
	config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config.json')
	runner = RealSenseRunner(config_path)
	runner.run()


if __name__ == '__main__':
	main()
