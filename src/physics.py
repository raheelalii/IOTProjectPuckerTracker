from typing import Optional, Tuple
import numpy as np
import cv2


def image_to_table(points_px: np.ndarray, H: np.ndarray, L: float, W: float) -> np.ndarray:
	"""
	Map image pixel points to table coordinates in meters using homography H.
	points_px: (N,2) float32 [x,y]
	Returns (N,2) in meters within [0..L] x [0..W]
	"""
	pts = points_px.reshape(-1, 1, 2).astype(np.float32)
	warped = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
	# The target plane during calibration is [0,L]x[0,W] in pixels; here we treat them as meters directly
	return warped.astype(np.float32)


def table_to_image(points_m: np.ndarray, H_inv: np.ndarray, L: float, W: float) -> np.ndarray:
	pts = points_m.reshape(-1, 1, 2).astype(np.float32)
	warped = cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
	return warped.astype(np.float32)


class KalmanFilterCV:
	"""
	Constant-Velocity Kalman Filter (2D)
	State: [x, y, vx, vy]
	Measurement: [x, y]
	"""
	def __init__(self, initial_position: np.ndarray, initial_velocity: np.ndarray,
				 measurement_variance: float = 4e-5,
				 q_position_var: float = 1e-4,
				 q_velocity_var: float = 5e-3) -> None:
		self.state = np.zeros(4, dtype=np.float32)
		self.state[:2] = initial_position.astype(np.float32)
		self.state[2:] = initial_velocity.astype(np.float32)

		self.P = np.eye(4, dtype=np.float32) * 1e-3  # state covariance
		self.R = np.eye(2, dtype=np.float32) * float(measurement_variance)
		self.Q_base = np.array([
			[float(q_position_var), 0, 0, 0],
			[0, float(q_position_var), 0, 0],
			[0, 0, float(q_velocity_var), 0],
			[0, 0, 0, float(q_velocity_var)],
		], dtype=np.float32)

		self.last_dt = 1/60.0

	def predict(self, dt: float) -> None:
		self.last_dt = float(max(1e-3, dt))
		dt = self.last_dt
		F = np.array([
			[1, 0, dt, 0],
			[0, 1, 0, dt],
			[0, 0, 1, 0],
			[0, 0, 0, 1],
		], dtype=np.float32)
		self.state = F @ self.state
		self.P = F @ self.P @ F.T + self.Q_base

	def update(self, position_measurement: np.ndarray) -> None:
		z = position_measurement.astype(np.float32)
		H = np.array([
			[1, 0, 0, 0],
			[0, 1, 0, 0],
		], dtype=np.float32)
		y = z - (H @ self.state)
		S = H @ self.P @ H.T + self.R
		K = self.P @ H.T @ np.linalg.inv(S)
		self.state = self.state + K @ y
		I = np.eye(4, dtype=np.float32)
		self.P = (I - K @ H) @ self.P


def compute_first_wall_impact(position_m: np.ndarray, velocity_mps: np.ndarray, table_size_m: Tuple[float, float]) -> Optional[Tuple[float, float]]:
	"""
	Given position and velocity (both in meters, table coordinates), compute
	the first cushion (wall) impact point as a position (x,y). Returns None if
	no motion or direction undefined.
	Table rect: x in [0,L], y in [0,W].
	"""
	L, W = float(table_size_m[0]), float(table_size_m[1])
	x0, y0 = float(position_m[0]), float(position_m[1])
	vx, vy = float(velocity_mps[0]), float(velocity_mps[1])

	eps = 1e-6
	if abs(vx) < eps and abs(vy) < eps:
		return None

	t_candidates = []
	# Left (x=0)
	if vx < -eps:
		t = (0.0 - x0) / vx
		y_at = y0 + vy * t
		if t > 0 and 0.0 <= y_at <= W:
			t_candidates.append((t, (0.0, y_at)))
	# Right (x=L)
	if vx > eps:
		t = (L - x0) / vx
		y_at = y0 + vy * t
		if t > 0 and 0.0 <= y_at <= W:
			t_candidates.append((t, (L, y_at)))
	# Top (y=0)
	if vy < -eps:
		t = (0.0 - y0) / vy
		x_at = x0 + vx * t
		if t > 0 and 0.0 <= x_at <= L:
			t_candidates.append((t, (x_at, 0.0)))
	# Bottom (y=W)
	if vy > eps:
		t = (W - y0) / vy
		x_at = x0 + vx * t
		if t > 0 and 0.0 <= x_at <= L:
			t_candidates.append((t, (x_at, W)))

	if not t_candidates:
		return None

	t_min, impact = min(t_candidates, key=lambda kv: kv[0])
	return (float(impact[0]), float(impact[1]))
