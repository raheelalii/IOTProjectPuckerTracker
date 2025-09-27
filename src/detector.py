from typing import Optional, Tuple
import numpy as np
import cv2


class WhiteBallDetector:
	def __init__(self, use_gpu: bool = True, min_radius_px: int = 6, max_radius_px: int = 80) -> None:
		self.use_gpu = use_gpu and hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0
		self.min_radius_px = int(min_radius_px)
		self.max_radius_px = int(max_radius_px)

		# Pre-allocate CUDA objects if available
		self._cuda_stream = cv2.cuda_Stream() if self.use_gpu else None
		self._cuda_gauss = None
		self._cuda_open = None

	def _gpu_preproc(self, bgr: np.ndarray) -> np.ndarray:
		"""Return binary mask where white regions are 255."""
		stream = self._cuda_stream
		gpu_img = cv2.cuda_GpuMat()
		gpu_img.upload(bgr, stream)

		hsv = cv2.cuda.cvtColor(gpu_img, cv2.COLOR_BGR2HSV, stream)
		h, s, v = cv2.cuda.split(hsv)
		# White: low saturation, high value
		_, s_mask = cv2.cuda.threshold(s, 60, 255, cv2.THRESH_BINARY_INV)
		_, v_mask = cv2.cuda.threshold(v, 180, 255, cv2.THRESH_BINARY)
		mask = cv2.cuda.bitwise_and(s_mask, v_mask)

		if self._cuda_gauss is None:
			self._cuda_gauss = cv2.cuda.createGaussianFilter(cv2.CV_8UC1, cv2.CV_8UC1, (5,5), 1.2)
		mask = self._cuda_gauss.apply(mask)

		kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
		if self._cuda_open is None:
			self._cuda_open = cv2.cuda.createMorphologyFilter(cv2.MORPH_OPEN, cv2.CV_8UC1, kernel)
		mask = self._cuda_open.apply(mask)

		out = mask.download()
		return out

	def _cpu_preproc(self, bgr: np.ndarray) -> np.ndarray:
		hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
		h, s, v = cv2.split(hsv)
		s_mask = cv2.threshold(s, 60, 255, cv2.THRESH_BINARY_INV)[1]
		v_mask = cv2.threshold(v, 180, 255, cv2.THRESH_BINARY)[1]
		mask = cv2.bitwise_and(s_mask, v_mask)
		mask = cv2.GaussianBlur(mask, (5,5), 1.2)
		mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)))
		return mask

	def detect_ball(self, frame_bgr: np.ndarray) -> Optional[Tuple[float, float, float]]:
		mask = self._gpu_preproc(frame_bgr) if self.use_gpu else self._cpu_preproc(frame_bgr)

		# Find contours and choose the most circular bright blob within radius bounds
		contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
		best = None
		best_circ = -1.0
		for c in contours:
			area = cv2.contourArea(c)
			if area < 5:
				continue
			(x, y), radius = cv2.minEnclosingCircle(c)
			if radius < self.min_radius_px or radius > self.max_radius_px:
				continue
			perimeter = cv2.arcLength(c, True)
			if perimeter <= 1e-3:
				continue
			circularity = 4.0 * np.pi * (area / (perimeter * perimeter))
			if circularity > best_circ:
				best_circ = float(circularity)
				best = (float(x), float(y), float(radius))

		return best


class GreenBallDetector:
	def __init__(self, use_gpu: bool = True, min_radius_px: int = 8, max_radius_px: int = 120) -> None:
		# Prefer CPU for robust HSV inRange on most systems; fall back if no CUDA
		self.use_gpu = use_gpu and hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0
		self.min_radius_px = int(min_radius_px)
		self.max_radius_px = int(max_radius_px)

		# CPU morphology kernels
		self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))

	def _cpu_preproc(self, bgr: np.ndarray) -> np.ndarray:
		# Bright tennis-ball yellow-green on white floor
		hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
		# Tunable range; H in [0,179]. Tennis ball ~ yellow-green
		lower = (25, 90, 120)
		upper = (75, 255, 255)
		mask = cv2.inRange(hsv, lower, upper)
		mask = cv2.GaussianBlur(mask, (5,5), 1.2)
		mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
		return mask

	def detect_ball(self, frame_bgr: np.ndarray) -> Optional[Tuple[float, float, float]]:
		mask = self._cpu_preproc(frame_bgr)

		contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
		best = None
		best_score = -1.0
		for c in contours:
			area = cv2.contourArea(c)
			if area < 20:
				continue
			(x, y), radius = cv2.minEnclosingCircle(c)
			if radius < self.min_radius_px or radius > self.max_radius_px:
				continue
			perimeter = cv2.arcLength(c, True)
			if perimeter <= 1e-3:
				continue
			circularity = 4.0 * np.pi * (area / (perimeter * perimeter))
			# Prefer bigger and rounder
			score = float(circularity * max(radius, 1.0))
			if score > best_score:
				best_score = score
				best = (float(x), float(y), float(radius))

		return best