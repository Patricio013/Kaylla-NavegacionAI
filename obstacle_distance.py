# Estimación de distancia a obstáculos
import threading
import os
from pathlib import Path
import numpy as np

MODEL_ID = 'Intel/zoedepth-nyu-kitti'
CACHE_DIR = os.environ.get('MODEL_CACHE_DIR', str(Path(__file__).resolve().parent / 'model_cache'))


def select_near_obstacles(candidates, depth, max_distance=3.0):
    if not np.isfinite(max_distance) or not 1 <= max_distance <= 3:
        raise ValueError('La distancia debe estar entre 1 y 3 metros.')
    if depth.ndim != 2:
        raise ValueError('Se requiere un mapa de profundidad de dos dimensiones.')
    height, width = depth.shape
    near = []
    for candidate in candidates:
        x1, y1, x2, y2 = candidate['box']
        left = max(0, int((x1 + .2 * (x2 - x1)) * width))
        right = min(width, int((x2 - .2 * (x2 - x1)) * width))
        top = max(0, int((y1 + .2 * (y2 - y1)) * height))
        bottom = min(height, int((y2 - .2 * (y2 - y1)) * height))
        if right <= left or bottom <= top:
            continue
        patch = depth[top:bottom, left:right]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size < 9 or valid.size < .5 * patch.size:
            continue
        distance = float(np.median(valid))
        if distance <= max_distance:
            near.append({**candidate, 'distance_meters': distance})
    return sorted(near, key=lambda item: item['distance_meters'])


class MetricDepthEstimator:
    def __init__(self, local_files_only=True):
        self._lock = threading.Lock()
        self._model = None
        self._local_files_only = local_files_only

    def predict(self, bgr):
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        with self._lock:
            if self._model is None:
                options = dict(cache_dir=CACHE_DIR, local_files_only=self._local_files_only)
                self._processor = AutoImageProcessor.from_pretrained(MODEL_ID, **options)
                self._model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID, **options).eval()
            image = Image.fromarray(bgr[:, :, ::-1])
            inputs = self._processor(images=image, return_tensors='pt')
            with torch.inference_mode():
                outputs = self._model(**inputs)
                depth = self._processor.post_process_depth_estimation(
                    outputs, source_sizes=[bgr.shape[:2]], target_sizes=[bgr.shape[:2]],
                )[0]['predicted_depth']
            return depth.cpu().numpy()
