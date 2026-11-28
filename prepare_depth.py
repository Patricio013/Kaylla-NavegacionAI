import json
import time
from pathlib import Path
import numpy as np
from obstacle_distance import MetricDepthEstimator, MODEL_ID

if __name__ == '__main__':
    estimator = MetricDepthEstimator(local_files_only=False)
    image = np.full((384, 512, 3), 128, dtype=np.uint8)
    start = time.perf_counter()
    depth = estimator.predict(image)
    first = time.perf_counter() - start
    start = time.perf_counter()
    depth = estimator.predict(image)
    result = {'model': MODEL_ID, 'shape': list(depth.shape),
              'finite_positive': bool(np.all(np.isfinite(depth) & (depth > 0))),
              'first_seconds': first, 'warm_seconds': time.perf_counter() - start,
              'note': 'Synthetic smoke test only; not a distance accuracy validation.'}
    Path(__file__).with_name('depth_smoke.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result['finite_positive']:
        raise RuntimeError('Invalid depth output')
