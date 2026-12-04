"""Pure NumPy/SciPy spatial metrics, shared by automatic reporting (no fitting)."""
import math
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

THRESHOLDS = (.30,.40,.50,.60,.70)
METRICS = ('dice','iou','precision','sensitivity','hd95_pixels','assd_pixels','empty_prediction')


def spatial_metrics(truth, predicted):
    truth, predicted = np.asarray(truth,bool), np.asarray(predicted,bool)
    assert truth.shape==predicted.shape and truth.ndim==2 and truth.any()
    tp = int((truth & predicted).sum()); a,b = int(truth.sum()),int(predicted.sum())
    if b:
        structure = generate_binary_structure(2,1)
        gt = truth & ~binary_erosion(truth,structure=structure,border_value=0)
        pr = predicted & ~binary_erosion(predicted,structure=structure,border_value=0)
        distances = np.concatenate([distance_transform_edt(~gt)[pr],distance_transform_edt(~pr)[gt]])
        hd95,assd = float(np.percentile(distances,95)),float(distances.mean())
    else: hd95 = assd = math.hypot(truth.shape[0]-1,truth.shape[1]-1)
    return dict(dice=2*tp/(a+b+1e-12),iou=tp/(a+b-tp+1e-12),precision=tp/b if b else 0.,
                sensitivity=tp/a,hd95_pixels=hd95,assd_pixels=assd,empty_prediction=int(b==0))
