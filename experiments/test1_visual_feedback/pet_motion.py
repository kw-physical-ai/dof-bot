"""Overhead motion evidence for an upright PET lift. Never authorizes carry."""
import cv2
import numpy as np


def summarize(vectors):
    v = np.asarray(vectors, dtype=float).reshape(-1, 2)
    result = dict(tracks=len(v), status='inconclusive')
    if len(v) < 8 or not np.isfinite(v).all():
        return result
    center = np.median(v, axis=0)
    consensus = np.mean(np.linalg.norm(v-center, axis=1) <= 5)
    # A rising bottle changes scale. Compare direction for large movements.
    length = np.linalg.norm(center)
    if length >= 12:
        norms = np.linalg.norm(v, axis=1)
        cosine = (v @ center) / (length * np.maximum(norms, 1e-6))
        consensus = np.mean((norms >= 12) & (cosine >= np.cos(np.deg2rad(25))))
    result.update(delta_px=center.round(2).tolist(), consensus=round(float(consensus), 3))
    if consensus >= .7:
        if np.linalg.norm(center) >= 12:
            result['status'] = 'coherent_motion'
        elif np.linalg.norm(center) <= 3:
            result['status'] = 'stationary'
    return result


def motion(a, b, pixel):
    if any(im is None or im.shape != (480, 640) for im in (a, b)):
        raise ValueError('Expected a pair of 640x480 grayscale images')
    y, x = np.indices(a.shape)
    near = np.hypot(x-pixel[0], y-pixel[1]) < 58
    # Exclude dark jaws and the adjacent six pixels from the initial features.
    mask = near & (cv2.erode(a, np.ones((13, 13), np.uint8)) > 105)
    pts = cv2.goodFeaturesToTrack(a, 80, .005, 4, mask=mask.astype('uint8'), blockSize=5)
    if pts is None:
        return summarize([])
    kwargs = dict(winSize=(17, 17), maxLevel=3)
    v, ok, err = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **kwargs)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, v, None, **kwargs)
    keep = (ok * ok2).ravel().astype(bool)
    keep &= np.linalg.norm(pts-back, axis=2).ravel() < 2
    keep &= err.ravel() < 10
    return summarize((v-pts)[keep])
