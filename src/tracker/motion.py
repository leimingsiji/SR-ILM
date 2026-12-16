import numpy as np
import cv2

class CameraMotion:

    def __init__(self):
        self.kd = None
        self.orb = cv2.ORB_create(nfeatures=3000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def step(self, image):
        if image is None:
            raise ValueError('Missing image')
        h, w = image.shape[:2]
        # Extract ORB features at one fifth of each image dimension.
        small = cv2.resize(image, (w // 5, h // 5))
        k, d = self.orb.detectAndCompute(small, None)
        # Cache the current features even on failure to keep frame pairs consecutive.
        old = self.kd
        self.kd = (k, d)
        if old is None:
            return None
        kp, ds = old
        if ds is None or d is None or min(len(k), len(kp)) < 8:
            return None
        matches = self.bf.knnMatch(ds, d, k=2)
        good = [a for a, b in (v for v in matches if len(v) == 2) if a.distance < 0.75 * b.distance]
        # Fall back to the nearest raw pairs when too few pass the ratio test.
        if len(good) < 8:
            good = [p[0] for p in sorted((v for v in matches if v), key=lambda v: v[0].distance)[:50]]
        if len(good) < 4:
            return None
        # Restore full-resolution coordinates before fitting the previous-to-current transform.
        a = np.float32([kp[m.queryIdx].pt for m in good]) * 5
        b = np.float32([k[m.trainIdx].pt for m in good]) * 5
        return cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC)[0]
