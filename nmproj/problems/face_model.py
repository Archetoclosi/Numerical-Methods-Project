"""MediaPipe canonical face model (cm), moved to a camera-like frame.

The original frame has y up and z out of the face. Here y points down and the
nose points to -z, so omega = 0 is a frontal face.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import camera

_PATH = Path(__file__).parents[1] / "data" / "canonical_face_model.obj"

# Eye corners (outer, inner), nose bridge, nose tip.
_ANCHORS = [33, 263, 133, 362, 168, 1]
_EYELIDS = [7, 163, 144, 145, 153, 154, 155, 173, 157, 158, 159, 160, 161, 246,
            249, 390, 373, 374, 380, 381, 382, 398, 384, 385, 386, 387, 388, 466]
_BROWS = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107,
          276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
         377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
_LOWEST_RIGID_Y = 2.2  # below the nose (y down, cm): mouth and chin move


@dataclass(frozen=True)
class FaceModel:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    landmark_sets: dict

    def points(self, subset):
        return self.vertices[self.landmark_sets[subset]]

    def visible(self, theta):
        """Back-face test per vertex. It ignores the nose hiding the cheek."""
        P = camera.transform(theta, self.vertices)
        N = self.normals @ camera.rodrigues(theta[:3]).T
        return np.einsum("ij,ij->i", N, P) < 0


def _farthest_points(X, candidates, start, n):
    """Deterministic nested subset spread over the face."""
    chosen = list(start)
    d = np.min(np.linalg.norm(X[candidates][:, None] - X[chosen][None], axis=2), axis=1)
    while len(chosen) < n:
        i = int(np.argmax(d))
        chosen.append(int(candidates[i]))
        d = np.minimum(d, np.linalg.norm(X[candidates] - X[candidates[i]], axis=1))
    return chosen


@lru_cache(maxsize=1)
def load():
    verts, faces = [], []
    for line in _PATH.read_text().splitlines():
        p = line.split()
        if p and p[0] == "v":
            verts.append([float(v) for v in p[1:4]])
        elif p and p[0] == "f":
            faces.append([int(v.split("/")[0]) - 1 for v in p[1:4]])
    X = np.array(verts) * [1, -1, -1]
    F = np.array(faces)

    fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    N = np.zeros_like(X)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    if N[1, 2] > 0:  # the nose tip must face the camera
        N = -N

    banned = set(_EYELIDS + _BROWS + _OVAL)
    cand = np.array([i for i in range(len(X)) if X[i, 1] < _LOWEST_RIGID_Y and i not in banned])
    large = _farthest_points(X, cand, _ANCHORS, 100)
    sets = {"small": large[:6], "medium": large[:30], "large": large}
    return FaceModel(X, F, N, sets)
