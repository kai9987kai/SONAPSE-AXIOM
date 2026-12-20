"""Small conventional kernel classifier for eight ordered PenDigits coordinates."""
from dataclasses import dataclass
import numpy as np

GAMMA, RIDGE, MAX_SUPPORT = 0.5, 0.1, 256


def points(x):
    z = np.asarray(x)
    if (z.ndim != 2 or z.shape[1] != 16 or not 1 <= len(z) <= 8192
            or not np.issubdtype(z.dtype,np.integer) or z.min()<0 or z.max()>100):
        raise ValueError("expected 1..8192 arrays of eight integer points in 0..100")
    return z.astype("u1",copy=False)


def kernel(x, centers):
    """Gaussian kernel on coordinates divided by 100. Squared distances are exact integers."""
    x, centers = points(x).astype(np.float64), points(centers).astype(np.float64)
    if len(centers)>MAX_SUPPORT:
        raise ValueError("excessive centre count")
    d = x @ centers.T
    d *= -2
    d += (x*x).sum(1)[:,None]
    d += (centers*centers).sum(1)
    d *= -GAMMA / 10000
    return np.exp(d,out=d)


@dataclass(frozen=True)
class Pen:
    centers: np.ndarray
    weights: np.ndarray
    first: int

    def __post_init__(self):
        if (type(self.first) is not int or self.first not in (0,6)
                or len(points(self.centers))>MAX_SUPPORT or self.centers.dtype!=np.uint8
                or self.weights.shape!=(len(self.centers),4) or self.weights.dtype!=np.float64
                or not np.isfinite(self.weights).all() or np.abs(self.weights).max()>128):
            raise ValueError("invalid kernel machine")
        self.weights.flags.writeable = self.centers.flags.writeable = False

    def scores(self,x):
        return kernel(x,self.centers) @ self.weights

    def predict(self,x):
        return self.first + self.scores(x).argmax(axis=1)


def fit(x, targets, first=0, *, gram=None):
    centers = points(x).copy()
    y = np.asarray(targets,dtype=np.float64)
    if (len(centers)>MAX_SUPPORT or y.shape!=(len(centers),4) or y.min()<0
            or not np.allclose(y.sum(1),1,rtol=0,atol=1e-12)):
        raise ValueError("expected one target distribution per support item")
    k = kernel(centers,centers) if gram is None else np.asarray(gram)
    if (k.shape != (len(centers),len(centers)) or not np.array_equal(k,k.T)
            or not (k.diagonal()==1).all() or not np.isfinite(k).all()):
        raise ValueError("invalid training kernel")
    weights = np.linalg.solve(k+RIDGE*np.eye(len(k)),y)
    return Pen(centers,weights,first)
