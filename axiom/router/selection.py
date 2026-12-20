"""Rank observations by coverage of the unlabelled support pool only."""
import numpy as np


def gaussian(x,y):
    x,y = np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    if (x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1] or not 1<=x.shape[1]<=256
            or not 1<=len(x)<=4096 or not 1<=len(y)<=1024
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("invalid kernel inputs")
    distance = ((x*x).sum(1)[:,None]+(y*y).sum(1))-2*(x@y.T)
    return np.exp(-np.maximum(distance,0)/(2*x.shape[1]))


def order(gram,count,method,noise=.1):
    """No access to class, feedback, or scoring records. Lowest index resolves ties."""
    k = np.asarray(gram,dtype=np.float64)
    if (k.ndim!=2 or k.shape[0]!=k.shape[1] or type(count) is not int or not 1<=count<=len(k)<=1024
            or not np.isfinite(k).all() or not np.allclose(k,k.T,atol=1e-10,rtol=0)
            or not np.allclose(k.diagonal(),1) or not 1e-8<=noise<=1
            or method not in ("random","farthest","variance")):
        raise ValueError("invalid support covariance or acquisition method")
    if method=="random":
        return np.arange(count)
    used = np.zeros(len(k),dtype=bool)
    result = []
    c = k.copy()
    nearest = np.full(len(k),-np.inf)
    for _ in range(count):
        if method=="variance":
            score = np.einsum("ij,ij->j",c,c)/(c.diagonal()+noise)
        else:
            # The pool was already shuffled. Pick the first item initially,
            # then minimise similarity to the closest previously chosen item.
            score = -nearest
        score[used] = -np.inf
        j = int(score.argmax())
        used[j] = True
        result.append(j)
        if method=="variance":
            c -= np.outer(c[:,j],c[j])/(c[j,j]+noise)
            if np.min(c.diagonal()) < -1e-8:
                raise ArithmeticError("indefinite covariance update")
        else:
            nearest = np.maximum(nearest,k[:,j])
    return np.array(result)
