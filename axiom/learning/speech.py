"""CPU speech classifier on eight temporal bins of thirteen MFCC coefficients."""
from dataclasses import dataclass
import numpy as np
from axiom.learning.glyph import softmax

SHAPES = ((104,),(104,),(24,104),(24,),(4,24),(4,))
NAMES = ("mean","std","w1","b1","w2","b2")


def features(x):
    v = np.asarray(x,dtype=np.float32)
    if (v.ndim!=2 or v.shape[1]!=104 or not 1<=len(v)<=8192
            or not np.isfinite(v).all() or np.abs(v).max()>32):
        raise ValueError("expected pooled speech coefficients [batch,104]")
    return v


def transform(x,floor=.0001):
    v = features(x)
    if not .0001<=floor<=1:
        raise ValueError("invalid normalisation")
    return v.mean(0,dtype=np.float64).astype("f4"),np.maximum(v.std(0,dtype=np.float64),floor).astype("f4")


@dataclass(frozen=True)
class Voice:
    first: int
    mean: np.ndarray
    std: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def __post_init__(self):
        if type(self.first) is not int or self.first not in (0,6):
            raise ValueError("invalid speech alphabet")
        for name,shape in zip(NAMES,SHAPES):
            a = np.array(getattr(self,name),dtype=np.float32,copy=True,order="C")
            if (a.shape!=shape or not np.isfinite(a).all() or np.abs(a).max()>100
                    or (name=="std" and a.min()<np.float32(.0001))):
                raise ValueError("invalid speech model parameter")
            a.flags.writeable = False
            object.__setattr__(self,name,a)

    def logits(self,x):
        z = (features(x)-self.mean)/self.std
        return np.maximum(0,z@self.w1.T+self.b1)@self.w2.T+self.b2

    def probabilities(self,x):
        return softmax(self.logits(x))

    def flatten(self):
        return np.concatenate([getattr(self,k).ravel() for k in NAMES]).astype("<f4")

    @classmethod
    def restore(cls,first,row):
        sizes = np.cumsum([int(np.prod(s)) for s in SHAPES])
        if np.shape(row)!=(sizes[-1],):
            raise ValueError("wrong speech state length")
        return cls(first,*(a.reshape(s) for a,s in zip(np.split(row,sizes[:-1]),SHAPES)))


def train(first,x,y,mean,std,seed,cfg):
    import torch
    from torch import nn
    import torch.nn.functional as F
    v = features(x)
    if (np.shape(y)!=(len(v),) or not np.issubdtype(np.asarray(y).dtype,np.integer)
            or np.min(y)<0 or np.max(y)>3 or cfg["width"]!=24 or not 1<=cfg["steps"]<=1000):
        raise ValueError("invalid speech training configuration")
    samples = torch.from_numpy((v-mean)/std)
    labels = torch.tensor(y,dtype=torch.long)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(104,24),nn.ReLU(),nn.Linear(24,4))
        optimizer = torch.optim.AdamW(net.parameters(),lr=cfg["rate"],weight_decay=cfg["decay"])
        history = []
        for _ in range(cfg["steps"]):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(samples),labels)
            history.append(float(loss.detach()))
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            logits = net(samples)
            history.append(float(F.cross_entropy(logits,labels)))
        model = Voice(first,mean,std,*(p.detach().numpy() for p in net.parameters()))
        error = float(np.max(np.abs(model.logits(v)-logits.numpy())))
        if error>1e-4 or not np.isfinite(history).all():
            raise ArithmeticError("training diverged or disagreements with inference")
    return model,np.array(history,dtype="<f4"),error
