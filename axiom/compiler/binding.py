"""Finite-state sum-product with explicit shared categorical variables.

Keep a symbol assignment only between its first and last occurrences. No state
is reused between examples. This is exact for independent latent variables and
the supplied equality constraints, up to floating point summation.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np
from axiom.compiler.marginal import transitions


@dataclass(frozen=True)
class Step:
    variable: int
    entering: bool
    before: tuple
    after: tuple
    destinations: np.ndarray


@dataclass(frozen=True)
class Schedule:
    layout: tuple
    steps: tuple[Step,...]
    variables: int

    @property
    def work(self):
        return {"peak_live_variables":max(len(s.after) for s in self.steps),
                "peak_state_values":max(8*4**len(s.after) for s in self.steps),
                "transitions_per_case":sum(s.destinations.shape[1] for s in self.steps),
                "compiled_bytes":sum(s.destinations.nbytes for s in self.steps)}


def compile_binding(layout):
    if (not isinstance(layout,(tuple,list)) or not 1<=len(layout)<=8
            or any(type(k) is not int or not 0<=k<8 for k in layout)
            or set(layout)!=set(range(max(layout)+1))):
        raise ValueError("use 1..8 operations with contiguous zero-based variable indices")
    return _compile(tuple(layout))


@lru_cache(maxsize=32)
def _compile(layout):
    active = ()
    steps = []
    for pos,v in enumerate(layout):
        new = v not in active
        remaining = layout[pos+1:]
        after = tuple(k for k in active if k in remaining)
        if new and v in remaining:
            after += (v,)
        groups = list(product(range(4),repeat=len(active)))
        width = 4 if new else 1
        symbols = np.empty((len(groups),width),dtype=np.intp)
        post = np.empty_like(symbols)
        for j,labels in enumerate(groups):
            assignment = dict(zip(active,labels))
            for choice in range(width):
                if new:
                    assignment[v] = choice
                symbols[j,choice] = assignment[v]
                index = 0
                for k in after:
                    index = 4*index+assignment[k]
                post[j,choice] = index
        # Edge order matches (live assignments, accumulator, new choice).
        lookup = transitions()[:,np.arange(8)[None,:,None],symbols[:,None,:]]
        target = (lookup+8*post[:,None,:]).reshape(8,-1).astype("<u2")
        target.flags.writeable = False
        steps.append(Step(v,new,active,after,target))
        active = after
    if active:
        raise ArithmeticError("unreleased variable")
    return Schedule(layout,tuple(steps),max(layout)+1)


def validate(probabilities,operands,schedule):
    p = np.asarray(probabilities,dtype=np.float64)
    x = np.asarray(operands)
    if (p.ndim!=3 or not 1<=len(p)<=8192 or p.shape[1:]!=(schedule.variables,4)
            or not np.isfinite(p).all() or (p<0).any()
            or not np.allclose(p.sum(2),1,atol=1e-8,rtol=0)
            or x.shape!=(len(p),len(schedule.layout)+1)
            or not np.issubdtype(x.dtype,np.integer) or x.min()<0 or x.max()>7):
        raise ValueError("invalid variable probabilities or operands")
    return p,x


def execute_shared(probabilities,operands,layout,*,trace=False):
    """Input [N,V,4] once per variable, operands [N,L+1], layout [L]."""
    plan = compile_binding(layout)
    p,x = validate(probabilities,operands,plan)
    outputs = []
    # Bound intp buffers for the scatter-add step, even at the largest live width.
    stride = min(512,262144//max(s.destinations.shape[1] for s in plan.steps))
    for start in range(0,len(x),stride):
        a = x[start:start+stride]
        z = p[start:start+stride]
        state = np.eye(8)[a[:,0]]
        log = [state]
        for j,s in enumerate(plan.steps):
            count = 8*4**len(s.after)
            edges = s.destinations[a[:,j+1]]+(count*np.arange(len(a)))[:,None]
            if s.entering:
                values = state[:,:,None]*z[:,None,s.variable,:]
            else:
                values = state
            state = np.bincount(edges.ravel(),weights=values.ravel(),
                                minlength=count*len(a)).reshape(len(a),count)
            if trace:
                log.append(state.reshape(len(a),-1,8).sum(1))
        outputs.append(np.stack(log,axis=1) if trace else state)
    return np.concatenate(outputs)


def fuse(a,b):
    """Product of two independent source likelihoods with a uniform class prior.

    Interpreting softmax vectors as such likelihoods is an empirical modelling
    assumption. The computation does not guarantee calibrated probabilities.
    """
    x,y = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if (x.shape!=y.shape or not 2<=x.ndim<=3 or x.shape[-1]!=4
            or any(np.any(z<0) or not np.isfinite(z).all()
                   or not np.allclose(z.sum(-1),1,atol=1e-8,rtol=0) for z in (x,y))):
        raise ValueError("invalid source probabilities")
    joint = x*y
    total = joint.sum(-1,keepdims=True)
    if np.any(total<=0):
        raise ValueError("sources have disjoint support")
    return joint/total
