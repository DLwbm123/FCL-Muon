"""Frozen two-direction, two-length comparison. These functions read no labels."""
from math import isfinite

ARMS = ('start','F_low','W_low','F_high','W_high')
EPS=1e-9


def contrast(y):
    f,w,F,W = (y[a] for a in ARMS[1:])
    d_lo,d_hi,s_f,s_w = w-f,W-F,F-f,W-w
    D,S=(d_lo+d_hi)/2,(s_f+s_w)/2
    I=d_hi-d_lo
    assert abs(I-(s_w-s_f))<=1e-8 and abs(D+S-(W-f))<=1e-8
    return dict(low_direction=d_lo,high_direction=d_hi,fed_length=s_f,reg_length=s_w,
                direction=D,length=S,interaction=I,total=W-f)


def four_cells(f,w,A):
    import numpy as np
    assert f.shape==w.shape==(24,768,32) and A.shape==(24,32,768)
    assert np.isfinite([f,w]).all() and np.isfinite(A).all()
    assert np.array_equal(f,f.astype('f')) and np.array_equal(w,w.astype('f'))
    norms=[np.linalg.norm(x) for x in (f,w)]
    assert all(x>0 and isfinite(x) for x in norms)
    s=norms[1]/norms[0]
    assert s>1
    model=dict(start=np.zeros_like(f),F_low=f,W_low=w/s,F_high=s*f,W_high=w)
    gram=A@A.transpose(0,2,1)
    def physical(d):
        return float(np.sqrt(np.sum((d@gram)*d)))
    cosine=float(np.sum(f*w)/(norms[0]*norms[1]))
    checks={}
    for arm in ARMS:
        x=model[arm].astype('f').astype(float)
        model[arm]=x
        high=arm.endswith('high')
        target=w if high else f
        source=w if arm.startswith('W') else f
        size=float(np.linalg.norm(x))
        actual=physical(x)
        if arm=='start':
            assert size==actual==0
            norm_error=weight_error=0.
            same=None
        else:
            norm_error=abs(size/norms[int(high)]-1.)
            weight_error=abs(actual/physical(target)-1.)
            same=float(np.sum(x*source)/(size*np.linalg.norm(source)))
            assert max(norm_error,weight_error,abs(1.-same))<=1.e-5
        checks[arm]=dict(norm_B=size,norm_BA=actual,norm_rel_error=norm_error,
                         weight_rel_error=weight_error,cos_source=same,cos_FW=cosine,scale=s)
    return model,checks
