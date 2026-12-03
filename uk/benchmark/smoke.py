"""Synthetic-data interface and probability checks before the real benchmark."""
from pathlib import Path
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]))
import numpy as np
from models import RiskModel,Calibrator,grids

rng=np.random.default_rng(30);x=rng.normal(size=(100,6));y=rng.integers(0,2,(100,3))
for name,grid in grids().items():
    m=RiskModel(name,grid[0]).fit(x,y);s,p,q=m.predict(x)
    assert s.shape==(100,) and np.isfinite(s).all() and np.all((s>=0)&(s<=1))
    if p is not None:assert p.shape==(100,3)
    if q is not None:assert np.allclose(q.sum(1),1) and np.all(s>=p.max(1)-1e-10)
    c=Calibrator().fit(s,y.max(1));a=c.predict(s)
    assert np.all(np.diff(a[np.argsort(s)])>=-1e-10)
    print(name,'passed',flush=True)
