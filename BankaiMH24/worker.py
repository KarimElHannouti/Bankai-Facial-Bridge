"""Run with a Python environment containing NumPy and SciPy."""
import sys
import numpy as np
from .geometry import calibrate
from .solver import solve

def run(source,profile,output,fps):
    with np.load(source,allow_pickle=False) as src,np.load(profile,allow_pickle=False) as b:
        if 'neutral' not in src:raise ValueError('Export a GNM cache with actor neutral.')
        cal=calibrate(src['neutral'],src['triangles'])
        v=src['vertices']
        if v.ndim!=3 or v.shape[1:]!=cal.rest.shape or not len(v) or not np.isfinite(v).all():
            raise ValueError('Invalid GNM vertices. Expected frames x vertices x 3.')
        rate=float(src['fps'].item())
        if not (np.isfinite(rate) and rate>0 and np.isfinite(fps) and fps>0):
            raise ValueError('Invalid frame rate.')
        board=dict(b)
        result=solve(v,src['triangles'],cal,board)
        curves=result['curves']
        times=np.arange(len(v))*fps/rate
        dst=np.unique(np.r_[np.arange(np.ceil(times[-1])),times[-1]])
        values=np.stack([np.interp(dst,times,c) for c in curves.values()])
        if not np.isfinite(values).all():raise ValueError('Nonfinite keys.')
        np.savez_compressed(output,plugs=list(curves),values=values,times=dst)
        print(len(dst),'samples',len(curves),'channels')
if __name__=='__main__':run(*sys.argv[1:4],float(sys.argv[4]))
