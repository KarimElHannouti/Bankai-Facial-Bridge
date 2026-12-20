"""Metres throughout. Row vectors, Y up, face toward positive Z."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import os
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SIDES = ('R', 'L')
AXES = ('x', 'y', 'z')

def unit(v):
    magnitude=np.linalg.norm(v)
    if magnitude <= np.finfo(float).eps: raise ValueError('Degenerate facial axes')
    return v/magnitude

def sphere(p):
    p=np.asarray(p,float)
    origin=p.mean(0)
    q=p-origin
    system=np.column_stack((2*q,np.ones(len(q))))
    sol,_,rank,_=np.linalg.lstsq(system,(q*q).sum(1),rcond=None)
    if rank<4: raise ValueError('Invalid eye geometry')
    return origin+sol[:3]

def align(src,dst):
    a=src-src.mean(0)
    b=dst-dst.mean(0)
    u,_,vt=np.linalg.svd(a.T@b)
    u[:,-1]*=np.sign(np.linalg.det(u@vt))
    return u@vt

def canonical(p,eyes,lower):
    centers=np.array([sphere(p[idx]) for idx in eyes])
    origin=centers.mean(0)
    x=unit(centers[1]-centers[0])
    z=unit(np.cross(x,origin-p[lower].mean(0)))
    basis=np.stack((x,np.cross(z,x),z),axis=1)
    return (p-origin)@basis,centers,origin,basis

def lip_samples(p,upper,lower,count):
    """Match opposite margins by 3D proximity at uniform lateral stations."""
    a,b=p[upper],p[lower]
    dist=cdist(a,b)**2
    left=max(a[:,0].min(),b[:,0].min())
    right=min(a[:,0].max(),b[:,0].max())
    if left>=right: raise ValueError('Lips do not overlap laterally')
    pairs=[]
    for x in np.linspace(left,right,count+2)[1:-1]:
        cost=dist+(a[:,0,None]-x)**2+(b[None,:,0]-x)**2
        i,j=np.unravel_index(cost.argmin(),cost.shape)
        pairs.append((upper[i],lower[j]))
    return np.array(pairs)

def nearest(p,indices,position):
    return indices[np.linalg.norm(p[indices]-position,axis=1).argmin()]

@dataclass
class Calibration:
    rest: np.ndarray
    regions: dict
    pairs: np.ndarray
    eyes: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    skull: np.ndarray
    chest: np.ndarray
    triangles: np.ndarray

    @property
    def head_offset(self):
        return self.origin-self.rest[self.chest].mean(0)

    @property
    def scale(self):
        return np.linalg.norm(self.eyes[1]-self.eyes[0])

    def points(self,v):
        return np.stack([v[...,idx,:].mean(-2) for idx in self.regions.values()],axis=-2)

    def save(self,path):
        np.savez_compressed(path,rest=self.rest,pairs=self.pairs,eyes=self.eyes,
            origin=self.origin,axes=self.axes,skull=self.skull,chest=self.chest,
            triangles=self.triangles,head_offset=self.head_offset,
            **{'region_'+k:i for k,i in self.regions.items()})

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            regions={k.removeprefix('region_'):a[k] for k in a.files if k.startswith('region_')}
            return cls(regions=regions,**{k:a[k] for k in cls.__annotations__ if k!='regions'})

def topology(model=None,extras=None):
    """Read static semantic masks only. No GNM prediction or fitting."""
    if model is None: model=os.getenv('BANKAI_HEAD_MODEL') or Path.home()/'.cache/gnm/models/v4_0/gnm_head.npz'
    if extras is None: extras=os.getenv('BANKAI_VERTEX_GROUPS') or PROJECT/'GNM/gnm/prediction/data/fitter/vertex_groups'
    with np.load(model,allow_pickle=False) as a:
        g=dict(zip(a['vertex_group_names'].tolist(),a['vertex_groups']>0))
        v=a['template_vertex_positions'].astype(float)
        tri=a['triangles']
        joint=np.argmax(a['skinning_weights'],axis=0)
        names=a['joint_names'].tolist()
        g['skull']=g['skin_exterior'] & (joint==names.index('head')) & (v[:,1]>v[g['eyes'],1].max())
        g['chest']=g['skin_exterior'] & (joint==names.index('neck')) & (v[:,1]<a['template_joint_positions'][names.index('neck'),1])
    with np.load(Path(extras)/'tongue_tip.npz',allow_pickle=False) as a:
        g['tip']=a['tongue_tip']>0
    return v,tri,g

def calibrate(neutral,triangles,semantic=None,count=7):
    """Explicit neutral mesh or neutral hold. No automatic take-frame selection."""
    template,tri,g=topology() if semantic is None else semantic
    if not np.array_equal(triangles,tri): raise ValueError('Unexpected source triangle order')
    v=np.asarray(neutral,float)
    if v.ndim==3:
        # Align the hold before averaging so small head turns cannot shrink the face.
        base=np.median(v,axis=0)[g['skull']]
        v=np.median([(p-p[g['skull']].mean(0))@align(p[g['skull']],base)+base.mean(0) for p in v],axis=0)
    if v.shape!=template.shape or not np.isfinite(v).all(): raise ValueError('Invalid neutral')
    idx=lambda name:np.flatnonzero(g[name])
    eyes=[idx(name+'_eye') for name in ('right','left')]
    p,centers,o,r=canonical(v,eyes,idx('lower_teeth_and_gums'))
    pairs=lip_samples(p,idx('upper_lip'),idx('lower_lip'),count)
    regions={}
    for i,(u,l) in enumerate(pairs):
        regions['upper'+str(i)]=[u]
        regions['lower'+str(i)]=[l]
    for side,word,sign,ei in zip(SIDES,('right','left'),(-1,1),eyes):
        corners=[ids[np.argmax(sign*p[ids,0])] for ids in (idx('upper_lip'),idx('lower_lip'))]
        regions['corner'+side]=corners
        socket=np.flatnonzero(g['eye_sockets'] & (sign*p[:,0]>0))
        center=(sphere(v[ei])-o)@r
        for name,direction in [('lidU',1),('lidD',-1)]:
            edge=socket[(p[socket,1]-p[socket,1].mean())*direction>0]
            target=np.array([center[0],np.median(p[edge,1]),p[edge,2].max()])
            regions[name+side]=[nearest(p,edge,target)]
        brow=idx(word+'_brow_region')
        for label,subset in [('In',brow[abs(p[brow,0])<=abs(center[0])]),
                             ('Out',brow[abs(p[brow,0])>abs(center[0])])]:
            regions['brow'+label+side]=subset
        regions['pupil'+side]=np.intersect1d(ei,idx('pupils'))
        regions['cheek'+side]=idx(word+'_infraorbital_region')
    regions['tip']=idx('tip')
    regions['jaw']=np.flatnonzero(g['lower_teeth_and_gums'] & g['teeth'])
    if any(len(i)==0 for i in regions.values()):raise ValueError('Missing semantic landmarks')
    return Calibration(v,{k:np.asarray(i) for k,i in regions.items()},pairs,centers,o,r,
                       idx('skull'),idx('chest'),tri)

def track(v,cal):
    """Motion in actor coordinates plus independent skull and chest transforms."""
    v=np.asarray(v)
    if v.ndim!=3 or v.shape[1:]!=cal.rest.shape or not len(v) or not np.isfinite(v).all():
        raise ValueError('Invalid capture')
    def motion(idx):
        ref=cal.rest[idx]
        return np.array([align(ref,p[idx]) for p in v]),v[:,idx].mean(1)
    rot,center=motion(cal.skull)
    torso,base=motion(cal.chest)
    origin=center+(cal.origin-cal.rest[cal.skull].mean(0))@rot
    local=(cal.points(v)-origin[:,None])@rot.transpose(0,2,1)@cal.axes
    rest=(cal.points(cal.rest)-cal.origin)@cal.axes
    head=(origin-base)[:,None]@torso.transpose(0,2,1)
    return local-rest,cal.axes.T@rot@torso.transpose(0,2,1)@cal.axes,(head[:,0]-cal.head_offset)@cal.axes
