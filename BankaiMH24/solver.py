"""Calibrated board-only facial solve. No source take or animation presets."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import ROOT, Calibration, SIDES, sphere, track

def board_regions(board,count):
    """Derive target landmarks from the native rig's measured responses."""
    v=board['rest']
    d=board['deltas']
    keys=board['plugs']
    offsets=board['offsets']
    def response(name):
        ids=np.flatnonzero((keys=='CTRL_'+name+'.translateY') & (board['limits']>board['origin']))
        if len(ids)!=1: raise ValueError('Missing or ambiguous target response '+name)
        return np.linalg.norm(d[ids.item()],axis=1)
    def peak(name):
        return response(name).argmax()
    eyes=[]
    regions={}
    # Eye mesh order is specified by the native board adapter.
    for side,part in zip(SIDES,('eyeRight','eyeLeft')):
        i=('head','teeth','eyeLeft','eyeRight').index(part)
        idx=np.arange(offsets[i],offsets[i+1])
        eyes.append(sphere(v[idx]))
        regions['pupil'+side]=[idx[v[idx,2].argmax()]]
        for key,control in [('corner','mouth_corner'),('lidU','eye_eyelidU'),
                            ('lidD','eye_eyelidD'),('browIn','brow_raiseIn'),
                            ('browOut','brow_raiseOut'),('cheek','eye_cheekRaise')]:
            regions[key+side]=[peak(side+'_'+control)]
    regions['tip']=[peak('C_tongue_tipMove')]
    teeth=np.arange(offsets[1],offsets[2])
    regions['jaw']=teeth[response('C_teethD')[teeth]>response('C_teethU')[teeth]]
    corners=[v[regions['corner'+s][0],0] for s in SIDES]
    stations=np.linspace(*corners,count+2)[1:-1]
    for label,letter in [('upper','U'),('lower','D')]:
        names=['C_mouth_sticky'+letter]+[s+'_mouth_sticky'+zone+letter
                    for s in SIDES for zone in ('Inner','Outer')]
        influence=np.stack([response(k) for k in names])
        peaks=(influence/influence.max(1,keepdims=True)).max(0)
        for i,x in enumerate(stations):
            # One lateral sampling interval defines the search scale.
            score=peaks/(1+((v[:,0]-x)/(np.ptp(corners)/(count+1)))**2)
            regions[label+str(i)]=[int(score.argmax())]
    return regions,np.array(eyes)

def features(points,names,pair_count):
    """Point coordinates and lip separation at every opposing landmark pair."""
    gap=points[..., :2*pair_count:2,1]-points[...,1:2*pair_count:2,1]
    return np.concatenate((points.reshape(*points.shape[:-2],-1),gap),axis=-1)

def fit(target,columns,iterations=256):
    """Nonnegative bounded least squares with endpoint basis functions."""
    # Projected accelerated gradient with a data-dependent Lipschitz bound.
    rate=np.linalg.norm(columns,ord=2)**2
    if not rate>0: raise ValueError('Empty board response')
    x=np.zeros((len(target),len(columns)))
    y=x.copy()
    t=1.
    for _ in range(iterations):
        z=np.clip(y-((y@columns-target)@columns.T)/rate,0.,1.)
        t_new=(1+np.sqrt(1+4*t*t))/2
        y=z+(t-1)/t_new*(z-x)
        x,t=z,t_new
    return x

def solve(vertices,triangles,cal,board):
    """Source metres to board plugs and a separate head transform in Maya units."""
    if not np.array_equal(triangles,cal.triangles):raise ValueError('Topology mismatch')
    local,relative,translation=track(vertices,cal)
    names=list(cal.regions)
    count=len(cal.pairs)
    regions,eyes=board_regions(board,count)
    ratio=np.linalg.norm(eyes[1]-eyes[0])/cal.scale
    goal=local*ratio
    deltas=board['deltas']
    design=np.stack([deltas[:,regions[k]].mean(1) for k in names],axis=1).astype(float)
    plugs=board['plugs']
    # The jaw drives lower teeth. Independent dental offsets would hide a jaw error.
    enabled=np.array([not k.startswith('CTRL_C_teeth') for k in plugs])
    matrix=features(design,names,count)
    enabled &= np.any(matrix!=0,axis=1)
    target=features(goal,names,count)
    # Penalize competing controls and weak channels relative to measured displacement.
    neutral=cal.points(cal.rest)@cal.axes
    fixed={}
    for side in SIDES:
        u,d=[names.index("lid"+k+side) for k in "UD"]
        gap=neutral[u,1]-neutral[d,1]
        if gap<=0:raise ValueError("Invalid neutral eyelids")
        blink="CTRL_"+side+"_eye_blink.translateY"
        ids=np.flatnonzero(plugs==blink)
        stroke=design[ids,d,1]-design[ids,u,1]
        close=ids[stroke.argmax()]
        widen=ids[stroke.argmin()]
        if stroke.min()>=0 or stroke.max()<=0:raise ValueError("Unsupported eyelids")
        demand=(local[:,d,1]-local[:,u,1])/gap
        fixed[close]=np.clip(demand,0,1)
        fixed[widen]=np.clip(demand*stroke.max()/stroke.min(),0,1)
        enabled[ids]=False
        # Reserve vertical opening for the blink, avoiding opposing lid offsets.
        for key in ("eyelidU","eyelidD"):
            enabled[plugs=="CTRL_"+side+"_eye_"+key+".translateY"]=False
    # Match the moving brow ridge, excluding the temple and forehead margins.
    from .geometry import align
    skull=vertices[:,cal.skull]
    ref=cal.rest[cal.skull]
    undo=np.array([align(p,ref) for p in skull])@cal.axes
    for side in SIDES:
        ids=np.flatnonzero([p.startswith("CTRL_"+side+"_brow_") for p in plugs])
        if not len(ids):raise ValueError("Missing brow controls")
        points=[]
        for label in ("In","Out"):
            name="brow"+label+side
            index=names.index(name)
            points.append(index)
            group=cal.regions[name]
            # Sample the projecting brow ridge instead of the nose or temple.
            canonical=(cal.rest[group]-cal.origin)@cal.axes*ratio
            x=abs(canonical[:,0])
            if label=="In":
                group=group[x>=np.median(x)]
            canonical=(cal.rest[group]-cal.origin)@cal.axes*ratio
            x=abs(canonical[:,0])
            band=np.argsort(abs(x-np.median(x)))[:2*int(np.ceil(np.sqrt(len(x))))]
            crest=band[np.argsort(-canonical[band,2])[:int(np.ceil(np.sqrt(len(band))))]]
            subset=group[crest]
            head=board["rest"][:board["offsets"][1]]-eyes.mean(0)
            target_ids=np.argsort(np.linalg.norm(head-canonical[crest].mean(0),axis=1))[:len(subset)]
            regions[name]=target_ids
            design[:,index]=deltas[:,target_ids].mean(1)
            localB=(vertices[:,subset].mean(1)-skull.mean(1))[:,None]@undo
            baseB=(cal.rest[subset].mean(0)-ref.mean(0))@cal.axes
            goal[:,index]=(localB[:,0]-baseB)*ratio
        # Fit vertical motion and horizontal compression separately on each side.
        basis=design[ids][:,points,:2].reshape(len(ids),-1)
        desired=goal[:,points,:2].reshape(len(vertices),-1)
        reg=np.linalg.norm(basis,axis=1).mean()/np.sqrt(len(group))
        response=fit(np.pad(desired,((0,0),(0,len(ids)))),np.hstack((basis,np.eye(len(ids))*reg)))
        for i,w in zip(ids,response.T):fixed[i]=w
        enabled[ids]=False
    matrix=features(design,names,count)
    target=features(goal,names,count)
    for i,w in fixed.items():
        target-=w[:,None]*matrix[i]
    basis=matrix[enabled]
    scale=np.median(np.linalg.norm(basis,axis=1))
    reg=np.eye(len(basis))*scale
    weights=fit(np.pad(target,((0,0),(0,len(basis)))),np.hstack((basis,reg)))
    curves={}
    for i,w in fixed.items():
        curves.setdefault(str(plugs[i]),np.full(len(vertices),board["origin"][i]))
        curves[str(plugs[i])]+=w*(board["limits"][i]-board["origin"][i])
    for plug,base,end,w in zip(plugs[enabled],board['origin'][enabled],board['limits'][enabled],weights.T):
        curves.setdefault(str(plug),np.full(len(vertices),base))
        curves[str(plug)]+=w*(end-base)
    # Each signed driver on the board uses only the active branch of its curve.
    actual=np.zeros_like(goal)
    for k,b,e,delta in zip(plugs,board['origin'],board['limits'],design):
        if k in curves:
            actual+=np.maximum((curves[k]-b)/(e-b),0)[:,None,None]*delta
    angles=Rotation.from_matrix(relative.transpose(0,2,1)).as_euler('xyz')
    motion=np.column_stack((translation*ratio,np.rad2deg(np.unwrap(angles,axis=0))))
    if not np.isfinite(actual).all() or not np.isfinite(motion).all():raise ValueError('Nonfinite solve')
    return dict(curves=curves,motion=motion,pivot=eyes.mean(0),target=goal,
                predicted=actual,regions=regions,names=names)

