"""Native MetaHuman face board, one Maya namespace at a time."""
from maya import cmds as c
from maya.api import OpenMaya as om
import numpy as np

def selected():
    names=c.ls(sl=True,long=True,type='transform') or []
    if len(names)!=1 or not names[0].split('|')[-1].split(':')[-1].startswith('CTRL_'):
        raise ValueError('Select one MetaHuman face board control.')
    ns=names[0].split('|')[-1].rpartition(':')[0]
    prefix=ns+':' if ns else ''
    if '|'+prefix+'GRP_faceGUI|' not in names[0]+'|':
        raise ValueError('Select a control inside the MetaHuman face board.')
    validate(prefix)
    return prefix

def validate(ns):
    if c.namespaceInfo(currentNamespace=True)!=':': raise ValueError('Switch Maya to root namespace.')
    if c.upAxis(q=True,axis=True)!='y' or c.currentUnit(q=True,linear=True)!='cm':
        raise ValueError('Use Y up and centimetres.')
    needed=['GRP_faceGUI','CTRL_expressions','FACIAL_C_Jaw','CTRL_C_jaw']+[
        'CTRL_'+s+'_'+a for s in 'LR' for a in ('brow_down','eye_blink','mouth_corner')]
    nodes=[ns+p+'_lod0_mesh' for p in ('head','teeth','eyeLeft','eyeRight')]
    for n in nodes+[ns+k for k in needed]:
        if len(c.ls(n,long=True))!=1: raise ValueError('Missing or ambiguous MetaHuman part '+n)
    hist=set(c.listHistory(nodes[0]) or [])
    rl=[n for n in hist if c.nodeType(n)=='embeddedNodeRL4']
    if len(rl)!=1 or c.getAttr(rl[0]+'.lod')!=0 or ns+'CTRL_expressions' not in hist:
        raise ValueError('An active native MetaHuman RigLogic face at LOD 0 is required.')
    for n in nodes[1:]:
        if rl[0] not in c.listHistory(n): raise ValueError('Mismatched RigLogic mesh '+n)
    for k in needed[3:]:
        if ns+k not in hist: raise ValueError('Disconnected control '+k)
    return nodes

def meshes(ns):
    result=[]
    for node in validate(ns):
        sel=om.MSelectionList()
        shape=c.listRelatives(node,s=True,ni=True,f=True,type='mesh') or []
        if len(shape)!=1: raise ValueError('Ambiguous mesh '+node)
        sel.add(shape[0])
        result.append(om.MFnMesh(sel.getDagPath(0)))
    return result

def points(ms):
    return np.concatenate([np.asarray(m.getPoints(om.MSpace.kWorld))[:,:3] for m in ms])

def channels(ns):
    result={}
    for path in c.listRelatives(ns+'GRP_faceGUI',ad=True,type='transform',f=True):
        node=path.split('|')[-1]
        if not node.startswith(tuple(ns+'CTRL_'+s+'_' for s in 'CLR')): continue
        if len(c.ls(node))!=1: raise ValueError('Ambiguous '+node)
        for axis in 'XY':
            a=node+'.translate'+axis
            if not c.getAttr(a,keyable=True):continue
            key='t'+axis.lower()
            bounds=[v for enabled,v in zip(c.transformLimits(node,q=True,**{'e'+key:True}),c.transformLimits(node,q=True,**{key:True})) if enabled]
            if len(bounds)!=2 or bounds[0]>=bounds[1]:continue
            if c.getAttr(a,lock=True) or c.connectionInfo(a,isDestination=True):
                if node.endswith('_mouth_lipsPressD') and c.connectionInfo(a,sourceFromDestination=True)==a.replace('lipsPressD','lipsPressU'):
                    continue
                raise ValueError('Locked or connected channel '+a)
            v=c.getAttr(a)
            if abs(v-np.clip(c.attributeQuery('translate'+axis,node=node,listDefault=True)[0],*bounds))>1e-6:
                if not (node.endswith('_nose_wrinkleUpper') and axis=='Y' and v==bounds[1]):
                    raise ValueError('Reset to neutral first. '+a)
            result[a[len(ns):]]=(v,bounds)
    return result

def sample(ns):
    ms=meshes(ns)
    rest=points(ms)
    records=[]
    controls=channels(ns)
    for plug,(base,bounds) in controls.items():
        for end in bounds:
            if abs(end-base)<1e-6: continue
            try:
                c.setAttr(ns+plug,end)
                delta=points(ms)-rest
                if np.max(abs(delta))>1e-4:
                    records.append((plug,base,end,delta.astype('f')))
            finally:
                c.setAttr(ns+plug,base)
    if not records or not np.allclose(points(ms),rest,rtol=0,atol=1e-4):
        raise ValueError('Board did not respond or return to neutral.')
    plugs,origin,limits,deltas=map(np.asarray,zip(*records))
    for k in ['C_jaw']+[s+'_'+p for s in 'LR' for p in ('eye_blink','mouth_corner','brow_down')]:
        if 'CTRL_'+k+'.translateY' not in plugs:raise ValueError('Inactive control '+k)
    return dict(plugs=plugs,origin=origin,limits=limits,deltas=deltas,rest=rest,
                offsets=np.cumsum([0]+[m.numVertices for m in ms]))


