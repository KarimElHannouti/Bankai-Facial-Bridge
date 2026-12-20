"""Bankai 2.4.0-alpha for clean, native MetaHuman faces only."""
import os,subprocess,tempfile
from pathlib import Path
import numpy as np
from maya import cmds as c
from maya.api import OpenMaya as om
from . import target, __version__

ROOT=Path(__file__).resolve().parent.parent

def bake(ns,keys,start):
    target.validate(ns)
    controls=target.channels(ns)
    with np.load(keys,allow_pickle=False) as data:
        names,times,values=data['plugs'],data['times'],data['values']
    if (values.shape!=(len(names),len(times)) or len(set(names))!=len(names)
        or not len(times) or not len(names) or not np.isfinite(values).all()
        or not np.isfinite(times).all() or times[0]!=0 or np.any(np.diff(times)<=0)):
        raise ValueError('Invalid animation data.')
    for name,row in zip(names,values):
        if name not in controls: raise ValueError('Unsupported channel '+name)
        lo,hi=controls[name][1]
        if row.min()<lo-1e-6 or row.max()>hi+1e-6: raise ValueError('Out of range '+name)
    if not c.undoInfo(q=True,state=True):raise ValueError('Enable Maya undo.')
    changed=False
    try:
        c.undoInfo(openChunk=True,chunkName='Bankai facial take')
        try:
            for name,row in zip(names,values):
                for t,v in zip(times,row):
                    if not c.setKeyframe(ns+str(name),time=float(start+t),value=float(v),itt='linear',ott='linear'):
                        raise RuntimeError('Cannot key '+name)
                    changed=True
        finally:c.undoInfo(closeChunk=True)
    except Exception:
        if changed:c.undo()
        raise
    return len(names),len(times)

def defaults():
    roots=[ROOT,ROOT.parent,Path.home()]
    def find(key,relative):
        if os.getenv(key):return os.getenv(key)
        for folder in roots:
            if (folder/relative).is_file():return str(folder/relative)
        return ''
    py=find('BANKAI_PYTHON','head-env/Scripts/python.exe')
    model=find('BANKAI_HEAD_MODEL','.cache/gnm/models/v4_0/gnm_head.npz')
    tip=find('','GNM/gnm/prediction/data/fitter/vertex_groups/tongue_tip.npz')
    if os.getenv('BANKAI_VERTEX_GROUPS'):tip=str(Path(os.environ['BANKAI_VERTEX_GROUPS'])/'tongue_tip.npz')
    return py,model,tip

def apply(source,python,model,tip):
    if not c.undoInfo(q=True,state=True):raise ValueError('Enable Maya undo first.')
    if not Path(model).is_file():raise ValueError('Choose the Google GNM v4 gnm_head.npz model.')
    if not Path(tip).is_file() or Path(tip).name!='tongue_tip.npz':raise ValueError('Choose tongue_tip.npz from GNM vertex_groups.')
    ns=target.selected()
    if not Path(source).is_file() or Path(source).suffix.lower()!='.npz':raise ValueError('Choose a GNM .npz cache.')
    if not Path(python).is_file():raise ValueError('Choose Python with NumPy and SciPy installed.')
    fps=om.MTime(1,om.MTime.kSeconds).asUnits(om.MTime.uiUnit())
    start=c.currentTime(q=True)
    with tempfile.TemporaryDirectory(prefix='Bankai_') as folder:
        profile=Path(folder)/'board.npz'
        keys=Path(folder)/'keys.npz'
        c.undoInfo(openChunk=True,chunkName='Bankai neutral calibration')
        try:np.savez(profile,**target.sample(ns))
        finally:c.undoInfo(closeChunk=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1', BANKAI_HEAD_MODEL=str(Path(model).resolve()), BANKAI_VERTEX_GROUPS=str(Path(tip).resolve().parent))
        for k in ('PYTHONHOME','PYTHONPATH'):env.pop(k,None)
        job=subprocess.run([python,'-m','BankaiMH24.worker',str(Path(source).resolve()),str(profile),str(keys),str(fps)],
            cwd=str(ROOT),env=env,capture_output=True,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if job.returncode:raise RuntimeError(job.stderr[-600:])
        if target.selected()!=ns:raise ValueError('Selection changed.')
        return bake(ns,keys,start)

def show():
    if c.window('bankaiMH',exists=True):c.deleteUI('bankaiMH')
    win=c.window('bankaiMH',title='Bankai  '+__version__+'   |   MetaHuman',widthHeight=(540,390))
    c.columnLayout(adj=True,rs=10)
    c.text(l='Select one face control on a neutral MetaHuman at LOD 0.')
    c.text(l='Face only   /   Keys start at the current frame   /   Use a clean rig')
    def field(label,mask,default=''):
        def choose(*_):
            paths=c.fileDialog2(fileMode=1,fileFilter=mask)
            if paths:c.textFieldButtonGrp(f,e=True,text=paths[0])
        f=c.textFieldButtonGrp(label=label,buttonLabel='Browse',text=default,bc=choose,cw3=(110,320,85),adj=2)
        return f
    source=field('GNM cache','Capture (*.npz)')
    py,head,groups=defaults()
    python=field('Python','Python (python.exe)',py)
    model=field('Head model','Model (gnm_head.npz)',head)
    tip=field('Tongue mask','Mask (tongue_tip.npz)',groups)
    status=c.text(l='No character will be imported.')
    def go(*_):
        try:
            ns=target.selected()
            if c.confirmDialog(title='Confirm face',message='Key '+(ns or 'root namespace')+' at frame '+str(c.currentTime(q=True))+'?',button=['Apply','Cancel'],defaultButton='Cancel',dismissString='Cancel')!='Apply':return
            c.waitCursor(state=True)
            a,b=apply(*[c.textFieldButtonGrp(x,q=True,text=True) for x in (source,python,model,tip)])
            c.text(status,e=True,l=f'{a} channels, {b} samples. Undo once to remove keys.')
        except Exception as exc:
            c.text(status,e=True,l='Stopped. Check the message.')
            c.confirmDialog(title='Bankai stopped',message=str(exc),button=['OK'])
        finally:
            if c.waitCursor(q=True,state=True):c.waitCursor(state=False)
    c.button(l='Apply animation to selected MetaHuman',h=40,bgc=(.08,.38,.38),c=go)
    c.showWindow(win)
