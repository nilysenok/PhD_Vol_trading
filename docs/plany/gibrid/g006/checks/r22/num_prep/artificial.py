"""Frozen NUM fixture only; no source or old S loader."""
from pathlib import Path
import hashlib
import json
import sys
from adapter import KINDS,digest,Stop

HERE=Path(__file__).resolve().parent
NUM=HERE.parent/'num'


def verify_num():
    path=NUM/'FROZEN_NUM_SYNTHETIC.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='5c99dc1b13b716496830fc719ca3edee78758eaa445d7a0bc281a991e95b546f':
        raise Stop('frozen NUM differs')
    for name,value in json.loads(path.read_text())['files'].items():
        if hashlib.sha256((NUM/name).read_bytes()).hexdigest()!=value:
            raise Stop('NUM byte changed after its seal')


def make():
    verify_num()
    sys.path.insert(0,str(NUM))
    from fixture import day
    from exporter import refine
    blocks=[]
    for kind in ['cold','dependent','positive','positive']:
        frame=day(kind)
        if len(blocks)==3:
            frame['s']='2015-04-06';frame['source_cut']='2015-04-05'
        values,failures=refine(frame)
        if failures:
            raise Stop('unexpected fixture refinement')
        blocks.append({k:values.get(k,[]) for k in KINDS})
    pin=dict(id='NUM_PREP_SYN_001',artificial=True,
             source='frozen independent NUM artificial fixture',
             blocks=[dict(id=f'S{i+1}',sha256=digest(value)) for i,value in enumerate(blocks)])
    return blocks,pin
