"""Synthetic as-of capture and strictly-past RV readiness contracts."""
from pathlib import Path
import sys
import datetime as dt
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.warm836 import asof,history_ready

versions=[dict(local=dt.date(2014,4,8),level=1.),dict(local=dt.date(2014,7,30),level=2.),
          dict(local=dt.date(2014,10,8),level=3.)]
assert asof(versions,dt.date(2014,4,8)) is None
assert asof(versions,dt.date(2014,4,9))['level']==1.
assert asof(versions,dt.date(2014,7,30))['level']==1.
assert asof(versions,dt.date(2014,7,31))['level']==2.
changed=[dict(row) for row in versions];changed[-1]['level']=10000.
assert asof(versions,dt.date(2014,7,31))==asof(changed,dt.date(2014,7,31))
axis=np.arange(np.datetime64('2014-06-09'),np.datetime64('2014-09-01'))
ok=np.ones(len(axis),bool);origin=axis[30]
assert history_ready(axis,ok,origin)
assert not history_ready(axis,ok,axis[21])
future=ok.copy();future[axis>=origin]=False
assert history_ready(axis,future,origin)
assert history_ready(axis[axis<origin],ok[axis<origin],origin)
past=ok.copy();past[29]=False
assert not history_ready(axis,past,origin)
Path(__file__).with_name('synthetic.json').write_text(json.dumps(dict(passed=True,
    same_day_exclusion=True,future_capture_invariant=True,strict22past=True,
    future_RV_invariant=True))+'\n')
print('PASS: capture same-day/future exclusion and strict RV22 physical prefixes')
