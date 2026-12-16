"""Physical-prefix, target/horizon, bank-mask and provenance checks."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import warm836 as w
from models_v2.gl3v.gibrid import pair591 as p

counts=[]
for tag,cut in [('full','2015-01-01'),('full','2015-04-01'),('T2019','2016-01-01'),('T2019','2018-01-01')]:
    b=w.bank(tag,cut);frame,names=w._frame(tag,cut)
    assert (b['v']<np.datetime64(cut)).all()
    assert (b['s'][:,None]<b['v'][:,:,0]).all()
    assert (b['v'][:,:,0]<b['v'][:,:,1]).all() and (b['v'][:,:,1]<b['v'][:,:,2]).all()
    for k,h in enumerate((1,5,22)):
        y,v=p.labels(frame,b['s'],names,h)
        np.testing.assert_array_equal(y,b['Y'][:,:,k]);np.testing.assert_array_equal(v,b['v'][:,:,k])
    original=p.query(frame,b['s'],names)
    np.testing.assert_allclose(original['B'],b['B'],atol=1e-14,rtol=1e-14)
    assert b['ready'].all() and b['origin_recorded'].all() and b['source_known'].all()
    assert np.isfinite(b['a']).all() and (b['B']>0).all()
    for pos in (0,-1):
        s=b['s'][[pos]];prefix=frame[frame.date<pd.Timestamp(s[0])]
        replay=w.query(tag,s,frame=prefix)
        for field in ('B','a','raw_path','ready','q','c','source_known','source_capture_utc','source_sha256'):
            np.testing.assert_array_equal(replay[field],b[field][[pos]])
    counts.append(dict(branch=tag,cut=cut,origins=len(b['s']),captures=len(np.unique(b['source_capture_utc'])),bank_hash=b['bank_hash']))
assert counts[0]['origins']==83 and counts[0]['captures']==3
# The dated broken RV invalidates the known past path, without consulting native fit flags.
s=np.array(['2015-01-21'],dtype='datetime64[D]')
q=w.query('full',s);j=list(q['names']).index('IRAO')
assert not q['ready'][0,j]
# Same-day exclusion and future capture deletion must leave a physical origin unchanged.
s=np.array(['2014-07-30','2014-07-31'],dtype='datetime64[D]')
state=w.states(s)
assert list(state['source_capture_utc'])==['20140408135043','20140730054230']
real=w._versions
try:
    versions=[dict(a) for a in real()]
    for a in versions:
        if a['local']>=pd.Timestamp('2014-08-01').date():a['level']=10000.
    w._versions=lambda:tuple(versions)
    replay=w.states(s)
    for field in state:np.testing.assert_array_equal(state[field],replay[field])
finally:w._versions=real
payload=json.dumps(dict(passed=True,banks=counts,
    prefix_queries=8,IRAO_window_rejected=True,source_same_day=True,future_capture_invariant=True),indent=2)+'\n'
path=Path(__file__).with_name('api_validation.json')
if '--check' in sys.argv:assert path.read_text()==payload
else:path.write_text(payload)
print('PASS: bank83, four causal banks, h targets, physical prefixes and sparse source')
