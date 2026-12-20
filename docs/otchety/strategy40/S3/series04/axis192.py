"""Separate service read. Positions and calendar only, no recalculation of returns."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import os
import sys
import inspect
import numpy as np

HERE = Path(__file__).resolve().parent


def run(out):
    def record(event,**values):
        payload=dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**values)
        print(json.dumps(payload,ensure_ascii=False),file=out,flush=True)
        if out is not sys.stdout:
            os.fsync(out.fileno())
    sources=['axis192.py','capital4.py','out192.json','log192.jsonl','read4.py','audit4.py',
             '../INPUT70.json','../matrix.py','../cash70.py','../stats70.py']
    pins={k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in sources}
    record('START',check='192 common axis and individual denominators',files=pins)
    try:
        from capital4 import matrix,load,rebuild,a
        import flow4
        from s3rating import o
        functions=[o.M.bar_series,o.M.to_wide,flow4.flow3.r.it.port_series]
        source={f.__name__:hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for f in functions}
        days=a.read_dates()
        valid=matrix.observations(days)
        b=load(192,fields=['state','rights','main_held','main_P'])
        i=int(np.flatnonzero(days==np.datetime64('2016-08-26'))[0])+len(valid)//9-len(days)
        sl=slice(9*i,9*i+9)
        x=b['B']
        p,_,_,used,carry=rebuild(x['state']&x['rights'],valid)
        def hours(m):
            return m[sl].sum(1).astype(int).tolist()
        seen=dict(rights=hours(x['rights']),observed=hours(used),carried=hours(carry),
                  held=hours(x['main_held']))
        assert max(max(v) for v in seen.values())<=3
        assert np.isclose(p[i].sum()/17,1+2/189)
        assert np.isclose(np.mean(seen['observed'])/3,1)
        record('DIAGNOSTIC',source=source,day=str(days[i-144]),p=p[i].sum()/17,
               simultaneous=seen,common={k:float(np.mean(v)/3) for k,v in seen.items()})
        for key in ('K0','K1','H','A','B','C'):
            x=b[key]
            h=x['main_held']
            expected=matrix.positions(h,valid)
            a.equal(expected,x['main_P'],key)
            w=expected.sum(1)/17
            axis=h.reshape(-1,9,17).sum((1,2))/27
            diff=w[-len(days):]-axis[-len(days):]
            values=[]
            for part in ('h1','h2'):
                m=a.rubrics(days)[part]
                values.append(dict(days=int((abs(diff[m])>1e-12).sum()),
                    exposure=float(w[-len(days):][m].sum()),gap=float(diff[m].sum())))
            record('MAIN',key=key,aug26=float(w[i]),common=float(axis[i]),halves=values)
        record('COMPLETE')
    except BaseException as ex:
        record('STOP',message=str(ex),error=type(ex).__name__)
        raise


if __name__=='__main__':
    if '--write' in sys.argv:
        with (HERE/'logAXIS192.jsonl').open('x') as out:
            run(out)
    else:
        run(sys.stdout)
