"""Bind external information to the live S3 attempt. No external values in warmup."""
from datetime import datetime,timezone
from unittest.mock import patch
import json
import os
import time
import numpy as np
from flow8 import s,demand,digest,admit8
import archive243,queue5,livecheck3
import s3rating
import screen8
import live3
import dev4


def check(n,d,keys,cuts):
    with patch.object(livecheck3,'compare',compare):
        livecheck3.check(n,d,keys=keys,cuts=cuts)


def validate(n,d,core,key,result):
    team = result['team']
    assert not ((result['fills']>0)&~team.repeat(9,axis=0)).any()
    extra = team&~core[0]
    assert extra.sum(1).max()<=1
    assert (result['held'].sum(1)<=3).all()
    for i,j in zip(*np.where(extra)):
        removed = np.flatnonzero(core[0][i]&~team[i])
        owned = result['held'][i*9-1]
        assert len(removed)==1 and not owned[j]
        assert d['k'][i-1,j] and d['passed'][i-1,j]
        x = np.round(d['hh'][i-1],12)
        top = sorted((t for t in range(17) if d['fresh'][i-1,t] and np.isfinite(x[t]) and x[t]>0),
                     key=lambda t:(-x[t],t))
        assert j in top[:3] and result['reasons'][i,j]==2 and result['reasons'][i,removed[0]]==1
        if n==350:
            assert key in ('C','F') and not owned[removed[0]] and owned.sum()<3 and x[j]==1
    return result


def compare(n,d,g,core,key,lag):
    return validate(n,d,core,key,queue5.compare(n,d,g,core,key,lag))


def launch(number,attempt):
    demand(__debug__ and attempt.isdigit() and len(attempt)==2,'attempt')
    code = s.series.freeze(number)
    plan = admit8.manifest(number,attempt)
    folder = s.ROOT/str(number)/attempt
    folder.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    with (folder/'journal.jsonl').open('x') as out:
        def emit(event,**fields):
            entry = dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**fields)
            print(json.dumps(entry,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
            print(event,fields.get('name',''),round(time.monotonic()-start,1),flush=True)
            return entry
        first = emit('START',files=code,number=number,attempt=attempt,external=plan)
        try:
            permit = admit8.Permit(number,attempt,folder,first)
            with patch.object(admit8,'CURRENT',permit):
                result = permit.use(lambda view: calculate(number,folder,emit,view))
            demand(permit.started is False and admit8.CURRENT is None,'read permit')
            demand(s.series.freeze(number)==code,'changed during execution')
            target = folder/'result.json'
            with target.open('x') as result_file:
                json.dump(result,result_file,indent=2,allow_nan=False,default=lambda x:x.item())
                print(file=result_file)
            emit('COMPLETE',result=digest(target))
        except BaseException as exc:
            emit('STOP',message=str(exc),kind=type(exc).__name__)
            raise


def calculate(number,folder,emit,view):
    saved = {}
    old_compare = live3.compare
    original = s3rating.rank
    def guard(n,d,g,core,key,lag):
        assert n==number
        if not saved:
            saved.update(screen8.before(n,folder,view,dates,d,core[0]))
        inputs = dict(d,**saved['features'])
        return validate(n,inputs,core,key,old_compare(n,inputs,g,core,key,lag))
    def rank(n,f,g):
        nonlocal dates
        dates = tuple(x.date() for x in f.ds)
        assert dates[-1]==admit8.clock.LAST and sorted(set(dates))==list(dates)
        return original(n,f,g)
    dates = ()
    with patch.object(live3,'compare',guard),patch.object(s3rating,'rank',rank):
        result = dev4.calc(folder,emit,number)
    result['evidence'] = saved['evidence']
    return result


def setup(stack):
    archive243.setup(stack)
    stack.enter_context(patch.object(s.series,'main',launch))
