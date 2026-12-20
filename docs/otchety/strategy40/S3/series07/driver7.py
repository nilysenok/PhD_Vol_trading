"""Bind external information to the live S3 attempt. No external values in warmup."""
from datetime import datetime,timezone
from unittest.mock import patch
import json
import os
import time
import numpy as np
from flow7 import s,demand,digest,admit7
import driver6
import s3rating
import screen7
import live3
import dev4
from driver6 import compare,check


def launch(number,attempt):
    demand(__debug__ and attempt.isdigit() and len(attempt)==2,'attempt')
    code = s.series.freeze(number)
    plan = admit7.manifest(number,attempt)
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
            permit = admit7.Permit(number,attempt,folder,first)
            with patch.object(admit7,'CURRENT',permit):
                result = permit.use(lambda view: calculate(number,folder,emit,view))
            demand(permit.started is False and admit7.CURRENT is None,'read permit')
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
            saved.update(screen7.before(n,folder,view,dates,d,core[0]))
        return old_compare(n,dict(d,**saved['features']),g,core,key,lag)
    def rank(n,f,g):
        nonlocal dates
        dates = tuple(x.date() for x in f.ds)
        assert dates[-1]==admit7.clock.LAST and sorted(set(dates))==list(dates)
        return original(n,f,g)
    dates = ()
    with patch.object(live3,'compare',guard),patch.object(s3rating,'rank',rank):
        result = dev4.calc(folder,emit,number)
    result['evidence'] = saved['evidence']
    return result


def setup(stack):
    driver6.setup(stack)
    stack.enter_context(patch.object(s.series,'main',launch))
