"""Necessary conditions for changing only entry prices, using C126 daily books."""
from pathlib import Path
import json
import os
import numpy as np
from retro_books import HERE, RUN, YEARS, BEGIN, END, input_frame, read, sha, check, match

STATE = HERE.parent/'state'
GOALS = {'S5':(1.8,1.9,57.8),'S6':(3.7,4.7,61.4)}


def paper(x,buy,active):
    curve = np.cumsum(x)
    dd = max(np.maximum.accumulate(curve)-curve)
    floor = drop = 0.
    for amount,reset in zip(x[1:],buy[1:]):
        drop = 0. if reset else max(0.,drop-amount)
        floor = max(floor,drop)
    check(floor<=dd+2e-12,'DD invariant')
    return dict(bound=float(floor),dd=float(dd),active=int(active.sum()),entries=int(buy.sum()),
        positive=int((active&(x>0)).sum()),fixable=int((buy&active&(x<=0)).sum()))


def reduce(days,m,control,s):
    frame = days[days.den.between(BEGIN,END)]
    arrays = frame.pivot(index='den',columns='ticker',values=['net','vhody','eksp']).fillna(0.).sort_index()
    check(arrays['net'].shape==(m['n_dnej'],17),'calendar')
    by = {}
    for t in arrays['net']:
        buy = arrays['vhody'][t].to_numpy()
        check(np.isin(buy,[0,1]).all(),'multiple entries')
        by[t] = paper(arrays['net'][t].to_numpy(),buy>0,arrays['eksp'][t].to_numpy()>0)
    def mean(key):
        return 100*sum(v[key]/max(1,v['active']) for v in by.values())/17
    dd,floor = [100*sum(v[k] for v in by.values())/17 for k in ('dd','bound')]
    income = float(arrays['net'].sum().sum()/17/YEARS*100)
    for x,key in [(-dd,'prosadka_pct'),(income,'dohodnost_pct'),(mean('positive'),'dolya_pribylnyh_dnej_pct')]:
        match(x,m[key],key)
    n = sum(v['entries'] for v in by.values())
    check(n==m['vhodov'] and n>0 and sum(v['active'] for v in by.values())==m['dnej_v_pozicii'],'counts')
    target,risk,win = GOALS[s]
    needed,available = max(0.,win-mean('positive')),mean('fixable')
    def shift(goal):
        total = max(0.,goal-income)*YEARS*17*100
        return dict(total_bp=total,per_entry_bp=total/n,round_trips=total/n/10)
    return dict(by=by,n=n,dd=dd,floor=floor,risk_gap=floor-risk,win=mean('positive'),
        upper=mean('positive')+available,need=needed,share=needed/available if available else None,
        income=income,goal=shift(target),measure=shift(target*(1-control['mera'])))


def load():
    root = RUN/'diap_c126_author_01/selected'
    evidence = HERE/'c126_evidence.json'
    bindings = read(evidence)
    hashes = {str(p.name):sha(p) for p in (evidence,HERE/'retro_books.py',HERE.parent/'kartochki/C127_BOUND.md')}
    def bound(path):
        actual = sha(path)
        key = str(path.relative_to(HERE.parents[3]))
        check(bindings['sha256'][key]==actual,'C126 binding')
        hashes[key] = actual
        return path
    rows = (bound(root/'lifecycle.jsonl')).read_text().splitlines()
    result = {}
    for event in map(json.loads,rows):
        if event['status']=='SUCCESS' and event['name'] in ('C126:REF118-S5','C126:REF118-S6'):
            s = event['strategy']
            view = read(bound(root/event['manifest']))['views']['primary']
            obj = view['artifacts']['dni']
            hashes[obj['path']] = obj['sha256']
            days = input_frame(root,obj,['ticker','den','net','vhody','eksp'])
            control = bindings['metrics']['author']['C126:CTRL-'+s]['normalized_cut_fullraw']
            check(s not in result,'duplicate')
            result[s] = reduce(days,view['metrics'],control,s)
    check(result.keys()==GOALS.keys(),'coverage')
    return dict(result=result,hashes=hashes)


if __name__=='__main__':
    dest = STATE/'bound127_author.json'
    with dest.with_suffix('.jsonl').open('x') as out:
        def emit(status,**details):
            print(json.dumps(dict(status=status,**details)),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code=sha(Path(__file__)))
        try:
            values = load()
            with dest.open('x') as stream:
                json.dump(values,stream,indent=2,allow_nan=False)
            emit('SUCCESS',sha256=sha(dest))
        except BaseException as exc:
            emit('ERROR',detail=str(exc))
            raise
