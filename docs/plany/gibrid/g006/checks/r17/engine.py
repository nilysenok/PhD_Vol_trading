"""Registered two-stage early run. Permission file is never created by this code."""
from pathlib import Path
from collections import defaultdict
import json
from datetime import datetime
import pandas as pd
from source import require_permit,scan_prefix,read_before,Teacher,HERE
from timeline import NAMES,blocks,target,query_fit,training,admit,evaluate_mask
from storage import write,freeze
from ledger import score
from account_r17 import verdict


def label(issued,stop):
    """Called only after the corresponding own predictions have been frozen."""
    raw=read_before(stop);axes={}
    for n in NAMES:
        g=raw[raw.ticker==n].sort_values('date')
        axes[n]=(g.date.dt.strftime('%Y-%m-%d').tolist(),g.rv.tolist())
    out=[]
    for q in issued:
        days,ys=axes[q['ticker']]
        v=target(days,ys,q['s'],22)
        # Missing target remains absent; never removes a fixed query.
        if v is not None:out.append(dict(q,real=q['s']in days,tp=v[0],Y=v[1]))
    return out


def refresh_history(history,cut):
    """Fresh physical fit-prefix; the normalizer's full-prefix frame is never used."""
    raw=read_before(cut)
    observed={(str(n),pd.Timestamp(d).strftime('%Y-%m-%d')):float(y)
              for n,d,y in raw[['ticker','date','rv']].itertuples(index=False,name=None)}
    result=[]
    for r in history:
        if r['s']>=cut or r['tp']>=cut:continue
        key=r['ticker'],r['tp']
        if key not in observed:raise AssertionError('missing mature source target')
        if observed[key]!=r['Y']:raise AssertionError('archived labels changed')
        result.append(dict(r,Y=observed[key]))
    return result


def schedule(year):
    """Only a union calendar leaves this helper, no own-current-session flags."""
    raw=read_before(f'{year+1}-01-01')
    return sorted(set(raw.date.dt.strftime('%Y-%m-%d')))


def run():
    require_permit()
    root=HERE/'own'
    root.mkdir(exist_ok=False)
    sources=[];allblocks=[];supports={}
    prior_sha=json.loads((HERE/'PUBLISHED_SHA.json').read_text())['K621_h22']
    prior_sha={(r['branch'],r['block'],r['rule']):r['sha256']for r in prior_sha}
    for branch,year in [('E2016',2016),('E2018',2018)]:
        sources.extend(scan_prefix(year))
        calendar=schedule(year);history=[]
        for block,c,stop in blocks(year):
            tag=branch+'_'+block
            days=[s for s in calendar if c<=s<stop]
            if not days:raise ValueError('empty query calendar')
            teacher=Teacher(c);queries=[]
            for s in days:
                queries.extend(teacher.issue(s,days[0]))
            # Both labels and current own-session flags are absent from this call.
            models,issued=query_fit(refresh_history(history,c),queries,c,branch)
            frozen=freeze(tag,issued,models,root)
            old_branch='full'if year==2016 else'T2019'
            for anchor in frozen:
                if anchor['rule']in ('B','XP','T'):
                    assert anchor['sha256']==prior_sha[old_branch,block,anchor['rule']],('independent source SHA',branch,block,anchor['rule'])
            supports[branch,block]=admit(models)
            allblocks.append((branch,year,block,c,stop,models,issued))
            if block!=str(year):
                for r in label(issued,stop):history.append(dict(r,branch=branch))
            print('OWN_BLOCK_FROZEN',tag,flush=True)
    write(root/'sources.jsonl.gz',sources)
    write(root/'supports.jsonl.gz',[dict(branch=b,block=k,ready=v)for(b,k),v in supports.items()])
    write(root/'LOCK.jsonl.gz',[dict(stage='all18_predictions_frozen',historical_sources='R17 only',full_openings=0,test2019_openings=0)])
    # Feasibility gate precedes all new losses, as K17.20 requires.
    good=True
    for branch,year,need in [('E2016',2016,3),('E2018',2018,9)]:
        good&=supports[branch,str(year)]and sum(v for(b,k),v in supports.items()if b==branch and k!=str(year))>=need
    if not good:
        write(root/'PRELIMINARY_STOP.jsonl.gz',[dict(status='unavailable',attempts=0,reason='meta_support')]);return
    ledger=[];decisions=[];dates=[]
    for branch,year,block,c,stop,models,issued in allblocks:
        labelled=label(issued,stop)
        rows=[r for r in labelled if evaluate_mask(r,c,stop)]
        out,dec,dt=score(rows,issued,models,block==str(year))
        for r in out:ledger.append(dict(branch=branch,block=block,h=22,**r))
        decisions.append(dict(branch=branch,block=block,h=22,**dec))
        dates.extend(dict(branch=branch,block=block,h=22,**r)for r in dt)
    assert len(ledger)==900 and sum(r['attempts']for r in ledger)==108
    write(root/'ledger.jsonl.gz',ledger);write(root/'decision.jsonl.gz',decisions);write(root/'dates.jsonl.gz',dates)
    vv=[]
    for b,y,need in [('E2016',2016,3),('E2018',2018,9)]:
        rows=[r for r in decisions if r['branch']==b]
        outer=next(r['status']for r in rows if r['block']==str(y))
        vv.append(dict(branch=b,status=verdict([r['status']for r in rows if r['block']!=str(y)],outer,need)))
    order={'unavailable':0,'insufficient_support':1,'fail':2,'pass':3}
    vv.append(dict(branch='ALL',status=min((r['status']for r in vv),key=order.__getitem__)))
    write(root/'verdict.jsonl.gz',vv)
    write(root/'SCORED.jsonl.gz',[dict(stage='own900_frozen',attempts=108,full_openings=0,test2019_openings=0)])
    print('OWN_R17_COMPLETE',flush=True)

if __name__=='__main__':run()
