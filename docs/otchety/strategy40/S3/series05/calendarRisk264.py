"""Descriptive audit of the existing 264C calendar, never touching the market panel."""
import json
import os
import sys
import hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np


HERE = Path(__file__).resolve().parent


def blocks(rng,source,mask):
    n = len(source)
    start = rng.integers(n,size=(10000,n//3))
    grid = (start[:,:,None]+np.arange(3))%n
    size = mask[grid].sum((1,2))
    sums = np.where(mask,source,0.)[grid].sum((1,2))
    score = np.divide(sums,size,out=np.full(len(sums),-np.inf),where=size>0)
    count = np.zeros((len(size),n),int)
    np.add.at(count,(np.arange(len(size))[:,None],grid.reshape(len(size),n)),1)
    assert np.array_equal((count*mask).sum(1),size)
    np.testing.assert_allclose((count*np.where(mask,source,0.)).sum(1),sums,atol=1.e-10)
    return score,start,count


def align(a,b):
    # Each row holds trading result in percentage points and occupied capital in days.
    left,right = a[:,1].sum(),b[:,1].sum()
    assert left>0 and right>0
    common = min(left,right)
    return a[:,0]*(common/left)-b[:,0]*(common/right)


def named(offset):
    return str(np.datetime64('1970-01','M')+np.timedelta64(int(offset),'M'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(record):
    from audit4 import BASE
    log = HERE/'log264.jsonl'
    events = [json.loads(v) for v in log.read_text().splitlines()]
    folder = BASE/'264'/events[0]['attempt']
    assert events[0]['event']=='START' and events[-1]['event']=='COMPLETE'
    assert digest(log)==digest(folder/'journal.jsonl')
    assert digest(HERE/'out264.json')==events[-1]['result']==digest(folder/'result.json')
    result = json.loads((HERE/'out264.json').read_text())['candidates']['C']
    source,values = {},{}
    for event in events:
        if event['event']!='PAIR_AGREES' or event['name'] not in ('C','D','H','K0'):
            continue
        key = event['name']
        path = folder/(key+'.npz')
        assert digest(path)==event['output']
        with np.load(path,allow_pickle=False) as b:
            m,p,g,c = (b[k] for k in ('months','main_P','main_G','main_C'))
        assert np.array_equal(np.unique(m[-1765:]),np.arange(540,624)) and (m[:144]<540).all()
        source[key] = (m,p,g,c)
        values[key] = np.array([[(g[m==t]-c[m==t]).sum()*100/17,p[m==t].sum()/17]
                                for t in range(540,624)])
    for a,b in zip(source['C'],source['D']):
        np.testing.assert_array_equal(a,b)
    rng = np.random.Generator(np.random.PCG64(131))
    stats = []
    baseline = result['controls']['K0']
    for label,sl in [('h1',slice(0,48)),('h2',slice(48,84))]:
        cover = baseline['coverage'][label]
        series = np.array(cover['series'])
        np.testing.assert_allclose(values['C'][sl,0]-values['K0'][sl,0],series,atol=1.e-11)
        equal = align(values['C'][sl],values['K0'][sl])
        np.testing.assert_allclose(equal.sum(),baseline['equal_exposure'][label]['delta_pp'])
        stats.append(blocks(rng,series,np.array(cover['affected'],bool)))
    one,two = [z[0] for z in stats]
    worst = np.minimum(one,two)
    first,second,fail = one<=0,two<=0,worst<=0
    ordered = np.argsort(worst,kind='stable')
    boot = result['bootstrap']
    assert int(fail.sum())==boot['nonpositive']==1031
    assert int(np.isneginf(worst).sum())==boot['empty']==0
    for j in (1,2,3,5,167):
        np.testing.assert_allclose(worst[ordered[j-1]],boot['q'+str(j)],rtol=0,atol=1e-12)
    def count(test):
        return [int(np.sum(test&z)) for z in (np.ones_like(test),first,second,first&second,fail)]
    record('COUNTS',cohorts=['all','first','second','both','minimum'],
           counts=count(np.ones_like(first)),reason=result['fail'])
    for j in (1,2,3,5,167):
        i = ordered[j-1]
        record('ORDER',element=j,row=int(i+1),values=[one[i],two[i]],starts=[
               [named(low+t) for t in row[i]] for low,(_,row,_) in zip((540,588),stats)])
    for low,(score,starts,freq) in zip((540,588),stats):
        n = freq.shape[1]
        wrap = (starts>=n-2).sum(1)
        record('STARTS',begin=named(low),sha=hashlib.sha256(starts.astype('<i8').tobytes()).hexdigest(),
               wrap=[count(wrap==k) for k in range(wrap.max()+1)],slots=starts.shape[1])
        seq = values['C'][:,0]-values['K0'][:,0]
        for t in range(n):
            pos = (t+np.arange(3))%n+low-540
            selected = starts==t
            record('BLOCK',begin=named(low+t),raw=float(seq[pos].sum()),
                   present=count(selected.any(1)),hits=int(selected.sum()),
                   failed_hits=int(selected[fail].sum()),part_hits=int(selected[score<=0].sum()))
    for ref in ('H','K0'):
        a,b = values['C'][48:],values[ref][48:]
        delta = align(a,b)
        rank = np.argsort(delta,kind='stable')
        record('EQUAL',ref=ref,exposure=[a[:,1].sum(),b[:,1].sum()],
               raw=(a[:,0]-b[:,0]).sum(),effect=delta.sum())
        for t in rank:
            keep = np.arange(36)!=t
            hits = stats[1][2][:,t]
            record('MONTH',date=named(588+t),ref=ref,raw=a[t,0]-b[t,0],fixed=delta[t],
                   without=delta[keep].sum(),rescaled=align(a[keep],b[keep]).sum(),
                   present=count(hits>0),repeated=count(hits>1))
        for tag,group in [('bottom',rank[:3]),('top',rank[-3:]),('aug_oct',np.arange(31,34))]:
            keep = ~np.isin(np.arange(36),group)
            record('GROUP',ref=ref,tag=tag,months=[named(588+t) for t in group],
                   fixed=delta[group].sum(),without=delta[keep].sum(),
                   rescaled=align(a[keep],b[keep]).sum())


def run(out):
    def record(event,**values):
        payload = dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**values)
        print(json.dumps(payload,ensure_ascii=False),file=out,flush=True)
        if out is not sys.stdout:
            os.fsync(out.fileno())
    files = ['calendarRisk264.py','test_s3_calendarRisk264.py','METHOD264.md','log264.jsonl',
             'out264.json','REPORT264.md','VERIFY264.md','detail264.py','../series04/audit4.py',
             '../stats70.py','flow5.py']
    pins = {k:digest(HERE/k) for k in files}
    record('START',check='264C signed block and exposure audit only',files=pins)
    try:
        import flow5
        inspect(record)
        record('COMPLETE')
    except BaseException as ex:
        record('STOP',message=str(ex),error=type(ex).__name__)
        raise


if __name__=='__main__':
    if '--write' in sys.argv:
        with (HERE/'logRISK264.jsonl').open('x') as out:
            run(out)
    else:
        run(sys.stdout)
