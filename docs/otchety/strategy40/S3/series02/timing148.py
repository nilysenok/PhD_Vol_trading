"""Decompose the published C-versus-K0 comparison and paired block signs only."""
import json
import numpy as np
from s3audit import HERE,a,BASE


def load():
    lines = (HERE/'log148.jsonl').read_text()
    events = [json.loads(v) for v in lines.splitlines()]
    path = BASE/'148'/events[0]['attempt']
    assert lines==(path/'journal.jsonl').read_text() and events[-1]['event']=='COMPLETE'
    assert a.digest(HERE/'out148.json')==events[-1]['result']
    out = {}
    for e in events:
        if e['event']!='PAIR_AGREES' or e['name'] not in ['C','K0','K1','Q','G']:
            continue
        k = e['name']
        src = path/(k+'.npz')
        assert a.digest(src)==e['output']
        with np.load(src) as z:
            rights = z['rights'][::9][-1765:]
            ch = (rights!=np.vstack([np.zeros((1,17),bool),rights[:-1]])).any(1)
            out[k] = dict(change=ch,rights=rights,
                net=(z['main_G']-z['main_C'])[-1765:]*100/17,
                spent=z['main_P'][-1765:]/17,fee=z['main_C'][-1765:]*100/17,
                night=z['night']*100,intra=z['intra']*100,payout=z['payout']*100)
    for k in ('rights','net','spent'):
        np.testing.assert_array_equal(out['Q'][k],out['K1'][k])
    return out


def describe():
    x = load()
    ds = a.read_dates()
    mark = x['C']['change']
    age = np.arange(len(ds))-np.maximum.accumulate(np.where(mark,np.arange(len(ds)),0))
    rng = np.random.default_rng(131)
    bad = []
    for h in ('h1','h2'):
        part = a.rubrics(ds)[h]
        delta = (x['C']['net']-x['K0']['net'])[part].sum(1)
        months,rev = np.unique(ds[part].astype('datetime64[M]'),return_inverse=True)
        amount = np.bincount(rev,weights=delta)
        n = len(months)
        assert np.all(amount!=0)
        sampled = (rng.integers(0,n,(10000,n//3,1))+np.arange(3))%n
        minimum = amount[sampled].mean(axis=(1,2))
        bad.append(minimum<=0)
        print(h,'months',n,(amount>0).sum(),'min',months[amount.argmin()],round(amount.min(),4),
              'max',months[amount.argmax()],round(amount.max(),4),'median',round(np.median(amount),4),
              'sum',round(amount.sum(),4),'negative',bad[-1].sum())
        for fields in (('night','intra','payout','fee'),):
            print(h,'components vs K0',[(k,round(float((x['C'][k]-x['K0'][k])[part].sum()),4)) for k in fields])
        for lo,hi in ((0,0),(1,4),(5,9),(10,len(ds))):
            mask = part&(age>=lo)&(age<=hi)
            c,b = x['C'],x['K0']
            print(h,lo,mask.sum(),round(float((c['net']-b['net'])[mask].sum()),4),
                  round(float((c['spent']-b['spent'])[mask].sum()),4))
        for key in ('C','K0','K1','G'):
            vector = x[key]['net'][part].sum(1)
            print(h,key,round(float(vector.sum()),4),round(float(vector[vector<0].sum()),4),
                  int(x[key]['change'][part].sum()))
    assert np.sum(bad[0]|bad[1])==4725
    print('both fail',(bad[0]&bad[1]).sum())


if __name__=='__main__':
    describe()
