"""Cross-check only receipts of completed experiments and the additional Holm calculation."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
from fractions import Fraction

HERE = Path(__file__).resolve().parent
PINS = {
    'feasible':'b1a027b2ab2fc98ab20a7cbc08995b95019e7286b1ce4574ef5c054dfa2a2206',
    'precision':'c41f29903a98e29596c9bb57ca85f2957e7ea9f05033be8e5c2fe0e1f7ac774a',
    'combination':'8f3ea94ca601b491db9235a925bab6d0cc220554165c0d05acc799c2bd9f04e0'
}


def entries(key):
    raw = (HERE / f'{key}417_01.jsonl').read_bytes()
    if sha256(raw).hexdigest()!=PINS[key]:
        raise ValueError('receipt')
    log = list(map(json.loads,raw.splitlines()))
    if log[0]['event']!='START' or any(r.get('calls') for r in log):
        raise ValueError('history')
    return log


def verify():
    f,p,c = map(entries, PINS)
    assert f[-1]['event']==p[-1]['event']=='PASS'
    assert c[0]['prior']==PINS['feasible'] and c[-1]['event']=='FINISH'
    assert c[-1]['status']=='INCONCLUSIVE' and c[-1]['steps']==256
    assert len([r for r in c if r['event']=='INPUT'])==360
    rows = [r for s in f if s['event']=='ROUND' for r in s['arms']]
    assert [r['id'] for r in rows]==[str(i)+k for i in range(58,418) for k in 'ABC']
    assert [r['id'] for r in rows if not r['trades']]==['415B','415C']
    a,b = [s for s in f if s['event']=='FRONT']
    assert (a['last'],b['last'])==(377,417)
    for k in ['annual','sharpe','gross','dd_annual','ratio']:
        assert a[k]==b[k]
    assert b['positive'][0]=='389B' and (b['powered'],b['dd_count'])==(927,266)
    assert (len(b['limits']),len(b['covered_limits']))==(77,58)
    assert [len({r[k] for r in rows}) for k in ('times','cash')]==[996,1076]
    assert max(r['deviation'] for r in rows)<1e-14
    block = rows[-120:]
    windows = []
    for i in range(0,120,30):
        z = block[i:i+30]
        windows.append([sum(r[k]>0 for r in z) for k in ['powered','trades','gross','net']])
    assert windows==[[24,30,20,0],[29,30,25,1],[26,30,24,1],[25,28,27,5]]
    assert sum(r['gross']>0 and r['net']<0 for r in block)==89
    assert [r['id'] for r in block if 0<r['first']<r['net']]==['414A','414B','414C','416B']
    r=max(block,key=lambda x:x['annual_pct'])
    assert r['id']=='414C' and r['trades']==739
    assert all(max(block,key=lambda x:x[k])['id']=='414C' for k in ('gross','sharpe'))
    assert max((r for r in block if r['drawdown_pct']<=4.8),key=lambda x:x['net'])['id']=='396C'
    n=1083
    draws=2180000
    d={k:v for row in p if row['event']=='RESULT' for k,v in row['values'].items()}
    assert len(d)==n and Counter(v['kind'] for v in d.values())=={'BOUND':924,'MISSING':156,'FULL':3}
    assert p[-1]['evaluated']==sum(v['used'] for v in d.values())==28500000
    assert p[-1]['budget']==n*draws and not p[-1]['prior'] and n/20001>.05
    assert d['98C']['tail']==[0,11] and d['98C']['used']==draws
    # Lower bounds rule out Holm significance for every other contrast at this precision.
    assert sorted(k for k,v in d.items() if v['holm_lower']*20<draws+1)==['98C']==p[-1]['rejections']
    assert d['98C']['holm_lower']==12*n
    assert next(t['net'] for t in rows if t['id']=='98C')==-23637439
    y=Fraction(2471*4,1461)
    target=440000*y
    print('windows',windows,'lower resolution',n/20001,'higher',12*n/(draws+1))
    print('414C', {k:r[k] for k in ('net','debit','gross','fee','annual_pct','sharpe','drawdown_pct','positive_pct')})
    print('net and gross gap',*[round(float(target-r[k]/100),2) for k in ('net','gross')])
    print('per trade, per year',r['net']/73900,float(target/739),float(739/y),440000*73900/r['net'])
    print('net, gross, allowed bps',*[10000*r[k]/r['debit'] for k in ('net','gross')],
          float(10000*(r['gross']-100*target)/r['debit']))
    print('capital',r['exposure_pct'],100*r['annual_pct']/r['exposure_pct'],440/r['exposure_pct'],
          'vol',r['vol'],r['vol']*r['sharpe']/1.98)
    print('prior best',*[b[k] for k in ['sharpe','annual','gross','dd_annual','ratio','positive']])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('checks disabled')
    verify()
