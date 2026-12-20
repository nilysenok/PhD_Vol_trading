"""Re-read each integer pair and verify the split into prefix and in-campaign effects."""
from collections import Counter
import json
from fractions import Fraction as Q
import pandas as pd
from r05_adapter import require

CHAINS={'cash':'6fd5ec7506ec22adf02227e2e839c3b21f2ca513f64ca03b1b930dbcbeef111f',
        'positive':'9dac2a3c55f213db60d70bf9c7beac2e73c0fa4e18f3886d8150fc68b5d2a342',
        'matrix':'aa6c0c0ffb4a9b2759192289606b4f896d583f8f0c66bc9230e1fdec13e991d6'}


def signature(r):
    if not r.weight:
        require(all(pd.isna(k) for k in (r.means,r.contrasts,r.prefix,r.within,r.contrast,
                r.sign,r.fresh,r.exact,r.agreement)),'fabricated zero')
        return 'absent'
    a,b=[list(map(Q,v)) for v in json.loads(r.means)]
    delta=[y-x for x,y in zip(a,b)]
    check,=json.loads(r.contrasts)
    require(delta==[Q(int(n),int(d)) for n,d in check['ratios']] and
            [v[0]-v[1] for v in (a,b)]==list(map(Q,json.loads(r.prefix))) and
            [v[1]-v[2] for v in (a,b)]==list(map(Q,json.loads(r.within))),'exact breakdown')
    signs=[(x>0)-(x<0) for x in delta]
    require(signs==check['signs']==[r.sign,r.fresh,r.exact] and float(delta[0])==r.contrast and
            check['agreement']==r.agreement==(len(set(signs))==1),'exact signs')
    return ''.join({-1:'-',0:'0',1:'+'}[k] for k in signs)


def report(mode,frames):
    require(set(frames['support'].evidence)=={CHAINS[mode]},'changed controls')
    result={}
    for key,n in [('support',80),('complete',80),('exclusions',1640)]:
        df=frames[key]
        require(len(df)==n,'wrong number of comparisons')
        result[key]=dict(Counter(signature(r) for r in df.itertuples()))
    if mode=='matrix':
        sums=Counter(result['support'])+Counter(result['exclusions'])
        require(sums['000']==166 and sums['+00']+sums['-00']==1554,'matrix arithmetic')
        require(result['complete']==result['support'],'matrix window support')
    else:
        require(all(set(v)=={'absent'} for v in result.values()),'no common mass expected')
    return result
