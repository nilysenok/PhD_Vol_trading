"""Re-read each integer pair and verify the split into prefix and in-campaign effects."""
from collections import Counter
import json
from fractions import Fraction as Q
import pandas as pd
from r05_adapter import require

CHAINS={'cash':'46cc4215ecbfd3873863e89c6e64a350e985bff10d69a49677ff205818503563',
        'positive':'116257c94a57f1314369f577d778daa10011097fcf2249feb4040faf5b425941',
        'matrix':'4cc08ff5b63f31640c71f3a2b5aedd6a6979e92d3af7f3697fee6526a3450c40'}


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
    for key,n in [('support',80),('exclusions',1640)]:
        df=frames[key]
        require(len(df)==n,'wrong number of comparisons')
        result[key]=dict(Counter(signature(r) for r in df.itertuples()))
    if mode=='matrix':
        sums=Counter(result['support'])+Counter(result['exclusions'])
        require(sums['000']==234 and sums['+00']+sums['-00']==1486,'matrix arithmetic')
    return result
