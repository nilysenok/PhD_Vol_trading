"""One partial sale after the daily entry. Preserve one cash account through day four."""
import numpy as np
from .orders import source,install,coverage,VARIABLE,FILES as OLD
from .trim_day import fill,FIELDS

FILES=(*OLD,'trim_day.py','verify_trim_day.py')
PAIRS=[(k,'T',0.) for k in 'ABC']
GROUPS=[tuple('ABCTU')]


def setup(p,src,h):
    result=install(p,src,dict.fromkeys('ABCTU',h))
    p.extra_fields.extend(FIELDS)
    p.special_fill=fill
    return result


def rules(p):
    return setup(p,*source(p))


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        for f in ('day','j','buy','o','guard','posted','debit','q','fee_buy'):
            assert np.array_equal(x[f],b['T'][f])
        masks=x['day']<p.split,x['day']>=p.split
        sold=x['trim_q']>0
        z=extra[k]=dict(reduced=[(sold&m).sum() for m in masks],ready=(x['trim_due']>0).sum(),
                    miss=x['trim_miss'].sum(),fees=[x[f].sum()/100 for f in ('fee_buy','trim_fee','fee_final')])
        if k in 'ABC':
            assert np.all(x['net'][~sold]==b['T']['net'][~sold])
            z['profit']=[[(x['net']-b[h]['net'])[m].sum()/100 for m in masks] for h in 'TU']
    return extra


def checks(k,s):
    t=s['base']
    def after(x):
        return t['arms'][x]['net']-t['extra'][x]['interest']
    return dict(cash=np.min(t['extra'][k]['profit'])>0,
                interest=after(k)>max(after('T'),after('U')))


def power(k,s):
    return coverage(s,'TU') and min(s['extra'][k]['reduced'])>=10
