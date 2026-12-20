"""One early partial sale, three independent triggers, same initial quantity."""
import numpy as np
from .rules245 import GROUPS,PAIRS,full,checks as cash,FILES as PRIOR
from .trim249 import fill,FIELDS

FILES=(*PRIOR,'rules245.py','trim249.py','verify_trim249.py')


def rules(p):
    p.extra_fields=FIELDS
    p.special_fill=fill
    return dict.fromkeys('ABCD',full(p))


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        for f in ('day','j','q','o','buy','debit','sell','x'):
            assert np.array_equal(x[f],b['D'][f])
        reduced=x['trim_q']>0
        assert np.array_equal(x['net'][~reduced],b['D']['net'][~reduced])
        assert (x['trim_q'][reduced]<x['q'][reduced]).all()
        before=(x['trim_price'][reduced]-x['x'][reduced])*x['trim_q'][reduced]
        extra[k]=dict(executed=[(reduced&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                      identicalA=(x['trim_sell']==b['A']['trim_sell']).sum(),
                      fee_parts=[x[name].sum()/100 for name in ('fee_buy','trim_fee','fee_final')],
                      gross_difference=before.sum(),miss=x['trim_miss'].sum())
    return extra


def checks(k,s):
    return dict(**cash(k,s),size=all(s[sc]['arms'][k]['net']>s[sc]['arms']['D']['net']
                                    for sc in ('m50','m100')),
                trimmed=sum(s['base']['extra'][k]['delta_cut'])>0)


def power(k,s):
    return min(s['extra'][k]['executed'])>=10
