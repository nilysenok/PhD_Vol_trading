"""Loss differences and support on the original M17 measure, in Decimal96."""
from decimal import Decimal as D, localcontext
import pandas as pd
from factors_r6 import NAMES,RAW,PREC,ZERO,ONE

GROUP = dict(S=['C_S','B0_BS','BI_BA'],I=['C_I','B0_BI','BS_BA'],H=['BA_H','S_H','I_H'])
PRIMARY = sum(GROUP.values(),[])
EPS = D('1e-55')


def sign(x):
    return int(x>EPS)-int(x < -EPS)


def same(x,y):
    if abs(x-y)>D('1e-65'):
        raise ValueError('loss identity')


def fields(row):
    y = D(row['rv'])
    if not y.is_finite() or y<=0:
        raise ValueError('RV')
    def score(f):
        ratio = y/f
        return ratio-1-ratio.ln()
    out = {k:score(row[k]) for k in NAMES+RAW}
    for key in NAMES:
        out['clip_'+key] = out['raw_'+key]-out[key]
    for prefix in ('','raw_','clip_'):
        for pair in PRIMARY+['C_H']:
            x,yname = pair.split('_')
            out[prefix+pair] = out[prefix+x]-out[prefix+yname]
            if prefix=='clip_':
                same(out[pair]-out['raw_'+pair],-out['clip_'+pair])
        def val(key):
            return out[prefix+key]
        same(val('C_H'),val('C_S')+val('S_H'))
        same(val('C_H'),val('C_I')+val('I_H'))
        out[prefix+'J'] = val('I_H')-val('C_S')
        same(val('J'),val('S_H')-val('C_I'))
    return out


def aggregates(b):
    losses = [fields(row) for row in b.to_dict('records')]
    summary,names,support = [],[],[]
    for period in ['all',2,3,4]:
        p = b if period=='all' else b[b.quarter==period]
        w = p.weight if period=='all' else p.quarter_weight
        def agg(idx,fixed=None):
            return {k:sum((losses[i][k]*(fixed if fixed else w.at[i]) for i in idx),ZERO)
                    for k in losses[0]}
        sums = agg(p.index)
        same(sum(w),ONE)
        summary.append(dict(period=period,n=len(p),**sums))
        for ticker,group in p.groupby('ticker'):
            names.append(dict(period=period,ticker=ticker,n=len(group),
                              **agg(group.index,ONE/len(group))))
        masks = dict(empty=p.n_is.eq(0),filled=p.n_is.gt(0)&~p.rectangle,rectangle=p.rectangle)
        if not sum(m.astype(int) for m in masks.values()).eq(1).all():
            raise ValueError('support')
        for tag,mask in masks.items():
            idx = p[mask].index
            support.append(dict(period=period,group=tag,n=len(idx),mass=sum(w.loc[idx],ZERO),
                                **agg(idx)))
        for key in sums:
            same(sums[key],sum(r[key] for r in support[-3:]))
    return summary,names,support


def summarize(b):
    with localcontext() as ctx:
        ctx.prec = PREC
        rows,names,support = aggregates(b.reset_index(drop=True))
        tests,hypotheses = [],[]
        for group,keys in GROUP.items():
            passed = True
            for key in keys:
                gain = rows[0][key]
                nq = sum(sign(r[key])>0 for r in rows[1:])
                ni = sum(sign(r[key])>0 for r in names if r['period']=='all')
                hit = sign(gain)>0 and nq>=2 and ni>=9
                tests.append(dict(group=group,pair=key,gain=gain,positive_quarters=nq,
                                  positive_names=ni,passed=hit))
                passed &= hit
            if group=='H':
                rect = [r for r in support if r['group']=='rectangle']
                filled = sum(r['BA_H'] for r in support[:3] if r['group']!='empty')
                quarters = sum(sign(r['BA_H'])>0 for r in rect[1:])
                passed &= sign(filled)>0 and sign(rect[0]['BA_H'])>0 and quarters>=2
                hypotheses.append(dict(group=group,passed=passed,filled_gain=filled,
                                       rectangle_gain=rect[0]['BA_H'],rectangle_quarters=quarters))
            else:
                hypotheses.append(dict(group=group,passed=passed))
        registry = []
        for key in NAMES+RAW:
            kind = 'repeat' if key in ['C','H'] else ('diagnostic' if key in RAW else 'new')
            registry.append(dict(period='val2018',h=22,kind=kind,rule=key,score=rows[0][key]))
        return {key:pd.DataFrame(value) for key,value in dict(summary=rows,names=names,
                support=support,tests=tests,hypotheses=hypotheses,registry=registry).items()}
