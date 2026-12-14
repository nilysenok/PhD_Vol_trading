from decimal import Decimal as D,localcontext
import pandas as pd
from model import PREC,O,same,predict,QUERY
from report import positive,decompose,summarize
from test_model import inputs,NAMES


def test_weights():
    with localcontext() as ctx:
        ctx.prec=PREC
        z=[D(1),D(3),D(5)]
        d=decompose(z,[x.ln() for x in z],{1:[0,1],2:[2]},[O/6,O/3,O/2])
        same(d[2][2],D(0))
        same(d[1][0],D(7)/3-1-(D(7)/3).ln())
        assert d[0][0]!=d[1][0]+d[2][0]


def test_sign():
    assert not positive(D('1e-55'))
    assert positive(D('1.001e-55'))


def test_full():
    h,_=inputs()
    h=h.assign(F=1.,G=1.,rv=1.)
    out=[]
    for q in (2,3,4):
        a=h.loc[h.date.dt.quarter.eq(q)]
        a=a[a.date.eq(a.date.min())]
        x,log=predict(h,a[QUERY],pd.Timestamp(2018,3*q-2,1),NAMES)
        out.append(x.assign(quarter=q,rv=1.,tp=x.date+pd.Timedelta(days=22)))
    tables=summarize(pd.concat(out,ignore_index=True),pd.DataFrame(log['convergence']))
    assert len(tables['registry'])==88 and tables['registry'].repeat.sum()==4
    assert len(tables['contrasts'])==4*4*9*3*18
    assert not tables['hypotheses'].passed.any() and not tables['tests'].passed.any()
    assert tables['scores'].total.eq(0).all()


def test_uneven_calendar():
    h,_=inputs()
    out=[]
    stats=[]
    for q in (2,3,4):
        a=h.loc[h.date.dt.quarter.eq(q)]
        a=a[a.date.eq(a.date.min())|a.ticker.eq(NAMES[q])]
        x,log=predict(h,a[QUERY],pd.Timestamp(2018,3*q-2,1),NAMES)
        out.append(x.assign(quarter=q).merge(a[['ticker','date','tp','rv']],on=['date','ticker']))
        stats.extend(log['convergence'])
    rows=pd.concat(out,ignore_index=True)
    tables=summarize(rows,pd.DataFrame(stats))
    assert len(tables['projection'])==2*4*9*3*18
    assert (tables['concentration'].top_share<=1).all()
    scores=tables['scores'].set_index(['anchor','scale','quarter','rule'])
    with localcontext() as ctx:
        ctx.prec=PREC
        for a in ('K14','K11'):
            for s in ('raw','clip'):
                for q in (0,2,3,4):
                    ref=scores.loc[a,s,q,'A'].total
                    losses=sum(scores.loc[a,s,q,f'X{k:02}'].total-ref for k in range(1,17))/16
                    t=tables['contrasts']
                    gain=t.loc[(t.anchor==a)&(t.scale==s)&(t.ticker=='M17')&(t.contrast=='Xmean_A')
                               &(t.quarter==q)&(t.part=='total'),'gain'].item()
                    same(losses,gain)
