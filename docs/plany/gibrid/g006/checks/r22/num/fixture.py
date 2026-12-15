"""Artificial numerical inputs only. No path, network or historical loader."""
from fractions import Fraction as F
from datetime import date,timedelta
from portable import I

NAMES=['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']


def errors(i,j):
    return [F(((i+3)*(j+5)*(k+7))%31-15,17) for k in range(22)]


def market(i,j):
    g=lambda v:v/(1+abs(v))
    values={'S':F(((i+2)*(j+3))%29-14,37),
            'M':F((i+3)*(j+2),113),'F':F(((i+7)*(j+2))%19,41)}
    return {c:(lambda ctx,v=g(v):I(v)) for c,v in values.items()}


def records(ticker):
    j=NAMES.index(ticker)
    out=[]
    for i in range(25):
        b=float(F(100+i*3+j*5,10**6))
        out.append(dict(branch='E2016',source_block='2015Q1',ticker=ticker,
            s=(date(2015,1,1)+timedelta(days=i)).isoformat(),
            v=(date(2015,2,1)+timedelta(days=i)).isoformat(),
            received=(date(2015,2,2)+timedelta(days=i)).isoformat(),
            target_idx=23+i,B=b,X=float(F.from_float(b)*F(100+((i*j+11)%31),100)),
            Y=float(F.from_float(b)*F(100+((i+4)*(j+3))%67,100)),
            mu_old=float(F.from_float(b)*F(4,5)),errors=errors(i,j),market=market(i,j)))
    return out


def day(kind):
    cold=kind=='cold'
    cut='2015-01-01' if cold else '2015-04-01'
    s=cut if cold else '2015-04-04' if kind=='dependent' else '2015-04-05'
    b=[float(F(211+13*j,10**6)) for j in range(17)]
    x=[float(F.from_float(v)*(2 if kind=='dependent' else F(119+j*3,100))) for j,v in enumerate(b)]
    return dict(artificial=True,kind=kind,branch='E2016',block='2015Q1' if cold else '2015Q2',
        cut=cut,s=s,raw_source_cut=cut,source_cut=(date.fromisoformat(s)-timedelta(days=1)).isoformat(),
        names=NAMES,B=b,X=x,queries=[dict(B=b[j],X=x[j],errors=errors(41,j)) for j in range(17)],
        records={n:[] if cold else records(n) for n in NAMES},
        errors=[errors(41,j) for j in range(17)],market=[market(41,j) for j in range(17)])
