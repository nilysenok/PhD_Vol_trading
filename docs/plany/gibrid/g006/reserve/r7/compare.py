"""Common synthetic fixtures only."""
from decimal import Decimal as D, localcontext
from pathlib import Path
import pandas as pd
from model import predict,QUERY,RULES,PREC

FIX=Path(__file__).resolve().parents[2]/'checks/r7'


def read(prefix,key,dec=()):
    p=pd.read_csv(FIX/f'{prefix}_{key}.csv',float_precision='round_trip',
                  converters={k:lambda x:D(x or '0') for k in dec})
    for col in ('date','tp'):
        if col in p:
            p[col]=pd.to_datetime(p[col])
    return p


def check(prefix):
    history=read(prefix,'HISTORY')
    query=read(prefix,'QUERY')
    names=read(prefix,'NAMES').ticker.tolist()
    assert list(query)==QUERY
    rows,cells,pairs=[],[],[]
    for q in sorted(map(int,query.date.dt.quarter.unique())):
        p,log=predict(history,query[query.date.dt.quarter==q],pd.Timestamp(2018,3*q-2,1),names)
        for row in p.to_dict('records'):
            for r in RULES:
                rows.append(dict(ticker=row['ticker'],date=row['date'],rule=r,anchor=row['anchor'],
                                 raw=row['raw_'+r],clip=row['clip_'+r]))
        cells.extend(dict(r,quarter=q,theta=r['theta'] or D(0)) for r in log['cells'])
        pairs.extend(dict(quarter=q,**r) for r in log['edges'])
    if pairs:
        keys=['quarter','anchor','rule','i','j']
        x=pd.DataFrame(pairs).set_index(keys).sort_index()
        y=read(prefix,'PAIRS',['mass','q','ess']).set_index(keys).sort_index()
        pd.testing.assert_index_equal(x.index,y.index)
        for k,r in [('weight','mass'),('share','q'),('ess','ess')]:
            err=max(abs(a-b) for a,b in zip(x[k],y[r]))
            print('pairs',len(x),k,err)
            assert err<D('1e-55')
    for key,actual,fs in [('EXPECTED',rows,['raw','clip']),('CELLS',cells,['b','theta'])]:
        keys=['quarter' if key=='CELLS' else 'date','ticker','anchor','rule']
        x=pd.DataFrame(actual).set_index(keys).sort_index()
        y=read(prefix,key,fs).set_index(keys).sort_index()
        pd.testing.assert_index_equal(x.index,y.index)
        with localcontext() as ctx:
            ctx.prec=PREC
            err=max(abs(a-b)/max(D(1),abs(a),abs(b)) for f in fs for a,b in zip(x[f],y[f]))
            print(prefix,key,len(x),err)
            assert err<D('1e-55')


if __name__=='__main__':
    check('SYNTHETIC')
    check('NEAR')
