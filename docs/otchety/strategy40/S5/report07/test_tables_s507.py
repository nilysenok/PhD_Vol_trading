"""Small numerical examples only. No calls to the sealed publications."""
from dataclasses import replace
from datetime import timedelta
import io
import zlib

import pandas as pd
import pytest

from report07.strata import cell_totals
from report07.export import lines,record,check_form,digest,verify,ALL
from s507.coverage import folds,matched
from study07.flow import flat,layout,cells,FEATURES,CELL
from study07.test_flow_s507 import D,sample


def example(mode):
    rows=[sample(0,-.001,D),sample(0,-.001,D+timedelta(days=1)),
          sample(1,0.,D+timedelta(days=2)),
          replace(sample(0,.01,D),p='MTLR')]
    if mode=='none':
        rows=[]
    if mode=='one':
        rows=rows[:2]
    base=dict(book='B_Q',part='R1',label='B_Q')
    stat=matched('B_Q',rows)
    motion={('Q',row.day,row.p):dict.fromkeys(FEATURES,None) for row in rows}
    for v in rows:
        motion['Q',v.day,v.p].update(net=v.money,j=4)
    _,_,shapes=layout(rows,'B_Q','',motion,stat)
    support=pd.DataFrame([dict(base,**flat(stat))])
    data=dict(support=support,complete=support.copy(),
        shapes=pd.DataFrame([dict(base,**v) for v in shapes]),
        cells=pd.DataFrame([dict(base,**q) for q in cells('B_Q',rows,stat)],columns=[*base,*CELL]),
        exclusions=pd.DataFrame([dict(base,excluded=k,**flat(matched('B_Q',group))) for k,group in folds(rows,1)]))
    return {k:pd.read_parquet(io.BytesIO(f.to_parquet(index=False,compression='zstd'))) for k,f in data.items()}


@pytest.mark.parametrize('mode',['none','one','both'])
def test_counts(mode):
    sample=example(mode)
    cell_totals(sample)
    for f in sample.values():
        raw=''.join(lines(f)).encode()
        record(raw,len(f))


@pytest.mark.parametrize('field,value',[
    ('weight','1/3'),('mass',0),('opposite',2),('n',22),('year',2019),('j',6),('length',1),
    ('mean_money','0'),('sums_x','0'),('contribution_rf','0'),('contribution_fresh',None)])
def test_bad_entry(field,value):
    tables=example('both')
    tables['cells'].loc[0,field]=value
    with pytest.raises((TypeError,ValueError)):
        cell_totals(tables)


def test_wrong_year():
    tables=example('both')
    cuts=tables['exclusions']
    cuts.loc[[0,1],'excluded']=cuts.loc[[1,0],'excluded'].tolist()
    with pytest.raises(ValueError,match='mass removed'):
        cell_totals(tables)


def test_changed_numerator():
    tables=example('both')
    cuts=tables['exclusions']
    cuts.loc[1,'means']='[["0","1","0"],["0","0","0"]]'
    with pytest.raises(ValueError,match='exact sum'):
        cell_totals(tables)


def test_file_set(tmp_path):
    payload=''.join(lines(pd.DataFrame(dict(symbol=['A','Б'])))).encode()
    blob,stamp=record(payload,2)
    root=tmp_path.resolve()
    manifest={k:stamp for k in ALL}
    for k in ALL:
        (root/(k+'.jsonl.gz')).write_bytes(blob)
    verify(root,manifest)
    (root/'fronts.jsonl.gz').write_bytes(blob[:-1])
    with pytest.raises(ValueError):
        verify(root,manifest)
    (root/'extra').write_bytes(b'')
    with pytest.raises(ValueError,match='folder'):
        verify(root,manifest)


def test_broken_crc():
    blob,info=record(b'{"columns":["a"],"rows":0}\n',0)
    broken=blob[:-8]+bytes([blob[-8]^1])+blob[-7:]
    with pytest.raises(zlib.error):
        check_form(broken,dict(info,sha=digest(broken)))


@pytest.mark.parametrize('raw',[
    b'{"columns":["a","a"],"rows":1}\n[[1,1]]\n',b'{"columns":["a"],"rows":1}\n[[1,1]]\n',
    b'{"columns":["a"],"rows":1}\n[[2]]',b'{"columns":["a"],"rows":1}\n[[1]]\n[[2]]\n',
    b'{"columns":["a"],"rows":1}\n[[]]\n',b'{"columns":["a"],"rows":1}\n[1]\n'])
def test_columns(raw):
    with pytest.raises(ValueError):
        record(raw,1)


def test_wrong_support():
    t=example('both')
    t['support'].loc[0,'means']='[["0","1","0"],["0","0","0"]]'
    with pytest.raises(ValueError,match='support link'):
        cell_totals(t)


def test_close_to_zero_delta():
    from fractions import Fraction as Q
    from report07.strata import decomposition
    from study07.geometry import BOUND,DAYS,COMPARE,Book,bridge
    # Positive saving and nearly equal net, with distinct loads.
    a=Book(1,Q(3),Q(1)+Q(1,2**60),Q(1,4),Q(1,8))
    b=Book(2,Q(5),Q(5,4),Q(1,2),Q(1,8))
    out=bridge(a,b)
    base={k:float(v) for k,v in out.items()}
    base.update(ratio_exact=str(out['ratio']),new=float(out['delta']),lost=0.,common=0.)
    groups=[]
    ex=[]
    for j,k,p in COMPARE:
        for axis in ('entry','financial'):
            key=dict(a=j,b=k,part=p,axis=axis)
            row={**key,**base}
            for i,side,s in [(1,a,'left'),(0,b,'right')]:
                values=dict(n=side.buys,bars=0,turn=0.,nominal=1.,net=float(side.net),x=float(side.x),
                      rf=float(side.rf),fee=float(side.fee),strict_net=0.,strict=0,load=float(side.load))
                row.update({s+'_'+col:v for col,v in values.items()})
                groups.append(dict(key,side=i,**values))
            ex.append(row)
    money=dict(net=0.,gross=1.,fee=1.,x=-1.,rf=1.,actual_gap=-1.,night_gross=0.,night_fee=0.,
           target=1.,pre_gap=1.,net_gap=0.,upper_gross=2.,upper_net=1.,buys=1,rights=2,campaigns=1,carry=0)
    frames=dict(exchange=pd.DataFrame(ex),margins=pd.DataFrame(groups),
            clock=pd.DataFrame([dict(part=p,book=k,net=0.,entry_net=0.) for k in DAYS for p in ('R1','R2')]),
            targets=pd.DataFrame([dict(money,book=k,part=p,axis=axis) for k,p,axis in BOUND]))
    decomposition(frames)
    frames['exchange'].loc[1,'ratio_exact']='1'
    with pytest.raises(ValueError,match='fee share'):
        decomposition(frames)
