from fractions import Fraction
import math
import pandas as pd
import pytest
from study03 import graph,strict
from study.summary import front
from s503.schema import NAMES


def matrices():
    act=graph.disagreement()
    out=[]
    for i in (0,1):
        dummy={k:dict.fromkeys(graph.AXES,123.) for k in NAMES}
        for item in act['pairs']:
            for target,values in item['values'][i].items():
                dummy[item['target']][target],dummy[item['other']][target]=values
        frame=front([dict(book=k,**row) for k,row in dummy.items()])
        out.append(frame)
    return out,act['pins']


def test_graph_roundtrip(tmp_path):
    pair,pins=matrices()
    item=graph.verify('matrix',pair,pins)
    assert item['status']=='FRONT_DISAGREEMENT' and item['count']==5 and len(item['pairs'])==242
    target=tmp_path/'journal'
    strict.emit(target,'START')
    receipt=strict.record(target,item)
    strict.emit(target,'SUCCESS',graph=receipt)
    raw=target.read_bytes()
    assert strict.validate(raw,'matrix')['pairs']==item['pairs']
    assert len(raw)<strict.MIB//2
    with pytest.raises(ValueError):
        strict.validate(raw,'R')
    with pytest.raises(ValueError):
        strict.validate(raw.replace(b'AGREE"',b'DISAGREE"',1),'matrix')
    assert graph.exact(-0.,0.)==('0',0)
    assert graph.exact(1.,math.nextafter(1.,0.))==(str(-Fraction(1,2**53)),-1)


@pytest.mark.parametrize('mode',['cash','positive','R'])
def test_order_unconditional(mode):
    pair,pins=matrices()
    with pytest.raises(ValueError,match='unexpected dominance'):
        graph.verify(mode,pair,pins)
    assert graph.verify(mode,[pair[0],pair[0]],pins)['count']==0


@pytest.mark.parametrize('mode',['counter','list','family','metric','missing','added','pin','reverse'])
def test_bad_proof(mode):
    pair,pins=matrices()
    x=pair[0]
    def change(field,value):
        x.loc[x.book=='CP',field]=value
    if mode=='counter':
        change('dominated',100)
    elif mode=='list':
        change('superior','unknown')
    elif mode=='family':
        change('family','combined')
    elif mode=='metric':
        change('annual',math.nextafter(x.loc[x.book=='CP','annual'].iat[0],-math.inf))
    elif mode=='added':
        change('dd',200.)
        pair[0]=front(x[['book',*graph.AXES]].to_dict('records'))
    elif mode=='missing':
        pair[1]=x
    elif mode=='pin':
        pins['author']='a'*64
    else:
        pair.reverse()
    with pytest.raises(ValueError):
        graph.verify('matrix',pair,pins)
