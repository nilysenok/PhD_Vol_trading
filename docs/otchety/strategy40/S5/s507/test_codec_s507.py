"""Small test-only frames. No call to the trading contract or oracle."""
from datetime import timedelta
import io
import json

import pandas as pd
import pytest

from s506.schema import Feed
from s506.test_calendar_s506 import panel
from s507 import author,peer
from s507.codec import dense,sparse,restore,recover
from s507.engine import group
from s507.examples import stamp,bars
from s507.schema import DAY
from s507.test_calendar_s507 import D,D2,P

NAMES=(P,'IRAO','MTSS')


def invented(role):
    data={P:list(bars(1)),'IRAO':list(bars(9))}
    data[P].append((stamp(D,0),100,100,100,100,2))
    data[P]=[r for r in data[P] if r[0]!=stamp(D2,3)]
    feed=Feed(panel(data,role,[stamp(D,6)]))
    run=author.scan if role=='author' else peer.scan
    return list(run(feed,D-timedelta(days=3),D2,NAMES))


@pytest.fixture(scope='module')
def frames():
    first=invented('author')
    assert first==invented('independent')
    base,records=dense(first)
    other,plan=sparse(first)
    pd.testing.assert_frame_equal(base,other,check_exact=True)
    for k in DAY:
        pd.testing.assert_frame_equal(records[k],plan[k],check_exact=True)
    return base,records,{(d,p):s for d,p,s,_ in first}


def test_serialization(frames):
    def roundtrip(frame):
        return pd.read_parquet(io.BytesIO(frame.to_parquet(index=False)))
    ctx,plan,expected=frames
    assert len(ctx)==len(expected) and bool(expected[D,P].flags)
    assert not expected[D,P].decisions and expected[D2,P].f.missing
    out=restore(roundtrip(ctx),{k:roundtrip(x) for k,x in plan.items()},list(expected))
    assert out==expected
    index=group(out)
    assert 'B' in expected[D,'IRAO'].flags and not expected[D,'IRAO'].decisions
    assert index['B','IRAO']==(D2,) and not index['Q','MTSS']
    with pytest.raises(TypeError):
        index['Q',P]=()


def test_order_and_coverage(frames):
    ctx,plan,expected=frames
    with pytest.raises(ValueError):
        recover(ctx,plan)
    with pytest.raises(ValueError):
        restore(ctx,plan,list(reversed(expected)))
    with pytest.raises(ValueError):
        restore(ctx,dict(plan,Q=plan['Q'].iloc[::-1]),list(expected))
    with pytest.raises(ValueError):
        restore(ctx,dict(plan,Q=plan['Q'].assign(permission=True)),list(expected))


@pytest.mark.parametrize('which',['runs','old','future','prefix','calendar','mask','price','spacing'])
def test_tampering(frames,which):
    base,plan,expected=frames
    ctx=base.copy()
    i=list(expected).index((D,'IRAO'))
    fields=json.loads(ctx.at[i,'facts'])
    if which=='runs':
        fields[13][0][4]+=1
    elif which=='old':
        fields[14][0]=['99',1]
    elif which=='future':
        fields[4][0][0][-1]=D.isoformat()
    elif which=='prefix':
        fields[5]=31
    elif which=='calendar':
        fields[3][0]=30
    elif which=='mask':
        fields[11]=512
    elif which=='price':
        fields[12][0]='100/1'
    ctx.at[i,'facts']=json.dumps(fields,separators=(',',':'))+(' ' if which=='spacing' else '')
    with pytest.raises(ValueError):
        restore(ctx,plan,list(expected))
