"""Artificial grids only. Independent D-215 trace and malformed cases."""
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_inversion_check as m

NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
A,B,C = NAMES[:3]


@pytest.mark.parametrize('v,expected',[(1/8192,122070312),(3/8192,366210938),(6.5e-12,7),
                                       (7.5e-12,7),(0.,0),(float(2**80),10**12*2**80)])
def test_exact(v,expected):
    assert m.ticks(v)==expected and m.ticks(-v)==-expected


def test_dynamic_fifo():
    debt = {t:deque() for t in NAMES}
    for t,amt in [(A,-8),(B,-3),(C,-2)]:
        m.settle(debt[t],1,amt)
    m.settle(debt[A],2,-5)
    m.settle(debt[A],3,6)
    assert m.snapshot(debt)[A]==(7,4)
    m.settle(debt[B],4,100)
    assert m.snapshot(debt)[A]==(7,2)
    m.settle(debt[A],5,4)
    m.settle(debt[B],5,-7)
    assert m.snapshot(debt)[A]==(3,0)
    assert m.snapshot(debt)[B]==(7,0)
    assert m.snapshot(debt)[C]==(2,0)


def test_trace_before_repayment_and_carry():
    assert NAMES==m.NAMES
    days = ['2018-12-30','2018-12-31','2019-01-01','2019-01-02']
    # Each tuple is current ticks, opening debt and opening weighted debt.
    expected = [{A:(-10,0,0)},{A:(0,10,0),B:(-10,0,0),C:(-10,0,0)},
                {A:(-5,10,0),B:(10,10,10),C:(1,10,10)},{A:(0,15,0),C:(0,9,0)}]
    lines = []
    history = {}
    chosen = {}
    for i in (0,1):
        for j,d in enumerate(days):
            day = {}
            for t in NAMES:
                row = expected[j].get(t,(0,0,0)) if i==0 else (0,0,0)
                lines.append('|'.join(map(str,[i,d,t,*row]))+'\n')
                day[t] = row[0]
            history[i,d] = day
            chosen[i,d] = {A,B,C}
    result = m.scan(days,history,chosen)
    assert result['trace']==sha256(''.join(lines).encode()).hexdigest()
    assert len(result['groups'])==12
    for group,obj in result['groups'].items():
        if group.startswith('S5/R2/'):
            assert obj==dict(dates=1,left=1,right=2,possible=False,pairs=[[days[2],A,B],[days[2],A,C]])
        else:
            assert obj==dict(dates=0,left=0,right=0,possible=False,pairs=[])


def test_order_controls():
    before = {t:(0,0) for t in NAMES}
    before.update({A:(2,2),B:(1,0),C:(5,0)})
    d = '2019-01-01'
    assert list(m.classify(d,{A,B,C},before))==[
        ('REVERSE',[d,B,A]),('REVERSE',[d,C,A]),('DEPTH',[d,C,A])]
    before.update({A:(2,0),B:(3,3)})
    assert list(m.classify(d,{A,B},before))==[('REVERSE',[d,A,B]),('NEUTRAL',[d,A,B])]


def test_exact_average_and_all_17():
    n = 2**75
    before = {t:(n,n) for t in NAMES}
    before[B] = n,n+1
    before[C] = n,n-1
    # Across 17, A exactly equals the mean. B is strictly above.
    assert ('REVERSE',['2019-01-01',A,B]) in m.classify('2019-01-01',{A,B},before)
    before[C] = n,n-2
    assert list(m.classify('2019-01-01',{A,B},before))==[]


@pytest.mark.parametrize('n,l,r,ok',[(20,5,5,True),(19,5,5,False),(20,4,5,False),(20,5,4,False)])
def test_threshold(n,l,r,ok):
    rows = [[f'2018-01-{i+1:02}',NAMES[i%l],NAMES[7+i%r]] for i in range(n)]
    assert m.summarize(rows)==dict(pairs=rows,dates=n,left=l,right=r,possible=ok)


def previous():
    obj = {k:dict(keys=[],dates=0,tickers=0,possible=False) for k in m.PARTS}
    obj['S5/R1'] = dict(keys=[['2015-01-02',A],['2015-01-02',B]],dates=1,tickers=2,possible=False)
    return obj


@pytest.mark.parametrize('bad',['keys','ticker','date','order','single','repeat','part','counts','bool','fields'])
def test_bad_keys(bad):
    obj = previous()
    block = obj['S5/R1']
    keys = block['keys']
    if bad=='keys':
        del obj['S6/R1']
    elif bad=='ticker':
        keys[1][1] = 'OTHER'
    elif bad=='date':
        keys[0][0] = '2015-02-29'
    elif bad=='order':
        keys.reverse()
    elif bad=='single':
        keys.pop()
        block['tickers'] = 1
    elif bad=='repeat':
        keys.insert(0,keys[0])
    elif bad=='part':
        obj['S5/R2'] = block
    elif bad=='counts':
        block['dates'] = True
    elif bad=='bool':
        block['possible'] = 0
    else:
        block['extra'] = 0
    with pytest.raises(ValueError):
        m.support(obj)


@pytest.fixture(scope='module')
def grid():
    frame = pd.MultiIndex.from_product([[0,1],NAMES,pd.date_range('2015-01-01',periods=1765)
                                        .strftime('%Y-%m-%d')],names=['i','t','d']).to_frame(index=False)
    frame['net'] = 0.
    return frame


@pytest.mark.parametrize('bad',['nan','inf','d32','missing','shift','duplicate','order','support'])
def test_grid(grid,bad):
    df = grid.copy()
    selected = m.support(previous())
    if bad in ('nan','inf'):
        df.loc[0,'net'] = float(bad)
    elif bad=='d32':
        df['net'] = df.net.astype('float32')
    elif bad=='missing':
        df = df.iloc[:-1]
    elif bad=='shift':
        df.loc[len(df)-1,'d'] = '2021-12-30'
    elif bad=='duplicate':
        df.loc[0,'d'] = df.loc[1,'d']
    elif bad=='order':
        df = df.iloc[::-1]
    else:
        selected[1,'2021-12-30'] = {A,B}
    with pytest.raises(ValueError):
        m.projection(df,selected)


def write(path,raw):
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


@pytest.fixture
def sealed(tmp_path,monkeypatch,grid):
    state = tmp_path.resolve()/'state'
    base = state/'revision_market_check_02'
    prev = state/'revision_support_check_01'
    base.mkdir(parents=True)
    prev.mkdir()
    monkeypatch.setattr(m,'STATE',state)
    card = state.parent/'kartochki'/'REVISION_INVERSION.md'
    card.parent.mkdir()
    monkeypatch.setattr(m,'CARD',write(card,b'example'))
    frame = pd.concat([grid,grid.iloc[:1].assign(i=2)],ignore_index=True)
    raw = frame.assign(unused='drop').to_parquet(index=False)
    hashes = {k+'.parquet':'unread' for k in 'DTFHJLPR'}
    hashes['D.parquet'] = write(base/'D.parquet',raw)
    ids = ['C124:REF118-S5','C124:REF118-S6','C124:S5-3','C124:S6-3','C125:S5-2',
           'C125:S6-3','C126:S5-3','C126:S6-2','C128:S5-1','C128:LOSS-S5','C128:S6-1','C128:ALL-S6']
    h = write(base/'manifest.json',m.encode(dict(stage='A',role='independent',
                                                  ids=ids,inputs=['test'],sha256=hashes)))
    events = [dict(unit='run',status='START')]
    for unit in ids+['meta124','meta125','meta126','meta128']:
        events.extend(dict(unit=unit,status=status) for status in ('START','SUCCESS'))
    events.append(dict(unit='run',status='SUCCESS',manifest_sha256=h))
    j = write(base/'journal.jsonl',b''.join(map(m.encode,events)))
    pair = state/'revision_market_compare_01.json'
    monkeypatch.setattr(m,'PAIR',write(pair,m.encode(dict(status='PASS',stage='A',
                                                           check_sha256=h,journals=['unused',j]))))
    r = write(prev/'result.json',m.encode(previous()))
    trial = [dict(status='START',role='independent'),dict(status='SUCCESS',sha256=r,
             inputs=dict(comparison=m.PAIR,manifest=h,journal=j))]
    monkeypatch.setattr(m,'SUPPORT',write(prev/'journal.jsonl',b''.join(map(m.encode,trial))))
    return base,prev,pair,state/m.OUTPUT


def journal(out):
    return [json.loads(row) for row in (out/'journal.jsonl').read_bytes().splitlines()]


def test_one_shot(sealed,monkeypatch,grid):
    base,_,_,out = sealed
    original = pd.read_parquet

    def intercept(stream,**kwargs):
        assert [x['status'] for x in journal(out)]==['START']
        assert kwargs==dict(columns=['i','t','d','net'],filters=[('i','in',[0,1])])
        assert stream.getvalue()==(base/'D.parquet').read_bytes()
        return original(stream,**kwargs)
    monkeypatch.setattr(pd,'read_parquet',intercept)
    m.run()
    data = (out/'result.json').read_bytes()
    obj = json.loads(data)
    expected = ''.join(f'{i}|{d}|{t}|0|0|0\n' for i in (0,1) for d in grid.d.unique() for t in NAMES)
    assert obj['trace']==sha256(expected.encode()).hexdigest()
    assert len(obj['groups'])==12 and not any(g['possible'] for g in obj['groups'].values())
    before = journal(out)
    assert [x['status'] for x in before]==['START','SUCCESS']
    assert before[1]['sha256']==sha256(data).hexdigest()
    with pytest.raises(FileExistsError):
        m.run()
    assert journal(out)==before


@pytest.mark.parametrize('kind',['stage','status','check_sha256','journals','digest','D.parquet',
                                 'manifest.json','journal.jsonl','history','result.json','terminal','interrupt'])
def test_integrity(sealed,monkeypatch,kind):
    base,prev,pair,out = sealed
    if kind=='interrupt':
        def stop(*args,**kwargs):
            raise KeyboardInterrupt
        monkeypatch.setattr(pd,'read_parquet',stop)
    elif kind=='terminal':
        events = journal(prev)
        events[-1]['status'] = 'ERROR'
        monkeypatch.setattr(m,'SUPPORT',write(prev/'journal.jsonl',b''.join(map(m.encode,events))))
    elif kind=='history':
        (prev/'journal.jsonl').write_bytes(b'{}')
    elif '.' in kind:
        path = (prev if kind=='result.json' else base)/kind
        path.write_bytes(path.read_bytes()+b' ')
    elif kind=='digest':
        pair.write_bytes(b'{}')
    else:
        obj = json.loads(pair.read_bytes())
        obj[kind] = ['unused','bad'] if kind=='journals' else 'bad'
        monkeypatch.setattr(m,'PAIR',write(pair,m.encode(obj)))
    with pytest.raises(KeyboardInterrupt if kind=='interrupt' else ValueError):
        m.run()
    assert [x['status'] for x in journal(out)]==['START','INTERRUPTED' if kind=='interrupt' else 'ERROR']
    assert not (out/'result.json').exists()
