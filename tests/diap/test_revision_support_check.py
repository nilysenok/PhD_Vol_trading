"""Temporary A publications and generated evening timestamps only."""
from datetime import date,timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_support_check as s

NAMES = ['AFLT','ALRS','HYDR','IRAO','LKOH']


def fake():
    rows = []
    gold = {}
    for i,total in enumerate((973,844)):
        used = 0
        for part,n,k,ok in (('R1',20,4 if i else 5,i==0),('R2',19+i,5,i==1)):
            keys = []
            for j in range(n):
                if part=='R1':
                    d = date(2018,12,31)-timedelta(days=j)
                else:
                    d = date(2019,1,1)+timedelta(days=j) if j else date(2021,12,30)
                for t in NAMES[:k]:
                    keys.append([str(d),t])
                    rows.append((i,t,str(d)+'T18:59:59'))
                    used += 1
            gold[f'S{i+5}/{part}'] = dict(keys=sorted(keys),dates=n,tickers=k,possible=ok)
        for j in range(total-used):
            rows.append((i,'VTBR',str(date(2015,1,1)+timedelta(days=j))+'T18:20:00'))
    return pd.DataFrame(sorted(rows),columns=['i','t','entry']),gold


def test_threshold_and_singles():
    frame,gold = fake()
    assert s.bound(frame)==gold
    assert s.ALLOWED==set('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())


def test_date_boundary():
    frame,_ = fake()
    mask = frame.entry.str.startswith('2019-01-02')
    frame.loc[mask,'entry'] = '2019-01-01T18:20:01'
    assert s.bound(frame)['S5/R2']['keys'][0]==['2019-01-01','AFLT']


@pytest.mark.parametrize('bad',[
    '2014-12-31T18:20:00','2021-12-31T18:20:00','2018-02-29T18:20:00',
    '2018-12-01T18:19:59','2018-12-01T19:00:00','2018-12-01T18:21:60',
    '2018-12-01T18:20:00+03:00','2018-12-01 18:20:00','2018-12-01T18:20:00.0',
    '2018-12-1T18:20:00',None])
def test_bad_entry(bad):
    frame,_ = fake()
    frame.loc[0,'entry'] = bad
    with pytest.raises(ValueError):
        s.bound(frame)


def test_integrity():
    frame,_ = fake()
    for field,v,msg in [('i',2,'index'),('i',False,'index'),('t','AF','ticker'),
                        ('entry',frame.entry[1][:10]+'T18:25:00','duplicate')]:
        copy = frame.astype(object)
        copy.at[0,field] = v
        with pytest.raises(ValueError,match=msg):
            s.bound(copy)
    for copy,msg in [(frame.iloc[::-1],'order'),(frame.iloc[1:],'counts'),
                     (frame.assign(net=1),'schema')]:
        with pytest.raises(ValueError,match=msg):
            s.bound(copy)


def store(path,raw):
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


@pytest.fixture
def sealed(tmp_path,monkeypatch):
    state = tmp_path.resolve()/'state'
    base = state/'revision_market_check_02'
    base.mkdir(parents=True)
    monkeypatch.setattr(s,'STATE',state)
    card = state.parent/'kartochki'/'REVISION_PORTFOLIO_SUPPORT.md'
    card.parent.mkdir()
    monkeypatch.setattr(s,'CARD',store(card,b'fake'))
    frame,gold = fake()
    frame.loc[len(frame)] = [2,'OTHER','unused']
    payload = frame.assign(unused='drop').to_parquet(index=False)
    hashes = {k+'.parquet':'unread' for k in 'DTFHJLPR'}
    hashes['T.parquet'] = store(base/'T.parquet',payload)
    ids = ['C124:REF118-S5','C124:REF118-S6','C124:S5-3','C124:S6-3','C125:S5-2',
           'C125:S6-3','C126:S5-3','C126:S6-2','C128:S5-1','C128:LOSS-S5','C128:S6-1','C128:ALL-S6']
    h = store(base/'manifest.json',s.encode(dict(stage='A',role='independent',
                                                  ids=ids,inputs=['test'],sha256=hashes)))
    events = [dict(unit='run',status='START')]
    for unit in ids+['meta124','meta125','meta126','meta128']:
        events.extend(dict(unit=unit,status=status) for status in ('START','SUCCESS'))
    events.append(dict(unit='run',status='SUCCESS',manifest_sha256=h))
    j = store(base/'journal.jsonl',b''.join(map(s.encode,events)))
    pair = state/'revision_market_compare_01.json'
    monkeypatch.setattr(s,'PAIR',store(pair,s.encode(dict(status='PASS',stage='A',
                                                           check_sha256=h,journals=['unused',j]))))
    return base,gold,pair,state/s.OUTPUT


def journal(out):
    return [json.loads(row) for row in (out/'journal.jsonl').read_bytes().splitlines()]


def test_projection_and_one_shot(sealed,monkeypatch):
    base,gold,_,out = sealed
    original = pd.read_parquet

    def intercept(stream,**kwargs):
        assert [x['status'] for x in journal(out)]==['START']
        assert kwargs==dict(columns=['i','t','entry'],filters=[('i','in',[0,1])])
        assert stream.getvalue()==(base/'T.parquet').read_bytes()
        return original(stream,**kwargs)
    monkeypatch.setattr(pd,'read_parquet',intercept)
    s.run()
    data = (out/'result.json').read_bytes()
    assert json.loads(data)==gold
    before = journal(out)
    assert [x['status'] for x in before]==['START','SUCCESS']
    assert before[1]['sha256']==sha256(data).hexdigest()
    assert set(before[1]['inputs'])=={'T.parquet','contract','comparison','manifest','journal','code','verify'}
    with pytest.raises(FileExistsError):
        s.run()
    assert journal(out)==before


@pytest.mark.parametrize('kind',['stage','status','check_sha256','journals','digest','T.parquet',
                                 'manifest.json','journal.jsonl','interrupt'])
def test_fails_closed(sealed,monkeypatch,kind):
    base,_,pair,out = sealed
    if kind=='interrupt':
        def stop(*args,**kwargs):
            raise KeyboardInterrupt
        monkeypatch.setattr(pd,'read_parquet',stop)
    elif '.' in kind:
        path = base/kind
        path.write_bytes(path.read_bytes()+b' ')
    elif kind=='digest':
        pair.write_bytes(b'{}')
    else:
        obj = json.loads(pair.read_bytes())
        obj[kind] = ['unused','bad'] if kind=='journals' else 'bad'
        monkeypatch.setattr(s,'PAIR',store(pair,s.encode(obj)))
    with pytest.raises(KeyboardInterrupt if kind=='interrupt' else ValueError):
        s.run()
    assert [x['status'] for x in journal(out)]==['START','INTERRUPTED' if kind=='interrupt' else 'ERROR']
    assert not (out/'result.json').exists()


def test_pairs_and_union_only():
    frame,_ = fake()
    omit = (frame.i==0)&frame.entry.str.startswith('2018')&~frame.t.isin(NAMES[:2])
    frame.loc[omit,'entry'] = [
        str(date(2017,4,1)+timedelta(days=j))+'T18:25:00' for j in range(omit.sum())]
    frame.loc[(frame.i==0)&frame.entry.str.startswith('2018-12-31')&(frame.t=='AFLT'),'t'] = 'SBER'
    group = s.bound(frame.sort_values(['i','t','entry']))['S5/R1']
    assert len(group['keys'])==40 and group['dates']==20
    assert group['tickers']==3 and not group['possible']
