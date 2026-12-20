"""Simulated daily panel and legacy axes. Historical archives are not imported."""
from pathlib import Path
import math
import sys
import copy
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
K = HERE.parents[4].parent/'PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi'
sys.path[:0] = [str(HERE),str(K)]
import author
import verification
from revision_stats_verify import walk


def fixture():
    dates = pd.to_datetime([f'{y}-01-05' for y in range(2015,2022)])
    index = pd.MultiIndex.from_product([dates,author.P],names=['den','ticker'])
    data = {}
    for j,k in enumerate(author.NEW):
        f = index.to_frame(index=False)
        f['net'] = [float((t%17-8)*j*.01+.00002*(t//17)) if j!=2 else 0. for t in range(len(f))]
        data[k] = dict(dni=f,source_calendar=pd.DataFrame(dict(date=dates)))
    previous = {}
    for j,key in enumerate(sorted(author.legacy_keys())):
        column = [0.]*7
        column[j%7] = .125 if j%2 else 0.
        previous[key] = dict(Y=dict(values=column),P=dict(values=[sum(column)]+[0.]*16))
    panels = {k:copy.deepcopy(data) for k in 'AB'}
    return {k:dict(rows=copy.deepcopy(previous)) for k in 'AB'},panels


@pytest.mark.parametrize('count',[None,20550])
def test_both(count):
    old,panel = fixture()
    assert set(old['A']['rows'])==verification.earlier()
    first = author.evaluate(old,panel,count)
    other = verification.evaluate(old,panel,count)
    assert max(walk(first,other))<=2e-12
    assert first['differences']['q']==[] and first['differences']['sign']==[]
    for side in 'AB':
        assert len(first[side]['rows'])==169
        t = first[side]['rows']['C131:T-S6']
        assert t['Y']['values'][0]==0. and t['Y']['values'][1]==.00002
        assert t['Y']['highest']==t['Y']['largest'] and list(t['Y']['highest'])==['2021']
        zero = first[side]['rows']['C131:BASE-S6']
        assert zero['Y']['neff'] is None and zero['P']['share'] is None
        assert len(zero['Y']['highest'])==7
        for b in (7,4):
            g = first[side]['grids']['B'+str(b)]
            assert len(g['winners'])==1<<b
            assert g['rows']['C131:BASE-S6']['n']==1<<b
            assert sorted(x['rank'] for x in g['rows'].values())==list(range(1,170))
            assert all(len(x['U'])==1<<b and x['n']<=x['nmax']<=1<<b
                       and x['holm']==1<<b and ('current' in x)==(count is not None)
                       for x in g['rows'].values())


@pytest.mark.parametrize('change',['short','date','paper','nonfinite','key','old','wrong','mixed','lost'])
def test_stop(change):
    old,panel = fixture()
    t = panel['B'][author.NEW[0]]
    d = t['dni']
    if change=='short':
        t['dni'] = d.iloc[:-1]
    if change=='date':
        d.loc[0,'den'] = pd.Timestamp('2014-12-01')
    if change=='paper':
        d.loc[2,'ticker'] = 'BAD'
    if change=='nonfinite':
        d.loc[3,'net'] = float('inf')
    if change=='key':
        t['dni'] = pd.concat([d,d.iloc[:1]])
    if change=='old':
        old['A']['rows'].pop('C118:S6-1')
    if change=='wrong':
        d.loc[1,'net'] += 3e-12
    if change=='mixed':
        t['source_calendar'].loc[0,'date'] = pd.Timestamp('2013-01-02')
    if change=='lost':
        panel['B'].pop('C131:DAY-S6')
    for impl in (author,verification):
        with pytest.raises(ValueError):
            impl.evaluate(old,panel,None)


def test_half_even_and_divergence():
    assert author.quantize(1./8192)==round((1./8192)*10**12)
    old,panel = fixture()
    panel['B'][author.NEW[0]]['dni'].loc[0,'net'] += 1.e-12
    result = author.evaluate(old,panel,None)
    assert result['differences']['sign']
    assert max(walk(result,verification.evaluate(old,panel,None)))<=2e-12


def test_synthetic_bridges():
    import json
    sys.path.insert(0,str(HERE.parent/'preflight'))
    from envelope import TEMP
    from projection import read_proj
    old,_ = fixture()
    for kind in ('cash','positive'):
        events = [json.loads(e) for e in (HERE.parent/f'preflight/check02-{kind}.jsonl').read_bytes().splitlines()]
        assert events[0]['scope']=='generated' and events[-1]['event']=='PASS'
        root = Path(events[2]['root'])
        assert root.resolve()==root and root.parent==TEMP and root.name.startswith('bridge-')
        streams = {}
        for role,s in [('author','A'),('independent','B')]:
            files, = [e['files'] for e in events if e['event']=='PUBLISHED' and e['role']==role]
            streams[s] = read_proj(root/role,files,Path.read_bytes)
        obj = author.evaluate(old,streams,20550)
        assert max(walk(obj,verification.evaluate(old,streams,20550)))<=2e-12
        if kind=='cash':
            assert not any(obj['A']['rows']['C131:T-S6']['Y']['values'])


def test_synthetic_run_and_denial(tmp_path,monkeypatch):
    import engine
    old,panel = fixture()
    done = []
    result = engine.compute('author',old,panel,20550,lambda *row:done.append(row))
    assert len(set(done))==342
    assert len(engine.canonical(result))<engine.MAXIMUM-65536
    assert result['min_b_m']==12 and result['min_b_N']==19
    assert result['N0']==20534
    monkeypatch.setattr(engine,'origin',lambda *args:pytest.fail('early old read'))
    monkeypatch.setattr(engine,'load_panel',lambda *args:pytest.fail('early current read'))
    with pytest.raises(ValueError):
        engine.run('author',tmp_path/'wrong.json')
    assert not list(tmp_path.iterdir())


def test_prior_panel():
    import engine
    old,panel = fixture()
    result = engine.compute('check',old,panel,None,lambda *args:None)
    result.update(m=156,N=20534)
    for s in 'AB':
        result[s]['rows'] = {k:v for k,v in result[s]['rows'].items() if not k.startswith('C131:')}
    assert engine.old_axes(result,author.legacy_keys()) is result
    key = 'C118:S6-1'
    for value in (True,1,float('nan')):
        result['B']['rows'][key]['P']['values'][0] = value
        with pytest.raises(ValueError):
            engine.old_axes(result,author.legacy_keys())


def test_synthetic_publication(tmp_path,monkeypatch):
    import engine
    old,panel = fixture()
    plan = dict(N=20550,old={},code=engine.modules())
    monkeypatch.setattr(engine,'origin',lambda keys,pins:([old,old],0.))
    monkeypatch.setattr(engine,'load_panel',lambda p:panel)
    monkeypatch.setattr(engine,'TEMP',tmp_path)
    monkeypatch.setattr(engine,'room',lambda p:2**34)
    p = tmp_path/'stub'
    p.write_bytes(b'generated')
    pin = engine.sha(p.read_bytes())
    for name in ('author','check'):
        root = tmp_path/name
        monkeypatch.setattr(engine,'verify_plan',lambda role,file:(plan,pin,root,p,pin))
        engine.run(name,p)
        log = list(map(engine.parse_entry,(root/'journal.jsonl').read_bytes().splitlines()))
        assert [x['event'] for x in log]==['START','SUCCESS']
        assert log[-1]['masks']==48672 and log[-1]['drops']==8112
        engine.bound(root/'result.json',log[-1]['sha256'])
    assert (tmp_path/'author/result.json').read_bytes()==(tmp_path/'check/result.json').read_bytes()
    root = tmp_path/'failed'
    monkeypatch.setattr(engine,'load_panel',lambda p:1/0)
    with pytest.raises(ZeroDivisionError):
        engine.run('author',p)
    assert engine.parse_entry((root/'journal.jsonl').read_bytes().splitlines()[-1])['event']=='ERROR'
