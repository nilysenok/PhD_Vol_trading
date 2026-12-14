"""Generated metrics only. Never invoke a real publication."""
from pathlib import Path
import math
import sys
import json
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_measure_author as a


def record(s='S5',y=None,cap=0.,w5=True):
    goals = a.GOALS[s]
    values = list(goals if y is None else y)
    m = max([0.]+[(g-x)/abs(g) for g,x in zip(goals,values)])
    metrics = dict(zip(a.FIELDS,values),ekspoziciya_pct=1.,mera=m)
    return [values,None,None,[metrics,dict(mera=cap),dict(measure=cap-m),dict(measure=m<=cap,without_best5=w5)]]


def test_zero_and_ties():
    assert a.evaluate('S5',record())==[[0.]*4,0.,'0000','0000',[0.]*4]
    y = [0.,0.,-1.9,28.9]
    assert a.evaluate('S5',record(y=y,cap=.5))==[[1.,1.,0.,.5],.5,'1100','1100',[.5,.5,0.,0.]]
    assert a.evaluate('S5',record(y=y,cap=1.))[2:4]==['1100','0000']


def test_signed_dd():
    y = [2.06,3.7,-9.4,30.7]
    value = a.evaluate('S6',record('S6',y,.25))
    assert value==[[0.,0.,1.,.5],.25,'0010','0011',[0.,0.,.75,.25]]


@pytest.mark.parametrize('bad',['y','dd','nan','cap','control','measure','margin','bool','near','year'])
def test_rejections(bad):
    r = record()
    m,c,g,p = r[3]
    if bad=='y':
        r[0][0] += 1e-14
    if bad=='dd':
        r[0][2] = m['prosadka_pct'] = 1.
    if bad=='nan':
        m['dohodnost_pct'] = math.inf
    if bad=='cap':
        c['mera'] = -1.e-16
    if bad=='control':
        c.update(m,mera=1.)
    if bad=='measure':
        m['mera'] = -1e-16
    if bad=='margin':
        g['measure'] = -1e-16
    if bad=='bool':
        p['measure'] = 1
    if bad=='near':
        m['mera'] = 1e-16
    if bad=='year':
        p['without_best5'] = None
    with pytest.raises(ValueError):
        a.evaluate('S5',r)


def fixture():
    rows = {}
    for family,n in [('S5',55),('S6',54)]:
        for i in range(n):
            key = f'C{110+i//3}:{family}-{i%3+1}'
            rows[key] = record(family,w5=False,y=[0.,0.,-1.,0.] if i==0 else None)
    rows['C109:S5-1'] = None
    rows['C102:S6-1'] = None
    rows['C104:S6-2'] = record('S6')
    rows['C104:S6-2'][3][0]['ekspoziciya_pct'] = 0.
    return dict(rows=rows),dict(centres=dict.fromkeys(rows))


def test_group_counts():
    p,h = fixture()
    result = a.compute(p,h)
    assert len(result['rows'])==109
    for s,n in [('S5',55),('S6',54)]:
        assert result['groups'][s+'/both']==dict(n=1,active=[1,1,0,1],over=[1,1,0,1],masks={'1101':1})
        assert result['groups'][s+'/all']['masks']=={'1101':1,'0000':n-1}
    h['centres'].pop('C110:S6-1')
    with pytest.raises(ValueError,match='coverage'):
        a.compute(p,h)
    assert a.summarize([])==dict(n=0,active=[0]*4,over=[0]*4,masks={})


@pytest.mark.parametrize('status',['SUCCESS','ERROR','INTERRUPTED'])
def test_journal(status,monkeypatch,tmp_path):
    state = tmp_path/'state'
    state.mkdir()
    folder = state/'revision_measure_author_01'
    card = tmp_path/'kartochki/REVISION_MEASURE.md'
    card.parent.mkdir()
    card.write_bytes(b'fake')
    monkeypatch.setattr(a,'D',tmp_path)
    monkeypatch.setattr(a,'CONTRACT',a.sha(b'fake'))
    for kind in ('pareto','map'):
        for role in ('author','check'):
            j = state/f'revision_{kind}_{role}_01/journal.jsonl'
            j.parent.mkdir()
            j.write_text(json.dumps(dict(status='SUCCESS',sha256=a.sha(b'fake'))))
    def fake():
        assert json.loads((folder/'journal.jsonl').read_text())['status']=='START'
        if status=='ERROR':
            raise ValueError()
        if status=='INTERRUPTED':
            raise KeyboardInterrupt()
        return fixture()
    monkeypatch.setattr(a.verified,'check',fake)
    if status=='SUCCESS':
        a.main()
    else:
        with pytest.raises(ValueError if status=='ERROR' else KeyboardInterrupt):
            a.main()
    start,end = map(json.loads,(folder/'journal.jsonl').read_text().splitlines())
    assert start['status']=='START' and end['status']==status
    if status=='SUCCESS':
        assert end['sha256']==a.sha((folder/'result.json').read_bytes()) and len(end['inputs'])==4
    else:
        assert not (folder/'result.json').exists()
    with pytest.raises(FileExistsError):
        a.main()
