"""Only artificial measures and temporary journals."""
import hashlib
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_measure_check as m


def example(y=(0.,0.,-3.8,57.8),c=.5,ok=False,w=False):
    a = dict(zip(m.FIELDS,y))
    a.update(mera=1.,ekspoziciya_pct=1.)
    return [list(y),None,None,[a,dict(mera=c),dict(measure=c-1.),
                               dict(measure=ok,without_best5=w),None,None]]


def test_ties():
    item,both = m.examine('S5',example())
    assert item==[[1.,1.,1.,0.],.5,'1110','1110',[.5,.5,.5,0.]] and both
    g = m.statistics([item])
    assert g==dict(n=1,active=[1,1,1,0],over=[1,1,1,0],masks={'1110':1})


def test_one_max_multiple_violations():
    item,both = m.examine('S5',example(y=(0.,.9,-1.9,57.8),c=.25,w=True))
    assert item[2:4]==['1000','1100'] and not both


def test_exact_boundary_and_zero():
    item,both = m.examine('S5',example(c=1.,ok=True))
    assert item[2:4]==['1110','0000'] and not both
    row = example(m.TARGET['S6'],c=0.,ok=True)
    row[3][0]['mera']=0.
    row[3][2]['measure']=0.
    assert m.examine('S6',row)[0][2:4]==['0000','0000']


@pytest.mark.parametrize('bad',['dd','negative','coord','ctrl','nan','pred','int','edge','margin','wrong'])
def test_reject(bad):
    row = example()
    a,c,g,p = row[3][:4]
    if bad=='dd':
        a['prosadka_pct']=row[0][2]=.1
    if bad=='negative':
        c['mera']=-1.
    if bad=='coord':
        row[0][0]=.1
    if bad=='ctrl':
        c.update(zip(m.FIELDS,m.TARGET['S5']))
    if bad=='nan':
        a['mera']=float('nan')
    if bad=='pred':
        p['measure']=True
    if bad=='int':
        p['measure']=0
    if bad=='edge':
        c['mera']=1.-1e-14
        a['mera']=1.-2e-14
        g['measure']=c['mera']-a['mera']
        p['measure']=True
    if bad=='margin':
        c['mera']=1.
        p['measure']=True
        g['measure']=-1e-15
    if bad=='wrong':
        a['mera']=1.01
    with pytest.raises(ValueError):
        m.examine('S5',row)


def synthetic():
    data = {}
    for family,limit in [('S5',55),('S6',54)]:
        names = [f'C{k}:{family}-{j}' for k in range(104,129) if k not in (108,109,111,122,123,127)
                 for j in (1,2,3) if k!=128 or j<=(2 if family=='S5' else 1)]
        assert len(names)==limit+1
        for key in names:
            data[key]=example((0.,0.,0.,0.),w=family=='S5')
        data[f"C113:{family}-1"][3][0]["ekspoziciya_pct"]=0.
    data['C109:S6-1'] = None
    data['C100:S5-1'] = None
    return {'rows':data},{'centres':dict.fromkeys(data)}


def test_membership():
    p,h = synthetic()
    obj = m.evaluate(p,h)
    assert len(obj['rows'])==109 and obj['groups']['S6/all']['n']==54
    assert obj['groups']['S5/both']==dict(n=0,active=[0]*4,over=[0]*4,masks={})
    assert obj['groups']['S6/both']['masks']=={'1101':54}
    h['centres'].pop('C104:S6-3')
    with pytest.raises(ValueError):
        m.evaluate(p,h)


def test_one_shot(tmp_path):
    out = tmp_path/'new'
    def read():
        assert json.loads((out/'journal.jsonl').read_text())['status']=='START'
        return synthetic()
    for side in ['author','check']:
        for scope in ['map','pareto']:
            root = tmp_path/f'revision_{scope}_{side}_01'
            root.mkdir()
            (root/'journal.jsonl').write_text(json.dumps(dict(status='SUCCESS',sha256='b'*64)))
    sha = m.run(out,read,{})
    log = list(map(json.loads,(out/'journal.jsonl').read_text().splitlines()))
    assert sha==hashlib.sha256((out/'result.json').read_bytes()).hexdigest()==log[-1]['sha256']
    assert len(log[-1]['inputs'])==4 and log[-1]['status']=='SUCCESS'
    with pytest.raises(FileExistsError):
        m.run(out,read,{})


@pytest.mark.parametrize('kind,status',[(KeyboardInterrupt,'INTERRUPTED'),(ValueError,'ERROR')])
def test_failure(tmp_path,kind,status):
    def fail():
        raise kind()
    with pytest.raises(kind):
        m.run(tmp_path/'new',fail,{})
    log = list(map(json.loads,(tmp_path/'new/journal.jsonl').read_text().splitlines()))
    assert [r['status'] for r in log]==['START',status]
