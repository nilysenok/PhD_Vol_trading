"""Artificial publications only."""
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import random
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_pareto_author as p


def test_conflicts():
    gen = random.Random(130)
    values = [[gen.randrange(3),gen.randrange(4),-gen.randrange(5),gen.randrange(6)] for i in range(330)]
    rows = {str(i):p.row(v,'S5',None) for i,v in enumerate(values)}
    n,m,front,hist,cond,counts = p.geometry(rows,list(rows))
    unique = set(map(tuple,values))
    assert n==330 and m==sum(hist)==len(unique)
    assert cond==[None,None,None,[5.,["152"]]]
    expected = []
    for key,(a,_,_,_) in rows.items():
        if not any(all(x>=y for x,y in zip(b,a)) and tuple(a)!=b for b in unique):
            expected.append(key)
    assert front==sorted(expected)
    for count,(i,j) in zip(counts,combinations(range(4),2)):
        ref = [0]*5
        for a,b in combinations(unique,2):
            x,y = a[i]-b[i],a[j]-b[j]
            ref[0 if x*y>0 else 1 if x*y<0 else 2 if y else 3 if x else 4] += 1
        assert count==ref


def test_large():
    rows = {str(i):p.row([i,i,-1.,60.],'S5',None) for i in range(1122)}
    n,m,front,_,cond,_ = p.geometry(rows,list(rows))
    assert n==m==1122 and front==['1121']
    assert cond[0]==[1121.,['1121']]


def test_empty():
    assert p.geometry({},[])==[0,0,[],[0]*16,[None]*4,[[0]*5]*6]


def test_ties():
    rows = {str(i):p.row(p.GOAL['S5'],'S5',None) for i in (0,1)}
    assert p.geometry(rows,list(rows))[:4]==[2,1,['0','1'],[0]*15+[1]]
    assert rows['0'][2]=='1111'


def test_primary():
    v = p.Review(None)
    for j in range(3):
        v.rows[str(j)] = p.row([j]*4,'S5',None)
        v.centres[str(j)] = 109 if j==2 else 104,'S5',True,j==0,False
    v.modern()
    for name,i in [('primary',0),('all',1),('diagnostic',2)]:
        assert p.geometry(v.rows,v.groups['full/S5/'+name+'/109'])[2]==[str(i)]


def record():
    metrics = dict(zip(p.Y,[1.5,2.,-3.,58.]))
    metrics.update(years={str(y):0. for y in range(2015,2022)},ekspoziciya_pct=1.,mera=1.,without_best5=.7)
    margins = dict(sharpe=0.,drawdown=0.,measure=0.,years=0.,without_best5=0.)
    return dict(metrics=metrics,control=deepcopy(metrics),margin=margins,passed={k:k!='years' for k in margins})


def test_margins():
    z = record()
    assert p.publication(z,'S5',None,1)[1:]==(True,False)
    with pytest.raises(ValueError,match='entries'):
        p.publication(z,'S5',None,0)
    z['passed']['years'] = True
    with pytest.raises(ValueError,match='years'):
        p.publication(z,'S5',None,1)
    z = record()
    z['control']['mera'] = 1.1
    with pytest.raises(ValueError,match='measure'):
        p.publication(z,'S5',None,1)


def test_centres(tmp_path):
    reader = p.Review(tmp_path)
    index = dict(json={})
    def save(name,obj):
        path = tmp_path/p.D/name
        path.parent.mkdir(parents=True,exist_ok=True)
        b = json.dumps(obj).encode()
        path.write_bytes(b)
        index['json'][name] = [p.sha(b)]
    def fake(k):
        z = record()
        if k.startswith('S6'):
            z['metrics']['without_best5'] = 1.
        return z
    save('state/retro_detail.json',{f'C{n}:{key}':dict(fake(key),daily={'entries':1})
                                   for n in p.EARLY for key in p.names(n)})
    for n in p.LATE:
        save(f'state/analiz{n}_author_01/analysis.json',dict(details={k:dict(gate=fake(k)) for k in p.names(n)},
             gate={k:dict(primary=fake(k)['passed']) for k in p.names(n)}))
    reader.centres_read(index)
    assert len(reader.rows)==141


def test_registry(tmp_path,monkeypatch):
    folder = tmp_path/p.D/'cel'
    folder.mkdir(parents=True)
    head = p.EXTRA+['R_'+k for k in p.Y]
    b = (','.join(head)+'\n1,S5,2,x,,abc,def,1500,0,1,1.3,1.8,-1.9,57.8\n').encode()
    (folder/'reestr.csv').write_bytes(b)
    monkeypatch.setattr(p,'REG',p.sha(b))
    reader = p.Review(tmp_path)
    reader.registry(dict(registry={'1/S5':[1,1]}))
    assert reader.groups=={'r/S5/abc/def/1500':['r/2']}


def test_attempts(tmp_path):
    folder = tmp_path/p.D/'cel'
    folder.mkdir(parents=True)
    file = 'prosmotry_c68_grid_S6.csv'
    b = (','.join(p.HEADER)+'\n\n1,forbidden,2.1,NaN,3,4,-3,62\nwrong,width\n').encode()
    (folder/file).write_bytes(b)
    index = dict(csv={file:[p.sha(b),2,1]},malformed={file:[[4,2]]})
    v = p.Review(tmp_path)
    v.attempts(index)
    assert v.groups['p/S6/68']==['p/'+file+'/3']
    assert next(iter(v.rows.values()))[3]==[None,3.]
    assert 'forbidden' not in json.dumps(v.rows)
    index['malformed'] = {}
    with pytest.raises(ValueError,match='counts'):
        p.Review(tmp_path).attempts(index)
    (folder/file).write_bytes(b+b'x')
    with pytest.raises(ValueError,match='SHA'):
        p.Review(tmp_path).attempts(index)


@pytest.mark.parametrize('bad',[False,True])
def test_neighbors(tmp_path,bad):
    folder = tmp_path/'data/run/diap_c117_pair_author_01'
    ledger = []
    for i in (-1,1):
        name = f'C117:S5-3:q{i}/10'
        fields = dict(attempt_id=str(i),name=name,run_id='r',strategy='S5',provenance_sha256='p')
        path = f'id_{name.encode().hex()}_{i}/manifest.json'
        f = folder/path
        f.parent.mkdir(parents=True)
        metrics = dict(record()['metrics'],R1=2.,R2=1.)
        b = json.dumps(dict(fields,views=dict(primary=dict(metrics=metrics)))).encode()
        f.write_bytes(b)
        ledger.extend([dict(fields,status='START'),dict(fields,status='SUCCESS',manifest=path,manifest_sha256=p.sha(b))])
    if bad:
        ledger.insert(0,ledger[0])
    payload = '\n'.join(map(json.dumps,ledger)).encode()
    (folder/'lifecycle.jsonl').write_bytes(payload)
    v = p.Review(tmp_path)
    if bad:
        with pytest.raises(ValueError,match='duplicate start'):
            v.neighbors(117,p.sha(payload))
    else:
        v.neighbors(117,p.sha(payload))
        assert len(v.rows)==2
