"""No market data, fixtures or real journals are read by these tests."""
from copy import deepcopy
import json
from pathlib import Path
import pandas as pd
import pytest
from strict07 import bound as b


def packet():
    return dict(round='S507',mode='R',attempt='01',audit='01',approval='GO',calls=0,
                proof=b.PIN,witness=deepcopy(b.WITNESS),pair='a'*64,pair_grant='b'*64,
                runs=dict(author='c'*64,independent='d'*64),count='e'*64,
                grants=dict(author='f'*64,independent='0'*64),method='1'*64,test='2'*64)


def counter(d):
    records=[dict(strategy='S5',role=r,proof=b.PIN,files=348,grant=d['grants'][r],
                  receipt=d['runs'][r],registry='a'*64,lifecycle='b'*64,run=str(i)*32,
                  ids=[f'{26*i+j:032x}' for j in range(26)]) for i,r in enumerate(b.ROLES)]
    return dict(event='PASS',previous=b.STAMP,N=21082,current=dict(S5=9795,S6=11287),publications=records)


def test_packet():
    d=packet()
    assert b.grant(b.packed(d),d['method'])==d
    records,n=b.counts(b.packed(counter(d)),d)
    assert n==21082 and list(records)==list(b.ROLES)


@pytest.mark.parametrize('bad',[dict(round='S505'),dict(calls=1),dict(calls=False),dict(audit='02'),
                        dict(approval='STOP'),dict(attempt='02'),dict(mode='matrix'),dict(extra=1),
                        dict(method='7'*64),dict(proof='4'*64),dict(pair='.'*64),dict(pair_grant=''),
                        dict(count='0'*63),dict(test='x'*64),dict(runs={}),
                        dict(grants=dict(author='1'*64,independent='1'*64))])
def test_bad_request(bad):
    with pytest.raises(ValueError):
        b.grant(b.packed(dict(packet(),**bad)),'1'*64)


@pytest.mark.parametrize('key',['cash','matrix','positive','version'])
def test_bad_artifact(key):
    d=packet()
    d['witness'][key]='3'*64 if key!='version' else dict(b.VERSION,matrix='02')
    with pytest.raises(ValueError,match='authorization'):
        b.grant(b.packed(d),d['method'])


@pytest.mark.parametrize('key',['previous','event','N','S5','S6','ids','run','files','proof','grant','receipt'])
def test_count_changes(key):
    d=packet()
    count=counter(d)
    if key in count:
        count[key]=21082. if key=='N' else 'unknown'
    elif key in count['current']:
        count['current'][key]+=1
    else:
        a,c=count['publications']
        c[key]=a[key] if key in ('ids','run','grant','receipt') else '0'*64
    with pytest.raises(ValueError):
        b.counts(b.packed(count),d)


@pytest.mark.parametrize('bad',['grant','order','status','proof','call','books','hashes','max',None])
def test_pair(bad):
    d=packet()
    a=dict(status='START',proof=b.PIN,pair=d['pair_grant'],grants=list(d['grants'].values()),calls=0)
    books=dict.fromkeys(b.NAMES[1:])
    roles={r:list(range(17)) for r in b.ROLES}
    c=dict(status='SUCCESS',result=dict(books=books,roles=roles,maximum=0.),calls=0)
    if bad=='grant':
        a['pair']=d['pair']
    elif bad=='order':
        a['grants'].reverse()
    elif bad=='status':
        c['status']='ERROR'
    elif bad=='proof':
        a['proof']='1'*64
    elif bad=='call':
        c['calls']=1
    elif bad=='books':
        books.pop('B')
    elif bad=='hashes':
        roles[b.ROLES[0]].pop()
    elif bad=='max':
        c['result']['maximum']=2.01e-12
    raw=b.packed(a)+b.packed(c)
    if not bad:
        b.paired(raw,d)
    else:
        with pytest.raises(ValueError):
            b.paired(raw,d)


@pytest.mark.parametrize('bad',['cash','matrix','positive'])
def test_wrong_sha_before_decode(monkeypatch,bad):
    monkeypatch.setattr(b.runner,'journal',lambda *args:(Path('mock'),None))
    monkeypatch.setattr(b,'checked_bytes',lambda p:b'changed')
    monkeypatch.setattr(b.export,'study',lambda mode:pytest.fail('early study'))
    with pytest.raises(ValueError,match='wrong SHA'):
        b.witness(bad,True)


def test_wrong_scope():
    for name in ('R','matrix_01','positive_02'):
        with pytest.raises(ValueError,match='artificial only'):
            b.witness(name,False)
    with pytest.raises(ValueError,match='separate approval'):
        b.run('cash','01','a'*64)


def synthetic():
    keys='sign fresh exact agreement status contrasts contrast prefix within'.split()
    raw=[dict.fromkeys(keys, None) for _ in range(80)]
    support=pd.DataFrame([dict(row,book=str(i),part='R1',means=None,evidence='9'*64,weight=0)
                          for i,row in enumerate(raw)])
    shapes=pd.DataFrame([dict(book=str(i),part='R1',stage='weighted',side=j,net=None,mass=0,
                      nominal_money=None,nominal_rf=None,nominal_x=None)
                         for i in range(80) for j in (0,1)])
    return dict(support=support,shapes=shapes,complete=support.copy(),exclusions=pd.concat([support]*21,ignore_index=True)[:1640])


def test_raw_vs_notional():
    data=synthetic()
    assert b.assessment(data)['sides']==0
    fields=dict(contrast=0.,sign=0,fresh=0,exact=0,agreement=True,weight=1,
                means=json.dumps([['-1/1000']*3]*2),prefix='["0","0"]',within='["0","0"]',
                contrasts=json.dumps([dict(signs=[0]*3,ratios=[['0','1']]*3,agreement=True)]))
    for k,v in fields.items():
        data['support'].loc[0,k]=v
    y=data['shapes']
    y.loc[:1,'mass']=1
    y.loc[:1,'net']=-b.WEIGHT/1000
    y.loc[:1,'nominal_money']='-1/1000'
    y.loc[:1,'nominal_rf']='1/2000'
    y.loc[:1,'nominal_x']='-3/2000'
    assert b.assessment(data)['sides']==2
    for side in (0,1):
        y.loc[side,'net']=-.001
        with pytest.raises(ValueError,match='notional'):
            b.assessment(data)
        y.loc[side,'net']=-b.WEIGHT/1000


def test_artificial_zero_rejected():
    data=synthetic()
    data['exclusions'].loc[110,'contrast']=0.
    with pytest.raises(ValueError,match='fabricated zero'):
        b.assessment(data)


def test_dispatch_stops_early(tmp_path,monkeypatch):
    log=tmp_path/'fixtures01.jsonl'
    monkeypatch.setattr(b,'TEST',log)
    monkeypatch.setattr(b,'code',lambda:{})
    def fail(_):
        assert json.loads(log.read_bytes())['event']=='START'
        raise ValueError('bad CHECK')
    monkeypatch.setattr(b,'check_method',fail)
    monkeypatch.setattr(b,'witness',lambda *args:pytest.fail('read before grant'))
    with pytest.raises(ValueError,match='bad CHECK'):
        b.fixtures()
    assert [json.loads(r)['event'] for r in log.read_bytes().splitlines()]==['START','ERROR']
    with pytest.raises(ValueError,match='reuse'):
        b.fixtures()


def test_changed_helper(monkeypatch):
    monkeypatch.setattr(b.source,'code',lambda:{'study07/paths.py':'f'*64})
    monkeypatch.setattr(b.export,'code',lambda:{})
    with pytest.raises(ValueError,match='changed study'):
        b.code()


@pytest.mark.parametrize('bad',['prior','version','method','pair','calls','ids','signature',None])
def test_stopped_check(monkeypatch,bad):
    sources={'prior_check':{'stop':b.check.recovery.STOP}}
    rows=[dict(status='START',expected=b.check.expected(),version='02'),
          dict(status='BOUND',sources=sources),
          *[dict(status=k) for k in ('TEST','CONTROL','PLACEMENT')],
          *[dict(status='PAIR',item=dict(name=k,journal=v)) for k,v in b.SYNTH.items()],
          dict(status='PASS',all_ids=156,original_calls=156,source_sha=b.digest(b.packed(sources)))]
    for row in rows:
        row['calls_R']=0
    if bad=='prior':
        sources['prior_check']['stop']='x'*64
        rows[-1]['source_sha']=b.digest(b.packed(sources))
    if bad=='version':
        rows[0]['version']='01'
    if bad=='method':
        rows[0]['expected']={}
    if bad=='pair':
        rows[6]['item']['journal']='f'*64
    if bad=='calls':
        rows[4]['calls_R']=1
    if bad=='ids':
        rows[-1]['original_calls']=155
    if bad=='signature':
        rows[-1]['source_sha']='1'*64
    monkeypatch.setattr(b.check,'current',lambda:sources)
    monkeypatch.setattr(b,'pinned',lambda *args:b''.join(map(b.packed,rows)))
    monkeypatch.setattr(b,'code',lambda:{})
    if bad:
        with pytest.raises(ValueError):
            b.check_method({})
    else:
        b.check_method({})


@pytest.mark.parametrize('bad',['sign','exact','fresh','agreement','status','contrasts','means','prefix','within'])
@pytest.mark.parametrize('table',['support','complete','exclusions'])
def test_exact_check_independent_of_float_tolerance(monkeypatch,bad,table):
    samples={r:synthetic() for r in b.ROLES}
    samples['independent'][table].loc[0,bad]=1
    monkeypatch.setattr(b.runner,'graph',lambda _:[])
    monkeypatch.setattr(b.runner,'compare',lambda *args:{})
    monkeypatch.setattr(b,'assessment',lambda _:{'signs':{},'chain':'1','sides':0})
    with pytest.raises(ValueError,match='different decisions'):
        b.strict(samples,None)
