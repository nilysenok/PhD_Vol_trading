"""Forged counters, synthetic year vectors and fake compressed archives only."""
from copy import deepcopy
from decimal import Decimal as D
import gzip
import json
import pytest

from audit07 import public as p


def masks(n,positive=False):
    data={'maxT':[],'adjustment':[],'slices':[],'stage':[{'decision':'REJECT'}]}
    for k in (*p.a.FAMILY,*p.a.FAMILY.values()):
        u=D('.001') if positive and k in p.a.FAMILY else D(0)
        for group,label,length in [('total','R',7),('part','R1',4),('part','R2',3),
                                   *(('year',str(y),1) for y in range(2015,2022))]:
            data['slices'].append(dict(book=k,group=group,label=label,net=length*u,dates=length*10))
    for k in p.a.FAMILY:
        for size in (16,128):
            v=1 if positive else size
            observed=D('.0001') if positive else D(0)
            a=dict(book=k,masks=size,n=v,nmax=v,holm=min(D(1),3*D(v)/size),observed=observed)
            data['maxT'].append(dict(a,attempts=n,guard=D(1) if n else None))
            data['adjustment'].append(dict(a,N=n,search=D(1) if n else None,binary=19 if n else None,
                                            raw=D(v)/size,maxT=D(v)/size))
    return data


@pytest.mark.parametrize('pos',[True,False])
@pytest.mark.parametrize('n',[p.N,None])
def test_exact_masks(pos,n,monkeypatch):
    x=masks(n,pos)
    started=deepcopy(x)
    audit=[]
    def checker(copy,mode):
        assert len(audit)==1 and audit[0][2]==[10]*7
        assert (audit[0][0]==audit[0][1])==(n is None)
        assert copy['stage'] is x['stage']
        p.audit_masks(copy,None)
        return {'signs':0}
    monkeypatch.setattr(p.a,'compare',checker)
    result=p.audit(x,n,'R' if n else 'cash',lambda *v:audit.append(v))
    assert started==x and result['sha']==p.fingerprint(x)


@pytest.mark.parametrize('name,key,bad',[
    ('adjustment','n',2),('adjustment','nmax',128),('adjustment','binary',18),
    ('adjustment','N',p.N-26),('adjustment','binary',D(19)),('adjustment','binary',20),
    ('adjustment','search',D('.75')),('maxT','attempts',None),('maxT','guard',D(0)),
    ('adjustment','raw',0),('adjustment','maxT',0),('maxT','nmax',0),
    ('maxT','observed',D('-.0001')),('maxT','n',True),('maxT','masks',128),
    ('slices','net',D(1)),('slices','dates',69),('slices','dates',D(68))])
def test_before_copy(name,key,bad,monkeypatch):
    x=masks(p.N,True)
    x[name][0][key]=bad
    monkeypatch.setattr(p.a,'compare',lambda *v:pytest.fail('reached comparison'))
    with pytest.raises((AssertionError,KeyError)):
        p.audit(x,p.N,'R',lambda *v:pytest.fail('marked before validation'))


@pytest.mark.parametrize('name,key,value',[('maxT','attempts',p.N),('adjustment','N',p.N),
    ('maxT','guard',D(1)),('adjustment','search',D(1)),('adjustment','binary',19),
    ('adjustment','n',True),('maxT','nmax',2),('maxT','observed',D('.00010')),
    ('stage','decision','POSITIVE'),('slices','net',D(-1)),('stage','new',None)])
def test_mutation_after_check(name,key,value,monkeypatch):
    def damage(t,mode):
        t[name][0][key]=value
    monkeypatch.setattr(p.a,'compare',damage)
    with pytest.raises(AssertionError):
        p.audit(masks(p.N,True),p.N,'R',lambda *v:None)


@pytest.mark.parametrize('field',['n','nmax','holm','observed','dates'])
def test_double_change(field):
    t=masks(p.N,True)
    if field=='dates':
        for row in t['slices']:
            row['dates']*=2
    else:
        for name in p.MASKS:
            t[name][0][field]=2
        t['adjustment'][0].update(raw=D(t['adjustment'][0]['n'])/16,maxT=D(t['adjustment'][0]['nmax'])/16)
    with pytest.raises(AssertionError):
        p.audit_masks(t,p.N)


@pytest.mark.parametrize('wrong',[True,p.N-1,p.N+1,0,D(p.N)])
def test_wrong_n(wrong):
    with pytest.raises(AssertionError):
        p.audit_masks(masks(wrong),wrong)


def serial(d):
    return json.dumps(d,sort_keys=True,separators=(',',':')).encode()+b'\n'


def documents(monkeypatch):
    method={'study':p.STUDY,'witness':p.TEST,'publications':p.FIX,'analyses':p.INPUT,'report':{'fake':True}}
    monkeypatch.setattr(p,'METHOD',p.pin(method['report']))
    monkeypatch.setattr(p,'ISSUE',p.pin(method))
    rows=[dict(role=role,ids=[f'{i*26+j:032x}' for j in range(26)],run=str(i),strategy='S5',files=348,
               proof=p.PROOF,grant=str(2*i+1)*64,receipt=str(2*i+2)*64)
               for i,role in enumerate(('author','independent'))]
    count=dict(event='PASS',previous=p.COUNT,N=p.N,current=dict(S5=9795,S6=11287),publications=rows)
    act=dict(count=p.pin(count),method=p.STUDY,test=p.TEST,round='S507',mode='R',attempt='01',audit='01',
          approval='GO',calls=0,proof=p.PROOF,witness=dict(version=dict.fromkeys(p.INPUT,'01'),**p.INPUT),
          runs={r['role']:r['receipt'] for r in rows},grants={r['role']:r['grant'] for r in rows})
    scope=dict(mode='R',trial='01',round='S507',N=p.N,decision='GO',calls=0,grant=p.pin(act),
               count=p.pin(count),audit='b'*64,method=p.ISSUE,test='c'*64)
    return scope,count,act,method


@pytest.mark.parametrize('i,key,value',[(0,'N',21056),(0,'trial','02'),(0,'decision','STOP'),
    (0,'mode','matrix'),(0,'round','S506'),(0,'calls',True),(0,'method','e'*64),(0,'count','0'*64),
    (0,'grant',''),(0,'audit',None),(0,'test','g'*64),(1,'current',dict(S5=9794,S6=11288)),
    (1,'previous','0'*64),(1,'event','STOP'),(1,'N',21056),(2,'proof','d'*64),
    (2,'test','e'*64),(2,'approval','STOP'),(2,'witness',{}),(2,'method','a'*64),
    (3,'analyses',{}),(3,'report',{}),(3,'study','0'*64)])
def test_service_fields(i,key,value,monkeypatch):
    d=documents(monkeypatch)
    assert p.approval(*d)==p.N
    d[i][key]=value
    with pytest.raises(AssertionError):
        p.approval(*d)


@pytest.mark.parametrize('k',['ids','run','proof','receipt','grant','files','strategy'])
def test_role_ids(k,monkeypatch):
    d=documents(monkeypatch)
    a,b=d[1]['publications']
    b[k]=0 if k in ('files','proof','strategy') else a[k]
    with pytest.raises(AssertionError):
        p.approval(*d)


def fake_files(tmp_path,monkeypatch):
    home=tmp_path.resolve()/'S5'
    export=home/'report07'
    root=export/'published507_R_01'
    root.mkdir(parents=True)
    (home/'study07').mkdir()
    monkeypatch.setattr(p,'S5',home)
    monkeypatch.setattr(p,'HOME',export)
    s,c,a,m=documents(monkeypatch)
    (home.parent/'S507_COUNT_01.json').write_bytes(serial(c))
    (home/'study07/act01.json').write_bytes(serial(a))
    (export/'release01.json').write_bytes(serial(s))
    start=dict(event='START',calls=0,release=p.pin(s),scope=s,code=m,cap=16*p.B,reserve=10*1024*p.B)
    files={}
    used=65536
    for k in p.KEYS:
        plain=b'{"columns":["x"],"rows":1}\n[[1]]\n'
        blob=gzip.compress(plain,mtime=0)
        path=root/(k+'.jsonl.gz')
        path.write_bytes(blob)
        files[k]=dict(bytes=len(blob),sha=p.digest(blob),plain_bytes=len(plain),plain_sha=p.digest(plain),rows=1)
        used+=max(path.stat().st_blocks*512,len(blob))+4096
    end=dict(event='SUCCESS',calls=0,total=used+5000000,charged=used,used=used,graph='AGREE',
             edge_changes=0,coordinates=0,files=files)
    return root,start,end


@pytest.mark.parametrize('key',['','extra','missing','body','count','receipt','signature','reserve',
    'coordinates','edge_changes','graph','charged','total','raw','size','plain_bytes','status'])
def test_approval_and_unpack(tmp_path,monkeypatch,key):
    root,first,end=fake_files(tmp_path,monkeypatch)
    pth=root/'support.jsonl.gz'
    log=root.with_suffix('.jsonl')
    if key=='extra':
        (root/'new').write_bytes(b'extra')
    elif key=='missing':
        end['files'].pop('support')
    elif key=='body':
        (root/'windows.jsonl.gz').write_bytes(b'changed')
        monkeypatch.setattr(p,'unpack',lambda *v:pytest.fail('unpacked early'))
    elif key=='count':
        (root.parents[2]/'S507_COUNT_01.json').write_bytes(b'changed')
    elif key=='receipt':
        first['release']='1'*64
    elif key=='reserve':
        first['reserve']-=1
    elif key=='status':
        end['event']='ERROR'
    elif key in ('coordinates','edge_changes','graph','charged','total'):
        end[key]=-1
    elif key=='raw':
        end['files']['support']['plain_sha']='3'*64
    elif key=='plain_bytes':
        end['files']['support'][key]-=1
    elif key=='size':
        end['files']['support']['bytes']=pth.stat().st_size+1
    data=serial(first)+serial(end)
    log.write_bytes(data)
    sha='0'*64 if key=='signature' else p.digest(data)
    if not key:
        t,n=p.public(sha)
        assert n==p.N and len(t)==44 and all(v==[{'x':1}] for v in t.values())
    else:
        with pytest.raises(AssertionError):
            p.public(sha)


def stub(monkeypatch,tmp_path):
    root=tmp_path.resolve()
    monkeypatch.setattr(p,'HERE',root)
    monkeypatch.setattr(p,'TEMP',root)
    codes={'tests':'fake'}
    monkeypatch.setattr(p,'sources',lambda:codes)
    return codes


@pytest.mark.parametrize('bad',['','fields','missing','prior','changed','calls','hash'])
def test_fixtures_then_review(tmp_path,monkeypatch,bad):
    codes=stub(monkeypatch,tmp_path)
    modules={'audit07/tests.py':'0'*64}
    monkeypatch.setattr(p,'CHECKER',p.pin(modules))
    data=[dict(event='START',calls=0,publications=p.FIX,studies=p.INPUT,release=p.METHOD,
               method=p.CHECKER,modules=modules)]
    data.extend(dict(event='PAIR',mode=k,calls=0,tables=44) for k in p.FIX)
    data.append(dict(event='SUCCESS',calls=0,files=132,total=10264576,used=1695744))
    body=b''.join(map(serial,data))
    monkeypatch.setattr(p,'PREVIOUS',p.digest(body))
    (p.HERE/'synthetic01.jsonl').write_bytes(body)
    journal=p.HERE/'public_fixtures_01.jsonl'
    def acquire(mode,sha,prior):
        ready=[json.loads(line) for line in journal.read_bytes().splitlines()]
        assert ready[0]['event']=='START' and ready[0]['inputs'][mode]==sha
        assert prior==list(p.FIX).index(mode)*500000
        return masks(None),prior+500000 if mode!='matrix' else 1695744
    monkeypatch.setattr(p.a,'load',acquire)
    monkeypatch.setattr(p.a,'compare',lambda t,mode:dict(tables=44))
    p.run('fixtures','01',p.PREVIOUS)
    raw=journal.read_bytes()
    with pytest.raises(FileExistsError):
        p.run('fixtures','01',p.PREVIOUS)
    assert journal.read_bytes()==raw
    x=list(map(json.loads,raw.splitlines()))
    if bad=='missing':
        x.pop(4)
    elif bad=='prior':
        x[0]['pin']='0'*64
    elif bad=='changed':
        x[4]['original']['maxT']='0'*64
    elif bad=='calls':
        x[3]['calls']=1
    elif bad=='fields':
        x[5]['fields']['adjustment'].append('n')
    raw=b''.join(map(serial,x))
    journal.write_bytes(raw)
    if bad:
        with pytest.raises(AssertionError):
            p.validate_test('9'*64 if bad=='hash' else p.digest(raw),codes)
        return
    p.validate_test(p.digest(raw),codes)
    def issued(sha):
        head=json.loads((p.HERE/'review01.jsonl').read_bytes())
        assert head['event']=='START' and head['pin']==sha and head['test']==p.digest(raw)
        t=masks(p.N,True)
        t.update({f'stub{i}':[] for i in range(44-len(t))})
        return t,p.N
    monkeypatch.setattr(p,'public',issued)
    p.run('R','01','5'*64,p.digest(raw))
    result=list(map(json.loads,(p.HERE/'review01.jsonl').read_bytes().splitlines()))
    assert [r['event'] for r in result]==['START','MASKS','PAIR','SUCCESS']
    assert result[1]['N']==p.N and result[1]['original']!=result[1]['copy']
    assert all(r['calls']==0 for r in result) and result[-1]['files']==44


def test_bad_proof_stops(tmp_path,monkeypatch):
    stub(monkeypatch,tmp_path)
    monkeypatch.setattr(p,'public',lambda *v:pytest.fail('opened with wrong witness'))
    with pytest.raises(FileNotFoundError):
        p.run('R','01','d'*64,'e'*64)
    log=p.HERE/'review01.jsonl'
    assert [json.loads(v)['event'] for v in log.read_bytes().splitlines()]==['START','ERROR']


@pytest.mark.parametrize('args',[('R','02','a'*64,'1'*64),('R','01','1'*64),('matrix','01','d'*64),
                                 ('fixtures','01','f'*64),('fixtures','01',p.PREVIOUS,'d'*64)])
def test_bad_scope(args,tmp_path,monkeypatch):
    stub(monkeypatch,tmp_path)
    with pytest.raises(ValueError):
        p.run(*args)
    assert not list(tmp_path.iterdir())
