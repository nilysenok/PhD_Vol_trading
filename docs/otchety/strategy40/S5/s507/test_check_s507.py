"""Only fabricated receipts, redirected files and in-memory shims."""
from types import SimpleNamespace
import pytest

from s507 import external,check,publication
from s507.storage import digest,packed,parse_entry,checked_bytes


def method():
    def roles(log,n):
        for i in range(n):
            log('ROLE',role=('author','independent')[i%2],signature=('tuple',i))
    def audit(*args):
        if len(args)==1:
            roles(args[0],6)
            return dict(unique_ids=156,files=2088,readings=7998,permissions=6*31042*12)
        pin,log=args
        assert pin==publication.PLACEMENT
        roles(log,2)
    return SimpleNamespace(estimate=lambda fn:roles(fn,2),audit=audit)


def manuscript(idx):
    label,time=('status','at') if idx==0 else ('event','utc')
    rows=[]
    def record(event,**fields):
        rows.append(dict({label:event,time:'2026-01-02T03:04:05.123456+00:00'},calls=0,**fields))
    record('START',**external.headers()[idx])
    if idx==0:
        record('SUCCESS',**method().audit(record))
    else:
        method().estimate(record)
        record('PASS',verified=1152//idx)
    return rows


def encode(rows):
    return b''.join(map(packed,rows))


@pytest.mark.parametrize('i',range(3))
def test_reference(i):
    rows=manuscript(i)
    result=external.replay(i,method(),encode(rows))
    assert result['name']==external.ORDER[i] and result['roles']==(6,2,2)[i]
    rows[0]['at' if i==0 else 'utc']='2026-01-02T03:04:06+00:00'
    assert external.replay(i,method(),encode(rows))==result


@pytest.mark.parametrize('idx',range(3))
@pytest.mark.parametrize('issue',('pin','normalized','role','dropped','order','tail','flag','calls','time','unknown'))
def test_external_corruption(idx,issue):
    rows=manuscript(idx)
    if issue=='pin':
        rows[0]['inputs']=['X']
    if issue=='normalized':
        rows[1]['signature']=('tuple',0.)
    if issue=='role':
        rows[2]['role']='author'
    if issue=='dropped':
        del rows[-1]
    if issue=='order':
        rows[1],rows[2]=rows[2],rows[1]
    if issue=='tail':
        rows.append(dict(rows[-1]))
    if issue=='calls':
        rows[1]['calls']=1
    if issue=='flag':
        rows[1]['calls']=False
    if issue=='time':
        rows[1]['at' if idx==0 else 'utc']='2026-01-02T03:04:05'
    if issue=='unknown':
        rows[1]['extra']='x'
    with pytest.raises(ValueError):
        external.replay(idx,method(),encode(rows))


@pytest.mark.parametrize('file',list(external.PINS))
def test_authentication(monkeypatch,file,tmp_path):
    pins={}
    for name in external.PINS:
        b=name.encode()
        pins[name]=digest(b)
        (tmp_path/name).write_bytes(b)
    monkeypatch.setattr(external,'ROOT',tmp_path)
    monkeypatch.setattr(external,'PINS',pins)
    assert list(external.authenticated())==list(external.ORDER)
    (tmp_path/file).write_bytes(b'changed')
    with pytest.raises(ValueError,match='external SHA'):
        external.authenticated()


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    folder=tmp_path.resolve()
    monkeypatch.setattr(check,'FOLDER',folder)
    monkeypatch.setattr(check,'TEMP',folder)
    log=folder/'check02.jsonl'
    def read():
        return list(map(parse_entry,checked_bytes(log).splitlines()))
    def current():
        assert read()[0]['status']=='START'
        return {'inputs':'fabricated'}
    def fake(*args,**kwargs):
        assert [x['status'] for x in read()]==['START','BOUND']
        return SimpleNamespace(stdout='1 passed in 0.1s',returncode=0)
    def witness():
        assert read()[2]['status']=='TEST'
        yield 'CONTROL',{'ok':True}
        yield 'PLACEMENT',{'samples':6}
        for name in check.PINS:
            yield 'PAIR',{'name':name}
    monkeypatch.setattr(check,'current',current)
    monkeypatch.setattr(check.subprocess,'run',fake)
    monkeypatch.setattr(check,'witness',witness)
    return log,read


def test_order(isolated):
    log,read=isolated
    check.run('02')
    assert check.verify(log)=={'inputs':'fabricated'}
    assert len(read())==9 and read()[-1]['status']=='PASS'
    with pytest.raises(ValueError,match='scope reused'):
        check.run('02')


@pytest.mark.parametrize('index',range(9))
def test_changed_receipt(isolated,index):
    log,read=isolated
    check.run('02')
    rows=read()
    key=['expected','sources','digest','item','item','item','item','item','all_ids'][index]
    rows[index][key]='wrong'
    log.write_bytes(encode(rows))
    with pytest.raises(ValueError):
        check.verify(log)


@pytest.mark.parametrize('stop',[KeyboardInterrupt,ValueError])
def test_preflight_stop(isolated,monkeypatch,stop):
    log,read=isolated
    def fail():
        assert read()[0]['status']=='START'
        raise stop('fake')
    monkeypatch.setattr(check,'current',fail)
    with pytest.raises(stop):
        check.run('02')
    assert [r['status'] for r in read()]==['START','INTERRUPTED' if stop==KeyboardInterrupt else 'ERROR']
    with pytest.raises(ValueError,match='scope reused'):
        check.run('02')


def mock_estimate(role,bad,monkeypatch):
    # Explicitly avoid the older technical proof used by storage.forecast.
    api=publication
    idx=api.ROLES.index(role)
    items=[dict(name='Q',kind='k'+str(i),charge=500,size=100,rows=i) for i in range(288)]
    monkeypatch.setattr(api,'limit',lambda name,kind:int(kind[1:]))
    monkeypatch.setattr(api,'forecast',lambda role:{('Q','k'+str(i)):0 for i in range(288)})
    f=12*api.GIB
    tr=[[1,'INITIAL',f,0,0,0,0,0,0,0,'OBSERVE'],[2,'CHECK',f-5,5,5,1,0,0,0,0,'PASS']]
    def phase(names):
        return [dict(event=n,calls=0) for n in names.split()]
    plan=phase('START SCHEMA MEASURED SCHEMA MEASURED FITS')
    used=phase('START ROLE_START ROLE_END ROLE_START ROLE_END SUCCESS')
    for records in (plan,used):
        records[0].update(method=api.BIND,sources=api.SOURCES,limit=api.GIB)
    plan[0].update(service=112,safety=88)
    used[0].update(act=api.DECISION,reserve=api.RESERVED,pin='dummy')
    plan[2+2*idx].update(role=role,items=items,charge=144200)
    record=used[2+2*idx]
    record.update(role=role,count=288,charged=5,estimate=1,measured=5,
                  fields=api.FIELDS,readings=tr,meter_sha=digest(packed(tr)))
    if bad=='count':
        record['count']=287
    if bad=='extra':
        plan.insert(-1,dict(event='MEASURED',calls=0))
    if bad=='charge':
        items[1]['charge']+=1
    if bad=='rows':
        items[1]['rows']+=1
    if bad=='meter':
        tr[-1][4]=0
    if bad=='mode':
        plan[0]['sources']={}
    if bad=='role':
        record['role']='other'
    if bad=='calls':
        used[-1]['calls']=1
    if bad=='duplicate':
        items[-1]=items[-2]
    used[0]['pin']=digest(encode(plan))
    if bad=='link':
        used[0]['pin']='old'
    data={api.FOLDER/'estimate01.jsonl':encode(plan),api.FOLDER/'place01.jsonl':encode(used)}
    monkeypatch.setattr(api,'PLAN',digest(encode(plan)))
    monkeypatch.setattr(api,'PLACEMENT',digest(encode(used)))
    monkeypatch.setattr(api,'checked_bytes',data.__getitem__)


@pytest.mark.parametrize('role',publication.ROLES)
@pytest.mark.parametrize('bad',[None,'count','extra','charge','rows','meter','mode','role','calls','duplicate','link'])
def test_projected(role,bad,monkeypatch):
    mock_estimate(role,bad,monkeypatch)
    if bad is None:
        assert sum(publication.projected(role).values())==144000
    else:
        with pytest.raises(ValueError):
            publication.projected(role)
