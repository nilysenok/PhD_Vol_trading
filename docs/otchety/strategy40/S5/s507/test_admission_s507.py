"""Fake metadata and empty payloads only. Redirect every path before constructing a grant."""
import pytest

from s507 import admission as api
from s507 import publication,check,storage
import wave05_run


def sample(role='author'):
    name = api.target(role,'01')
    data = dict(role=role,decision='GO',round='S507',attempt='01',proof_sha256='1'*64,
                queue_sha256='2'*64,counters=[9743+26*api.ORDER.index(role),11287],cutoff='2021-12-30',
                calls=0 if role=='pair' else 26,
                out='data/run/strategy40/S5/'+name+('.jsonl' if role=='pair' else ''))
    if role=='pair':
        return dict(data,runs={'author':'3'*64,'independent':'4'*64})
    return dict(data,author_run_sha256=None if role=='author' else '3'*64)


@pytest.mark.parametrize('role',api.ORDER)
def test_authorized_shapes(role):
    doc = sample(role)
    assert api.authorize(api.packed(doc),role,'01','1'*64,'2'*64)==doc


@pytest.mark.parametrize('key,value',[
    ('decision','NO'),('round','S501'),('role','independent'),('attempt','02'),
    ('proof_sha256','2'*64),('queue_sha256','3'*64),('calls',26.),('calls',25),
    ('out','elsewhere'),('cutoff','2021-12-31'),('counters',[9743,11288]),
    ('counters',[9742,11287]),('counters',[9743.,11287]),('extra','1')])
def test_bad_request(key,value):
    raw = dict(sample(),**{key:value})
    with pytest.raises(ValueError):
        api.authorize(api.packed(raw),'author','01','1'*64,'2'*64)


@pytest.mark.parametrize('role,bad',[
    ('author',{'author_run_sha256':'5'*64}),('independent',{'author_run_sha256':None}),
    ('independent',{'author_run_sha256':'bad'}),('independent',{'counters':[9743,11287]}),
    ('pair',{'author_run_sha256':None}),('pair',{'calls':False}),('pair',{'calls':26}),
    ('pair',{'runs':{'author':'3'*64,'independent':'3'*64}}),('pair',{'runs':{'author':'3'*64}}),
    ('pair',{'runs':{'author':'3'*64,'independent':'bad'}}),('pair',{'counters':[9769,11287]})])
def test_prior_identity(role,bad):
    with pytest.raises(ValueError):
        api.authorize(api.packed(dict(sample(role),**bad)),role,'01','1'*64,'2'*64)


@pytest.mark.parametrize('role',api.ORDER)
def test_missing_or_duplicate(role):
    raw = sample(role)
    with pytest.raises(ValueError,match='Duplicate'):
        api.authorize(b'{"calls":26,'+api.packed(raw)[1:],role,'01','1'*64,'2'*64)
    del raw['runs' if role=='pair' else 'author_run_sha256']
    with pytest.raises(ValueError):
        api.authorize(api.packed(raw),role,'01','1'*64,'2'*64)


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    root = tmp_path.resolve()
    folder = root/'s507'
    folder.mkdir()
    temp = root/'data/run/strategy40/S5'
    temp.mkdir(parents=True)
    for k,v in dict(CONTROL=root,HERE=root,PROJECT=root,TEMP=temp,DIAP=root/'no_market_path').items():
        monkeypatch.setattr(api,k,v)
    for mod in (publication,wave05_run):
        monkeypatch.setattr(mod,'TEMP',temp)
    # 26 fake book manifests, 288 inert addresses. No estimate or probe is opened.
    plan={(k,'dummy'+str(j)):100 for k in storage.NAMES for j in range(11+int(k in storage.NAMES[:2]))}
    assert len(plan)==288
    monkeypatch.setattr(publication,'projected',lambda role:plan.copy())
    monkeypatch.setattr(api,'STAMP',api.digest(b'counter'))
    (root/'S606_COUNT_01.json').write_bytes(b'counter')
    proof = folder/'check02.jsonl'
    proof.write_bytes(b'isolated')
    release = root/api.ACT
    release.write_bytes(b'fixture')
    monkeypatch.setattr(check,'verify',lambda q: 'frozen' if q==proof else None)
    monkeypatch.setattr(check,'current',lambda: 'frozen')
    monkeypatch.setattr(api,'dispatch',lambda *args:pytest.fail('attempted to open inputs'))
    monkeypatch.setattr(api,'inspect',lambda *args:pytest.fail('early inspection'))
    monkeypatch.setattr(api,'reference',lambda *args:pytest.fail('early reference'))
    monkeypatch.setattr(api.Grant,'evidence',lambda g:dict(grant=g.row,sha=g.sha,pins={'fake':1}))

    def issue(role='author',**changes):
        def read(k):
            return api.digest((temp/api.target(k,'01')/'run.jsonl').read_bytes())
        doc = dict(sample(role),proof_sha256=api.digest(proof.read_bytes()),
                   queue_sha256=api.digest(release.read_bytes()))
        if role=='independent':
            doc['author_run_sha256'] = read('author')
        elif role=='pair':
            doc['runs'] = {k:read(k) for k in api.ROLES}
        doc.update(changes)
        (root/(api.target(role,'01')+'.json')).write_bytes(api.packed(doc))
        return api.Grant(role,'01',proof)
    return issue


@pytest.mark.parametrize('source',('counter','agreement','proof','permission'))
def test_target_binding(isolated,source):
    with pytest.raises(FileNotFoundError):
        api.Grant('author','01',api.HERE/'s507/check02.jsonl')
    g = isolated()
    path = dict(counter=api.CONTROL/'S606_COUNT_01.json',agreement=api.CONTROL/api.ACT,
                proof=g.proof,permission=api.CONTROL/g.name)[source]
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='SHA mismatch'):
        api.run(g)
    assert not g.root.exists()


def test_not_alone(isolated):
    g = isolated()
    (api.TEMP/api.target('independent','01')).mkdir()
    with pytest.raises(ValueError,match='other role'):
        api.run(g)
    assert not g.root.exists()


def test_insufficient_space_before_boot(isolated,monkeypatch):
    g = isolated()
    monkeypatch.setattr(api.Budget,'available',lambda self:api.GIB)
    with pytest.raises(OSError):
        api.run(g)
    assert [r['status'] for r in journal(g.root/'run.jsonl')]==['START','ERROR']


def journal(path):
    return list(map(api.parse_entry,path.read_bytes().splitlines()))


@pytest.mark.parametrize('stop',('before','boot','changed','after','interrupt'))
def test_boundary(isolated,monkeypatch,stop):
    g = isolated()
    original = api.Grant.inputs
    def before(grant,session):
        if stop=='boot':
            session.boot.write_bytes(b'bad')
        if stop=='changed':
            (api.CONTROL/api.ACT).write_bytes(b'bad')
        return original(grant,session)
    monkeypatch.setattr(api.Grant,'inputs',before)
    def dummy(session,paths,proof,gate,log):
        assert all(api.DIAP in p.parents for p in paths) and not api.DIAP.exists()
        assert [x['status'] for x in journal(log)]==['START','BOOT']
        assert journal(session.boot)[0]['status']=='START'
        if stop=='before':
            raise ValueError('synthetic input error')
        assert stop in ('after','interrupt')
        session.inputs(dict(fake=True))
        def fail(name):
            if stop=='after':
                raise ValueError('synthetic interruption')
            raise KeyboardInterrupt()
        def announce(start,csv):
            api.emit(log,'CALL',role=session.role,start=start,csv=csv)
        session.attempt(api.BASE,fail,gate,announce)
    monkeypatch.setattr(api,'dispatch',dummy)
    with pytest.raises(KeyboardInterrupt if stop=='interrupt' else ValueError):
        api.run(g)
    events = journal(g.root/'run.jsonl')
    assert events[-1]['status']==('INTERRUPTED' if stop=='interrupt' else 'ERROR')
    h = journal(g.root/'author/selected/lifecycle.jsonl')
    starts = [r for r in h if r['status']=='START']
    assert [r['start'] for r in events if r['status']=='CALL']==starts
    assert len(starts)==int(stop in ('after','interrupt'))
    if starts:
        assert (g.root/'author/attempts.csv').read_bytes()==api.registry(starts,'R')
    with pytest.raises(ValueError,match='reuse'):
        api.run(g)


def mock_payloads(monkeypatch):
    def save_book(session,name,folder,tables):
        assert tables=={}
        session.b.mkdir(folder)
        for key in [k for k in session.due if k[0]==name]:
            del session.due[key]
            session.save((folder/(key[1]+'.parquet')).relative_to(session.root),b'fake')
        return {},None
    monkeypatch.setattr(api.Books,'save_book',save_book)
    def dummy(session,paths,proof,gate,log):
        assert all(api.DIAP in p.parents for p in paths) and not api.DIAP.exists()
        session.inputs({'fake':1})
        def announce(start,csv):
            api.emit(log,'CALL',role=session.role,start=start,csv=csv)
        for k in storage.NAMES:
            session.attempt(k,lambda name:({},dict.fromkeys(storage.SCORES,0),{}),gate,announce)
        session.finish()
    monkeypatch.setattr(api,'dispatch',dummy)


def test_separated_releases_and_receipts(isolated,monkeypatch):
    mock_payloads(monkeypatch)
    g = isolated()
    api.run(g)
    a = api.receipt(g)
    with pytest.raises(FileNotFoundError):
        api.pair('01',g.proof)
    with pytest.raises(ValueError,match='SHA mismatch'):
        isolated('independent',author_run_sha256='0'*64)
    twin = isolated('independent')
    api.run(twin)
    b = api.receipt(twin)
    assert {q['start']['attempt_id'] for q in a[2:28]}.isdisjoint(q['start']['attempt_id'] for q in b[2:28])
    with pytest.raises(FileNotFoundError):
        api.pair('01',g.proof)
    wrong = {'author':api.digest((twin.root/'run.jsonl').read_bytes()),
             'independent':api.digest((g.root/'run.jsonl').read_bytes())}
    with pytest.raises(ValueError,match='SHA mismatch'):
        isolated('pair',runs=wrong)
    p = isolated('pair')
    def inspect(root,mode,role,proof,events):
        assert journal(p.root)[0]['calls']==0
        return {api.BASE:None},dict(run_id=events[0]['start']['run_id'],inputs='synthetic')
    monkeypatch.setattr(api,'inspect',inspect)
    monkeypatch.setattr(api,'reference',lambda base,old,*args:old.is_relative_to(api.DIAP))
    monkeypatch.setattr(api,'saved',lambda *args:None)
    monkeypatch.setattr(api,'reconcile_books',lambda a,b,c:c)
    api.pair('01',g.proof)
    assert [r['status'] for r in journal(p.root)]==['START','SUCCESS']
    with pytest.raises(ValueError,match='prior comparison'):
        api.pair('01',g.proof)
    for j in (g,twin):
        f = j.root/'run.jsonl'
        data = f.read_bytes()
        f.write_bytes(data+b' ')
        with pytest.raises(ValueError,match='SHA mismatch'):
            p.gate()
        f.write_bytes(data)
    for k in ('csv','start'):
        rows = journal(g.root/'run.jsonl')
        rows[3][k] = rows[2][k]
        with pytest.raises(ValueError,match='call identity'):
            api.bookkeeping(g.root/g.role,g.role,g.evidence(),rows[2:28],rows[1]['run_id'])
    (g.root/'author/attempts.csv').write_bytes(b'bad')
    with pytest.raises(ValueError,match='publication'):
        api.receipt(g)


def test_only_pinned_pairs(monkeypatch,tmp_path):
    monkeypatch.setattr(check,"TEMP",tmp_path.resolve())
    for bad in ['R','../matrix','matrix_01','positive_02']:
        with pytest.raises(ValueError,match='fixture only'):
            check.fixture(bad)
    # Block access to any real publication, even in a negative test.
    attempted=[]
    monkeypatch.setattr(check,'checked_bytes',lambda path:attempted.append(path) or b'not signed')
    for mode in ('cash','positive','matrix'):
        with pytest.raises(ValueError,match='pair changed'):
            check.fixture(mode)
    assert attempted==[tmp_path.resolve()/('candidate507_'+tag)/'wave.jsonl'
                       for tag in ('cash_01','positive_01','matrix_01')]


@pytest.mark.parametrize('bad',[{'calls':24},{'role':'pair','runs':{}},
                                {'round':'S503'},{'counters':[9743,11288]}])
def test_predecessor_cannot_be_reused(bad):
    with pytest.raises(ValueError):
        api.authorize(api.packed(dict(sample(),**bad)),'author','01','1'*64,'2'*64)
