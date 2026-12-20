"""All filesystem probes point at temporary synthetic trees."""
import pandas as pd
import pytest
import candidate.admission as api
import candidate.storage as st
from candidate.livecheck import compatible


def sample(role='author'):
    return dict(decision='GO',round='S501',role=role,attempt='01',proof_sha256='1'*64,
                out='data/run/strategy40/S5/S501_'+role+'_01',calls=18,cutoff='2021-12-30',
                queue_sha256='2'*64,counters=[9463 if role=='author' else 9481,11091])


@pytest.mark.parametrize('role',['author','independent'])
def test_scope_and_budget(role):
    doc = sample(role)
    assert api.authorize(api.packed(doc),role,'01','1'*64,'2'*64)==doc
    plan = st.forecast(role)
    assert len(plan)==203 and sum(plan.values())+10*st.MIB<api.GIB


@pytest.mark.parametrize('key,bad',[
    ('decision','NO'),('round','C131'),('role','independent'),('attempt','02'),
    ('proof_sha256','2'*64),('queue_sha256','3'*64),('calls',18.),('calls',19),
    ('out','elsewhere'),('cutoff','2021-12-31'),('counters',[9463,11090]),
    ('counters',[9462,11091]),('counters',[9463.,11091]),('extra','1')])
def test_bad_request(key,bad):
    doc = sample()
    doc[key]=bad
    with pytest.raises(ValueError):
        api.authorize(api.packed(doc),'author','01','1'*64,'2'*64)


def test_duplicate_approval():
    raw = b'{"calls":18,'+api.packed(sample())[1:]
    with pytest.raises(ValueError,match='Duplicate'):
        api.authorize(raw,'author','01','1'*64,'2'*64)


def test_missing_replaced_and_forged_grants(monkeypatch,tmp_path):
    root = tmp_path.resolve()
    folder = root/'candidate'
    folder.mkdir()
    temp = root/'data/run/strategy40/S5'
    temp.mkdir(parents=True)
    for k,v in dict(CONTROL=root,HERE=root,PROJECT=root,TEMP=temp).items():
        monkeypatch.setattr(api,k,v)
    monkeypatch.setattr(api.Grant,'evidence',lambda self: {})
    proof = folder/'check01.jsonl'
    proof.write_bytes(b'generated\n')
    release = root/api.ACT
    release.write_bytes(b'fixture\n')
    request = root/'S501_author_01.json'
    with pytest.raises(FileNotFoundError):
        api.Grant('author','01',proof)
    approval = dict(sample(),proof_sha256=api.digest(proof.read_bytes()),
                    queue_sha256=api.digest(release.read_bytes()))
    request.write_bytes(api.packed(approval))
    grant = api.Grant('author','01',proof)
    api.predecessor(grant)
    (temp/'S501_independent_01').mkdir()
    with pytest.raises(ValueError,match='started'):
        api.predecessor(grant)
    for path in (release, proof, request):
        saved = path.read_bytes()
        path.write_bytes(b'invalid')
        with pytest.raises(ValueError,match='SHA mismatch'):
            grant.gate()
        path.write_bytes(saved)


def session(monkeypatch,tmp_path):
    root = tmp_path.resolve()/'author'
    root.mkdir()
    monkeypatch.setattr(st,'TEMP',root.parent)
    budget = st.Budget(root,limit=128*st.MIB,reserve=128*st.MIB,pending=0)
    unit = st.Books(budget,'author','cash',{})
    unit.inputs({'data':'synthetic'})
    return unit


@pytest.mark.parametrize('error,terminal',[(ValueError('bad'),'ERROR'),
                                            (KeyboardInterrupt(),'INTERRUPTED')])
def test_failed_after_first_start(monkeypatch,tmp_path,error,terminal):
    unit = session(monkeypatch,tmp_path)
    journal = []
    def bad(name):
        raise error
    with pytest.raises(type(error)):
        unit.attempt(st.BASE,bad,lambda:None,lambda s,c:journal.append((s,c)))
    unit.aborted(error)
    assert unit.closed and unit.failed and not unit.pending and len(unit.starts)==1
    assert journal==[(unit.starts[0],st.digest(st.registry(unit.starts,'cash')))]
    data = list(map(st.parse_entry,st.checked_bytes(unit.logpath).splitlines()))
    assert [r['status'] for r in data]==['RUN_START','START',terminal,'RUN_'+terminal]
    assert data[-1]['not_run']==list(st.PLANNED[1:])
    with pytest.raises(ValueError):
        unit.attempt(st.NAMES[1],bad,lambda:None,lambda *_:None)


@pytest.mark.parametrize('drift',['inputs','boot','gate'])
def test_stop_before_start(monkeypatch,tmp_path,drift):
    unit = session(monkeypatch,tmp_path)
    if drift=='gate':
        def gate():
            raise ValueError('drift')
    else:
        gate = lambda:None
        target = unit.boot if drift=='boot' else unit.root/'sources.json'
        with target.open('ab') as f:
            f.write(b'wrong')
    bad = lambda *_:pytest.fail('must stop before attempt')
    with pytest.raises(ValueError):
        unit.attempt(st.BASE,bad,gate,bad)
    assert not unit.starts and not unit.registry.exists()
    unit.aborted(ValueError('end test'))


def test_empty_dtype_projection():
    frame = pd.DataFrame({'net':pd.Series([],dtype=object),'raw':pd.Series([],dtype=object)})
    other = pd.DataFrame({'net':['1']})
    mapped = compatible(dict(empty=frame,occupied=other))
    assert str(mapped['empty'].net.dtype)=='float64'
    assert frame.net.dtype==frame.raw.dtype==mapped['empty'].raw.dtype==object
    assert mapped['occupied'] is other
