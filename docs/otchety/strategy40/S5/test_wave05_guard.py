"""Approval grammar tests with no real decision path."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import wave05_admission as api
from wave05_store import TEMP, Role, digest, forecast, packed


def sample(role='author'):
    return dict(decision='GO',round='S5CTRL',role=role,attempt='01',proof_sha256='1'*64,
                out='data/run/strategy40/S5/S5CTRL_'+role+'_01',calls=2,cutoff='2021-12-30',
                queue_sha256='2'*64,counters=[9459 if role=='author' else 9461,11091])


@pytest.mark.parametrize('role',['author','independent'])
def test_scope_and_budget(role):
    doc = sample(role)
    assert api.decision(packed(doc),role,'01','1'*64,'2'*64)==doc
    plan = forecast(role)
    assert len(plan)==76 and sum(x[1] for x in plan.values())+8*1024**2<2**30
    assert plan[api.PLAN[1],'primary','crossings'][0] >= 41*2*35479


@pytest.mark.parametrize('key,bad',[
    ('decision','NO'),('round','C131'),('role','independent'),('attempt','02'),
    ('proof_sha256','2'*64),('queue_sha256','3'*64),('calls',2.),('calls',3),
    ('out','elsewhere'),('cutoff','2021-12-31'),('counters',[9459,11075]),
    ('counters',[9458,11091]),('counters',[9459.,11091]),('extra','1')])
def test_bad_request(key,bad):
    doc = sample()
    doc[key]=bad
    with pytest.raises(ValueError):
        api.decision(packed(doc),'author','01','1'*64,'2'*64)


def test_duplicate_approval():
    raw = b'{"calls":2,'+packed(sample())[1:]
    with pytest.raises(ValueError,match='Duplicate'):
        api.decision(raw,'author','01','1'*64,'2'*64)


def test_no_go_no_registry(monkeypatch):
    TEMP.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=TEMP) as folder:
        root = Path(folder)
        monkeypatch.setattr(api,'CONTROL',root)
        monkeypatch.setattr(api,'HERE',root)
        monkeypatch.setattr(api,'control_descriptors',lambda:pytest.fail('registry read'))
        proof = root/'check05_01.jsonl'
        proof.write_bytes(b'generated\n')
        release = root/api.RELEASE
        release.write_bytes(b'fixture\n')
        request = root/'S5CTRL_author_01.json'
        with pytest.raises(FileNotFoundError):
            api.Grant('author','01',proof)
        approval = dict(sample(),proof_sha256=digest(proof.read_bytes()),
                        queue_sha256=digest(release.read_bytes()))
        request.write_bytes(packed(approval))
        grant = api.Grant('author','01',proof)
        base = root/'author'
        base.mkdir()
        unit = Role(base,'positive','author',{})
        with pytest.raises(ValueError,match='unapproved'):
            grant.inputs(unit)
        for path in (release, proof, request):
            saved = path.read_bytes()
            path.write_bytes(b'invalid')
            with pytest.raises(ValueError,match='SHA mismatch'):
                grant.gate()
            path.write_bytes(saved)
        unit.aborted(ValueError('end test'))


def test_bad_proof_name():
    with pytest.raises(ValueError,match='CHECK path'):
        api.Grant('author','01',Path('check05_01.jsonl'))


def test_clone_unavailable_before_etl(monkeypatch):
    from wave05_run import run_role
    from wave05_store import Budget
    monkeypatch.setattr('wave05_store.native_clone',lambda src,dst:False)
    with TemporaryDirectory(dir=TEMP) as folder:
        root = Path(folder)
        out = root/'author'
        def forbidden(session):
            pytest.fail('must fail before invoking the input provider')
        with pytest.raises(OSError,match='clonefile not supported'):
            run_role(out,'cash','author',dict(generated=True),lambda:None,forbidden,root/'run.jsonl')
        crash = Budget.recover(out)
        assert crash['status']=='ERROR' and crash['attempt_id']=='BOOT'
        assert not (out/'attempts.csv').exists()
        assert not (out/'selected/sources.json').exists()
        assert not (out/'clone.bin').exists()


def test_clone_without_copy_is_rejected(monkeypatch):
    from wave05_store import Budget
    with TemporaryDirectory(dir=TEMP) as folder:
        root = Path(folder)/'independent'
        root.mkdir()
        unit = Role(root,'cash','independent',{})
        recorded = []
        def bad_clone(src,dst):
            recorded.append(dst.name)
            dst.write_bytes(b'wrong')
            return True
        monkeypatch.setattr('wave05_store.native_clone',bad_clone)
        with pytest.raises(ValueError,match='probe') as e:
            unit.probe()
        unit.aborted(e.value)
        assert recorded==['clone.bin'] and Budget.recover(root)['attempt_id']=='BOOT'
