"""Coordinator receipt checks. Constructed grants stay in memory."""
import pytest

from audit_s605_run import PRIOR, CHECK, fixtures, release, baseline, digest, validate, walk


def test_prior_and_role_pins():
    counters,ids = baseline()
    assert counters==dict(S5=9691,S6=11197) and len(ids)==354
    for pins in ([],['0'*64]*2,['00'],['x'*64],['1'*64,'2'*64,'3'*64]):
        with pytest.raises(ValueError):
            walk(pins)


@pytest.mark.parametrize('role,previous,starts', [('author',None,0),('independent','2'*64,19)])
def test_authority(role,previous,starts):
    act = b'test'
    counts = dict(S5=9691,S6=11197+starts)
    spec = dict(role=role,decision='GO',attempt='01',round='S6-05:v1',calls=19,cutoff='2021-12-30',
                limit=3221225472,reserve=3221225472,proof_sha256=CHECK,release_sha256=digest(act),
                author_run_sha256=previous,before=dict(counts,N=20888+starts),
                out=f'data/run/strategy40/S6/S605_{role}_01')
    validate(spec,role,act,counts,previous)
    for change in (dict(calls=19.0),dict(calls=9),dict(another=0),dict(limit=2147483648),dict(reserve=0),dict(author_run_sha256='1'*64),
                   dict(role='independent' if role=='author' else 'author'),
                   dict(cutoff='2021-12-31'),dict(before=dict(counts,N=20836)),dict(decision='STOP'),
                   dict(out=spec['out']+'/..'),dict(proof_sha256='0'*64)):
        with pytest.raises(ValueError):
            validate(dict(spec,**change),role,act,counts,previous)
    with pytest.raises(ValueError):
        validate(spec,role,act+b'!',counts,previous)
    with pytest.raises(ValueError):
        validate(spec,role,act,dict(counts,S5=9500),previous)


def test_check_s605_manifest():
    assert fixtures()==dict(calls=76,files=1792,history=0)


def test_s605_predecessor_cannot_be_substituted():
    head = b'S5=9691 S6=11197 N=20888\n'
    pin = b'COUNT=S505_COUNT_01.json SHA256='+PRIOR.encode()+b'\n'
    release(head+pin)
    for bad in (head,pin,head+pin+pin,head+head+pin,head+pin.replace(b'S505',b'S503'),
                head+pin.replace(PRIOR.encode(),b'f'*64),head.replace(b'9691',b'9587')+pin):
        with pytest.raises(ValueError):
            release(bad)
