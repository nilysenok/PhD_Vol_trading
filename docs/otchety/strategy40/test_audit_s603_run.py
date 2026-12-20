"""Coordinator receipt checks. Constructed grants stay in memory."""
import pytest

from audit_s603_run import CHECK, baseline, digest, validate, walk


def test_prior_and_role_pins():
    counters,ids = baseline()
    assert counters==dict(S5=9539,S6=11133) and len(ids)==138
    for pins in ([],['0'*64]*2,['00'],['x'*64],['1'*64,'2'*64,'3'*64]):
        with pytest.raises(ValueError):
            walk(pins)


@pytest.mark.parametrize('role,previous,starts', [('author',None,0),('independent','2'*64,12)])
def test_authority(role,previous,starts):
    act = b'test'
    counts = dict(S5=9539,S6=11133+starts)
    spec = dict(role=role,decision='GO',attempt='01',round='S6-03:v1',calls=12,cutoff='2021-12-30',
                limit=2147483648,reserve=2147483648,proof_sha256=CHECK,release_sha256=digest(act),
                author_run_sha256=previous,before=dict(counts,N=20672+starts),
                out=f'data/run/strategy40/S6/S603_{role}_01')
    validate(spec,role,act,counts,previous)
    for change in (dict(calls=12.0),dict(calls=9),dict(another=0),dict(author_run_sha256='1'*64),
                   dict(cutoff='2021-12-31'),dict(before=dict(counts,N=20696)),dict(decision='STOP'),
                   dict(out=spec['out']+'/..'),dict(proof_sha256='0'*64)):
        with pytest.raises(ValueError):
            validate(dict(spec,**change),role,act,counts,previous)
    with pytest.raises(ValueError):
        validate(spec,role,act+b'!',counts,previous)
    with pytest.raises(ValueError):
        validate(spec,role,act,dict(counts,S5=9500),previous)
