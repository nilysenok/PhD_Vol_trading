"""Pure checks on expected metadata. No grants written or market inputs read."""
import pytest

from audit_sequence import validate, walk


def test_search_baseline():
    receipt = walk([])
    assert receipt['current']=={'S5':9463,'S6':11091} and receipt['N']==20554
    assert receipt['publications']==[]
    with pytest.raises(ValueError):
        walk(['S5','01','bad'])


@pytest.mark.parametrize('name',('S5','S6'))
@pytest.mark.parametrize('role',('author','independent'))
def test_validate_frozen_counter(name,role):
    key,proof = '0'*64,'1'*64
    counters = dict(S5=9463,S6=11091)
    previous = None
    if role=='independent':
        previous = '2'*64
        counters[name] += 18 if name=='S5' else 9
    spec = dict(role=role,decision='GO',attempt='01',cutoff='2021-12-30',
                proof_sha256=proof,out=f'data/run/strategy40/{name}/{name}01_{role}_01')
    if name=='S5':
        spec.update(round='S501',calls=18,counters=list(counters.values()),queue_sha256=key)
    else:
        spec.update(round='S6-01:v2',calls=9,before=dict(counters,N=sum(counters.values())),
                    limit=2147483648,reserve=2147483648,release_sha256=key,author_run_sha256=previous)
    def accept(record,counts):
        validate(record,name,role,counts,key,proof,previous)
    accept(spec,counters)
    with pytest.raises(ValueError):
        accept(spec,dict(counters,S5=counters['S5']+1))
    for k,value in [('calls',float(spec['calls'])),('calls',0),('proof_sha256',key),
                    ('decision','STOP'),('cutoff','2021-12-31'),('extra',1),
                    ('out',spec['out']+'/..'),('role','guest')]:
        with pytest.raises(ValueError):
            accept(dict(spec,**{k:value}),counters)
