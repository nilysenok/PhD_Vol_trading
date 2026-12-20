import pytest
from audit_s507_run import grant, folder, start
from audit_s507_pair import metrics, artificial


@pytest.mark.parametrize('i,role',enumerate(('author','independent','pair')))
def test_counter_and_prior(i,role):
    pins=['3'*64,'4'*64][:i]
    row=grant(role,'1'*64,'2'*64,pins)
    assert row['counters']==[9743+26*i,11287] and row['calls']==(0 if i==2 else 26)
    assert row['out'].endswith(role+'_01'+('.jsonl' if i==2 else ''))
    if i==2:
        assert row['runs']==dict(author=pins[0],independent=pins[1])
    else:
        assert row['author_run_sha256']==(pins[0] if i else None)


@pytest.mark.parametrize('role,pins',[('author',['a'*64]),('independent',[]),('pair',['a'*64]*2),
                                      ('pair',['a'*64,'X'*64]),('other',[])])
def test_bad_chain(role,pins):
    with pytest.raises(ValueError):
        grant(role,'a'*64,'b'*64,pins)


def test_trials_only():
    with pytest.raises(ValueError):
        artificial('R')
    assert folder('matrix','independent').parent.name=='candidate507_matrix_01'
    assert folder('cash','author').parent.name=='candidate507_cash_01'


def test_counter():
    counts,ids=start()
    assert counts=={'S5':9743,'S6':11287} and len(ids)==496


@pytest.mark.parametrize('mode',['cash','positive','matrix'])
def test_synthetic_comparison(mode):
    result=metrics(artificial(mode))
    assert result['maximum']==0 and result['books']==25


@pytest.mark.parametrize('kind',['reference','missing','excess','precision','removed'])
def test_mutations(kind):
    r=artificial('positive')
    if kind=='reference':
        r['roles']['author'].pop('trades')
    elif kind=='missing':
        r['books'].pop('A')
    elif kind=='excess':
        r['books']['AJ']['trades']=31043
    elif kind=='removed':
        r['books']['BY']['removed']+=1
    else:
        r['maximum']=2.01e-12
    with pytest.raises(ValueError):
        metrics(r)

from audit_s507_run import coverage, technical, digest, STOP, external


@pytest.mark.parametrize('bad',['sign_changes','complete','minimum_dates','core','zeros'])
def test_matrix(bad):
    c=dict(count=80,omissions=1640,supported=80,complete=80,core=56,enough=1640,zeros=1720,
           sign_changes=1554,minimum_dates=24,minimum_papers=10)
    coverage('matrix',c)
    c[bad]-=1
    with pytest.raises(ValueError):
        coverage('matrix',c)


def test_external():
    assert [r['roles'] for r in external()]==[6,2,2]


def test_technical(monkeypatch):
    from audit_s507_run import signature
    monkeypatch.setattr('audit_s507_run.METHOD',signature({}))
    changed={k:'old' for k in ('admission.py','check.py','test_admission_s507.py','test_check_s507.py')}
    prior=dict(stop=STOP,package=digest(b''),old=changed,events=4,exit=2)
    a={'S5/s507/'+k:v for k,v in changed.items()}
    a['other']='old'
    b={k:'new' if k!='other' else 'old' for k in a}
    b.update({'S5/s507/'+k:'x' for k in ('recovery.py','test_recovery_s507.py','ENTRY02.md')})
    b.update({'S5/s507/check01.jsonl':STOP,'S5/s507/__init__.py':digest(b'')})
    before=dict(files=a,control={},source={})
    after=dict(files=b,control={},source={})
    technical(before,after,prior)
    b['other']='oops'
    with pytest.raises(ValueError):
        technical(before,after,prior)
