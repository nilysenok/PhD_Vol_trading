import pytest
from audit_s506_run import grant, folder, start
from audit_s506_pair import metrics, artificial


@pytest.mark.parametrize('i,role',enumerate(('author','independent','pair')))
def test_counter_and_prior(i,role):
    pins=['3'*64,'4'*64][:i]
    row=grant(role,'1'*64,'2'*64,pins)
    assert row['counters']==[9691+26*i,11235] and row['calls']==(0 if i==2 else 26)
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
    assert folder('matrix','independent').parent.name=='candidate506_matrix_02'
    assert folder('cash','author').parent.name=='candidate506_cash_01'


def test_counter():
    counts,ids=start()
    assert counts=={'S5':9691,'S6':11235} and len(ids)==392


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
        r['books']['GA']['trades']=31043
    elif kind=='removed':
        r['books']['GB']['removed']+=1
    else:
        r['maximum']=2.01e-12
    with pytest.raises(ValueError):
        metrics(r)
