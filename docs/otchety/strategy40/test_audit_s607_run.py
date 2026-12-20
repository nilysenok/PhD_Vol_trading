"""Receipt-only guards for S6-07. No strategy calls or prices."""
import pytest
import audit_s607_run as run
import audit_s607_pair as pair


def release():
    return b'S5=9795 S6=11287 N=21082\nCOUNT=S507_COUNT_01.json SHA256='+run.PRIOR.encode()+b'\n'


def test_counter():
    counters,ids=run.baseline()
    assert counters=={'S5':9795,'S6':11287} and len(ids)==548
    run.release(release())


@pytest.mark.parametrize('bad',[b'9795',b'11287',b'21082',b'COUNT',b'SHA256',run.PRIOR.encode()])
def test_block_bad_release(bad):
    with pytest.raises(ValueError):
        run.release(release().replace(bad,b'?'))


@pytest.mark.parametrize('role,prior,six',[('author',None,11287),('independent','b'*64,11313)])
def test_roles(role,prior,six):
    before={'S5':9795,'S6':six}
    spec=dict(attempt='01',role=role,decision='GO',calls=26,round='S6-07:v1',
              limit=3221225472,reserve=3221225472,cutoff='2021-12-30',
              release_sha256=run.digest(release()),proof_sha256=run.CHECK,
              out=f'data/run/strategy40/S6/S607_{role}_01',
              author_run_sha256=prior,before=dict(before,N=9795+six))
    run.validate(spec,role,release(),before,prior)
    for k in spec:
        with pytest.raises(ValueError):
            run.validate(dict(spec,**{k:'wrong'}),role,release(),before,prior)
    with pytest.raises(ValueError):
        run.validate(spec,role,release(),before,None if prior else 'b'*64)


def example():
    result={}
    for arm in 'ABC':
        money,keys=pair.requirements(arm)
        assert len(keys)==(102 if arm=='A' else 70)
        books={k:dict(primary=dict.fromkeys(pair.PRIMARY,True),target=dict.fromkeys(pair.TARGET,True))
               for k in [arm,'E_'+arm]}
        result[arm]=dict(books=books,money=dict.fromkeys(money,True),failed=[],insufficient=[],
                         unstable=[],stage='CONTINUE',all_targets=True,later='NOT_RUN')
    stats=dict(views=29,tables=538,positions=493,opportunities=31042,max_abs=0.,
               dates=20,papers=5,insufficient=0,rows=5000,
               trades=dict.fromkeys(pair.ARMS,25),long=dict.fromkeys(pair.ARMS,0))
    for k in ('move','net'):
        stats[k]=dict(absent=0,empty=0,unstable=0)
    return dict(report=stats,decision=result,calls=0)


def test_matrix():
    out=pair.screen(example())
    assert sum(v['positive'] for v in out['centers'].values())==202
    labels={k for r in example()['decision'].values() for k in r['money'] if k.startswith('S6-07:')}
    assert len(labels)==100


@pytest.mark.parametrize('case',['lost','extra','low','group','wrong','unstable','amount','target','stage',
                                 'deadline','trials','symbols','duplicate','unequal'])
def test_stop(case):
    row=example()
    r=row['report']
    a=row['decision']['A']
    k='D_move:A~AS:R1'
    if case=='lost':a['money'].pop(k)
    if case=='extra':a['money']['unknown']=True
    if case=='low':r['dates']=19
    if case=='group':a['insufficient']=['A/REF/R1/added']
    if case=='wrong':a['money'][k]=1
    if case=='unstable':a['unstable']=[k]
    if case=='amount':a['money'][k]=False
    if case=='target':a['all_targets']=False
    if case=='stage':a['later']='PASS'
    if case=='deadline':r['long']['B']=26
    if case=='trials':row['calls']=1
    if case=='symbols':r['papers']=4
    if case=='duplicate':a['failed']=['sharpe']*2
    if case=='unequal':r['net']['empty']=1
    with pytest.raises(ValueError):
        pair.screen(row)


def test_rejection():
    row=example()
    b=row['decision']['B']
    b['money']['D_net:B~BL:R1']=False
    b['stage']='REJECT'
    assert pair.screen(row)['centers']['B']['positive']==61


def test_empty_is_not_failure():
    row=example()
    c=row['decision']['C']
    c['stage']='INSUFFICIENT'
    c['insufficient']=['E_C/E_CH/R2/D_'+side for side in ['left','right']]
    r=row['report']
    r.update(insufficient=2,dates=0,papers=0)
    for axis in ['move','net']:
        c['money'][f'D_{axis}:E_C~E_CH:R2']=None
        r[axis].update(absent=1,empty=1)
    assert pair.screen(row)['centers']['C']['missing']==2
    c['money']['D_move:E_C~E_CH:R2']=False
    with pytest.raises(ValueError):
        pair.screen(row)
