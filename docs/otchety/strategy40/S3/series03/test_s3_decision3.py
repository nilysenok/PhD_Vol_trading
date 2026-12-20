import json
import pytest
import numpy as np
from decision3 import classify,outcome,decide,PREFIX
from universal3 import bootstrap


def fixture():
    both = ('h1','h2')
    c = dict(coverage={k:dict(months=12,stocks=3,tickers=list('ABC'),pp=1) for k in both},
        metrics_delta=dict(main={k:dict(ret=1) for k in both}),
        trading_delta_pp={s:dict.fromkeys(both,1) for s in
            ('main','both','main_double_fee','both_double_fee','entry','exit')},
        equal_exposure={k:dict(delta_pp=0) for k in both},
        decomposition={k:dict(added_less_removed_pp=1) for k in both},
        omit_year_pp={'2015':1},omit_ticker_pp={'AA':0})
    return dict(metrics=dict(close={k:dict(sharpe=1) for k in ('full',*both)},
                next=dict(full=dict(sharpe=.5))),controls={'K0':c,'K1':json.loads(json.dumps(c))},
                u6=dict(blocked=[]),daily_capital_peak={'main':1},
                fail=[],insufficient=[],passes_numeric=True)


def series(value=1,active=True):
    return bootstrap([(np.full(n,value,dtype=float),np.full(n,active)) for n in (48,36)])


def test_positive_bootstrap_other_refusal():
    r = fixture()
    r['controls']['K0']['trading_delta_pp']['entry']['h1'] = 0
    r.update(fail=['entry_h1'],passes_numeric=False)
    assert classify(r,series())=='REJECT'
    r['fail'].append('K0_bootstrap')
    with pytest.raises(ValueError):
        classify(r,series())


def test_boundary():
    r = fixture()
    q = dict(q2=-1,q3=0,q5=0.1,q167=2,nonpositive=4,empty=0)
    assert classify(r,q)=='NUMERIC_PASS'
    r.update(fail=['K0_bootstrap'],passes_numeric=False)
    assert classify(r,dict(q,q5=0,nonpositive=5))=='REJECT'
    with pytest.raises(ValueError):
        classify(r,dict(q,q5=0))
    assert classify(r,series(0))=='REJECT'


def test_gap_and_empty():
    r = fixture()
    r['controls']['K0']['coverage']['h1'].update(months=0,stocks=0,tickers=[],pp=None)
    r['controls']['K0']['equal_exposure']['h1']['delta_pp'] = None
    r.update(fail=['K0_bootstrap'],passes_numeric=False,
             insufficient=['K0_coverage_h1','K0_equal_exposure_h1'])
    assert classify(r,series(active=False))=='INSUFFICIENT'
    assert outcome(dict.fromkeys('ABC','INSUFFICIENT'))=='INSUFFICIENT'
    assert outcome(dict(A='REJECT',B='INSUFFICIENT',C='INSUFFICIENT'))=='REJECT'


def test_wrong_pass_flag():
    r = fixture()
    r['passes_numeric'] = False
    with pytest.raises(ValueError):
        classify(r,series())


def test_no_automatic_pass():
    statuses = dict(A=classify(fixture(),series()),B='REJECT',C='INSUFFICIENT')
    assert outcome(statuses)=='REVIEW'
    prefix = '## Разбор тройки\n'
    entry = dict(card='PASS',decision='ADVANCE',reason='Независимые контрасты подтверждены.')
    for invalid in ({},{'B':entry},{'A':entry,'B':entry},{'A':dict(entry,reason='')},
                    {'A':dict(entry,decision='REJECT')},{'A':dict(entry,card='FAIL')}):
        with pytest.raises(ValueError):
            decide(statuses,prefix+PREFIX+json.dumps(invalid),{'A':True})
    for invalid in ('','Разбор без решения',PREFIX+'{"A":1,"A":2}'):
        with pytest.raises(ValueError):
            decide(statuses,prefix+invalid,{'A':True})
    report = prefix+PREFIX+json.dumps({'A':entry})
    assert decide(statuses,report,{'A':True})=='ADVANCE'
    with pytest.raises(ValueError):
        decide(statuses,report,{'A':False})
    report = prefix+PREFIX+json.dumps({'A':dict(entry,decision='REJECT')})
    assert decide(statuses,report,{'A':False})=='REJECT'


def test_all_numerical_passes_reviewed():
    statuses = dict.fromkeys('ABC','NUMERIC_PASS')
    cases = {k:dict(card='PASS',decision='ADVANCE',reason='Проверены условия карточки.') for k in statuses}
    def verify():
        return decide(statuses,'## Разбор тройки\n'+PREFIX+json.dumps(cases),dict.fromkeys('ABC',True))
    assert verify()=='ADVANCE'
    for k in cases:
        cases[k].update(card='INSUFFICIENT',decision='INSUFFICIENT')
    assert verify()=='INSUFFICIENT'
    cases['B'].update(card='FAIL',decision='REJECT')
    assert verify()=='REJECT'


def test_registration(monkeypatch):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import csv
    import universal3 as audit
    states = dict(A='NUMERIC_PASS',B='REJECT',C='INSUFFICIENT')
    levels = dict(sharpe=.620,ret=16.40,dd=-34.9,wr=51.60)
    original = audit.HERE/'RESULTS.csv'
    with TemporaryDirectory(dir=audit.BASE) as dirname:
        folder = Path(dirname)
        monkeypatch.setattr(audit,'HERE',folder)
        report = folder/'REPORT172.md'
        rows = folder/'RESULTS.csv'
        rows.write_bytes(b''.join(original.read_bytes().splitlines(keepends=True)[:23]))
        (folder/'PLAN.csv').write_text('test')
        result = dict(candidates={'A':dict(metrics=dict(main=dict(full=levels)))})
        files = dict(zip(('REPORT172.md','VERIFY172.md','out172.json','log172.jsonl'),
                         ('REVIEW','proof',json.dumps(result),'log')))
        monkeypatch.setattr(audit,'assess',lambda *args:(states,files))
        monkeypatch.setattr(audit.sys,'argv',['test','--write'])
        audit.main(172,'01')
        before = rows.read_bytes()
        monkeypatch.setattr(audit.sys,'argv',['test','--register'])
        report.write_text('REVIEW\n## Разбор тройки\nПроверка\n')
        with pytest.raises(ValueError):
            audit.main(172,'01')
        assert rows.read_bytes()==before
        record = dict(A=dict(card='PASS',decision='ADVANCE',reason='Все требования соблюдены.'))
        report.write_text(report.read_text()+PREFIX+json.dumps(record))
        audit.main(172,'01')
        saved = list(csv.DictReader(rows.read_text().splitlines()))
        assert len(saved)==23 and saved[-1]['decision']=='ADVANCE'
        assert saved[-1]['report_sha256']==audit.a.digest(report)
        with pytest.raises(AssertionError):
            audit.main(172,'01')
