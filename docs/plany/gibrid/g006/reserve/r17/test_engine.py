"""Complete artificial two-prefix workflow; never calls Historical/Reader IO."""
from datetime import date,timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from math import sin,cos
from fractions import Fraction as Q
import gzip,json
import pytest
from model import NAMES,RULES
from axis import Axis
from engine import prepare,evaluate,bounds
from artifacts import read,decode_predictions,decode_fit,encode_prediction,frozen,write

HERE=Path(__file__).resolve().parent


class Synthetic:
    def __init__(self):
        start=date(2014,1,1)
        self.all=[dict(ticker=name,date=(start+timedelta(days=j)).isoformat(),
                       rv=float((1+i/20)*(1.2+0.1*sin(j/5)+i/100)))
                  for i,name in enumerate(NAMES) for j in range((date(2019,1,1)-start).days)]
        self.events=[]
    def verify(self,branch):self.events.append(('verify',branch))
    def verify_targets(self,branch):self.events.append(('targets',branch))
    def axis(self,branch,before):
        assert branch in ('E2016','E2018')
        assert before<=('2017-01-01' if branch=='E2016' else '2019-01-01')
        self.events.append(('axis',branch,before))
        return Axis(r for r in self.all if r['date']<before)
    def prices(self,branch,block):
        start,stop=bounds(block)
        dates=[(date.fromisoformat(start)+timedelta(days=j)).isoformat() for j in range(24)]
        arrays={k:[] for k in ('B','XP','T')}
        count=self.axis(branch,start).component_counts(start)
        for s in dates:
            j=(date.fromisoformat(s)-date(2014,1,1)).days
            ready=self.axis(branch,s).ready(s,start,count)
            b=[float(1+i/20) for i in range(17)]
            x=[float(v*(1.15+0.02*sin(j/9)+i/500)) for i,v in enumerate(b)]
            t=[float(v*(1.05+0.03*cos(j/11)+i/400)) if ready else v for i,v in enumerate(x)]
            for k,v in zip(('B','XP','T'),(b,x,t)):arrays[k].append(v)
        return dates,arrays


def test_full_prepare_freeze_reload_and_900_decision():
    p=Synthetic()
    with TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
        out=Path(folder)/'out'
        admitted=prepare(p,out)
        assert admitted
        assert not any(e[0]=='targets' for e in p.events)
        predictions=decode_predictions(read(out/'forecasts.csv.gz'))
        assert len(read(out/'frozen.csv.gz'))==162
        assert all(r[k] in (r['B'],r['XP']) for r in predictions for k in ('S0','S1','SE'))
        assert all('_eta' in r and 'Y' not in r and 'tp' not in r for r in predictions)
        result=evaluate(p,out)
        assert len(result['ledger'])==900 and sum(r['attempts'] for r in result['ledger'])==108
        assert len(result['decision'])==18 and len(result['verdict'])==3
        assert p.events.count(('targets','E2016'))==p.events.count(('targets','E2018'))==1
        assert len(read(out/'coefficients.csv.gz'))==306
        with pytest.raises(FileExistsError):prepare(p,out)


def test_artifact_round_trip_keeps_exact_private_projection():
    from test_scores import bundle
    rows=bundle()['rows']
    with TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
        p=Path(folder)/'forecasts.csv.gz'
        write(p,[encode_prediction(r) for r in rows])
        restored=decode_predictions(read(p))
        for a,b in zip(rows,restored):
            for key in (*RULES,'mu0','mu1','muE','_bhat','_eta','eta_zero','eta_sign'):
                assert a[key]==b[key]


def test_empty_table_explicit_schema_and_write_protection():
    with TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
        p=Path(folder)/'empty.csv.gz'
        write(p,[],['branch','block','h','rule','tp','gain'])
        assert read(p)==[]
        with pytest.raises(FileExistsError):write(p,[],['branch'])


def test_fit_parameter_round_trip():
    from test_model import training
    from model import fit
    from report import fit_record
    f=fit(training(),'2015-04-01','AFLT','E2016')
    record=dict(branch=f.branch,ticker=f.ticker,**fit_record(f))
    with TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
        p=Path(folder)/'params.csv.gz';write(p,[record])
        assert decode_fit(read(p)[0])==f


def test_history_io_stays_closed_on_import_and_without_signal():
    import reader
    from statistics import mean
    assert mean([1,3])==2 and reader.ALLOW_TOKEN is None
    for branch in ('E2016','E2018'):
        with pytest.raises(PermissionError):reader.source(branch)
        with pytest.raises(PermissionError):reader.load_prices(branch,{})
    with pytest.raises(PermissionError):reader.file_sha(reader.S01)
    with pytest.raises(PermissionError):reader.authorize('')
    assert reader.ALLOW_TOKEN is None
