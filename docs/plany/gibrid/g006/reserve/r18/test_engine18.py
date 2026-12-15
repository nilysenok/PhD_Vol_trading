"""Full artificial workflow and physical parquet truncation, no historical IO."""
from datetime import date,timedelta
from math import sin,cos
from pathlib import Path
from tempfile import TemporaryDirectory
from fractions import Fraction as Q
import json,gzip,subprocess
import pytest
from constants import NAMES,RULES,ESTIMATES,bounds
from composition import Axis
from artifacts import read,write,encode_fit,decode_fit,decode_predictions,json_gz,sha
from engine import prepare,evaluate
from model import fit
from test_core18 import training
from linear import ridge
from features import build
from linear import mean

HERE=Path(__file__).resolve().parent


class Synthetic:
    def __init__(self):
        start=date(2014,6,1);self.events=[]
        self.all=[]
        for i,name in enumerate(NAMES):
            for j in range((date(2019,1,1)-start).days):
                rv=float((1+i/20)*(1.2+.1*sin(j/5)+i/100))
                self.all.append(dict(ticker=name,date=(start+timedelta(days=j)).isoformat(),rv=rv,
                                     jump=float(rv*((j+i)%7)/10)))
    def verify(self,branch):self.events.append(('verify',branch))
    def verify_targets(self,branch):self.events.append(('targets',branch))
    def axis(self,branch,before):
        assert branch in ('E2016','E2018') and before<=('2017-01-01' if branch=='E2016' else '2019-01-01')
        return Axis(r for r in self.all if r['date']<before)
    def prices(self,branch,block):
        start,stop=bounds(block);dates=[(date.fromisoformat(start)+timedelta(days=j)).isoformat() for j in range(24)]
        counts=self.axis(branch,start).component_counts(start);out={k:[] for k in ('B','XP','T')}
        for s in dates:
            j=(date.fromisoformat(s)-date(2014,1,1)).days;ready=self.axis(branch,s).ready(s,start,counts)
            b=[float(1+i/20) for i in range(17)]
            x=[float(v*(1.15+.02*sin(j/9)+i/500)) for i,v in enumerate(b)]
            t=[float(v*(1.05+.03*cos(j/11)+i/400)) if ready else v for i,v in enumerate(x)]
            for k,value in zip(('B','XP','T'),(b,x,t)):out[k].append(value)
        return dates,out
    def replay(self,rows,out):
        assert (out/'FORECAST_SEAL.json.gz').is_file() and all(r['h']==22 for r in rows)
        return dict(status='SYNTHETIC_NO_HISTORICAL_INPUTS',rows=len(rows))


def test_full_prepare_freeze_reload_evaluate_1728():
    provider=Synthetic()
    with TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
        out=Path(folder)/'out';admitted=prepare(provider,out)
        assert admitted and not any(e[0]=='targets' for e in provider.events)
        assert len(read(out/'frozen.csv.gz'))==216 and len(read(out/'coefficients.csv.gz'))==306
        rows=decode_predictions(read(out/'forecasts.csv.gz'))
        assert rows and all('Y' not in r and 'tp' not in r for r in rows)
        result=evaluate(provider,out,sha(out/'FORECAST_SEAL.json.gz'))
        assert len(result['ledger'])==1728 and len(result['price_diagnostics'])==432
        assert sum(r['attempts'] for r in result['ledger'])==144 and sum(r['repeat'] for r in result['ledger'])==36
        assert provider.events.count(('targets','E2016'))==provider.events.count(('targets','E2018'))==1
        with pytest.raises(FileExistsError):prepare(provider,out)


def test_fit_roundtrip_and_base_matches_separate_R17_algebra():
    past=training();f=fit(past,'2015-04-01','AFLT','E2016')
    C=mean(Q(r['B']) for r in past);x=[build(r,C) for r in past];q=[Q(r['Y'])/Q(r['B']) for r in past]
    assert f.beta0==ridge([r[:2] for r in x],q)[2] and f.betaR==ridge(x,q)[2]
    with TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
        p=Path(folder)/'coefficients.csv.gz';write(p,[encode_fit(f,'2015Q2')])
        assert decode_fit(read(p)[0])==f


def test_global_false_barrier_never_reads_targets_or_opens_loss():
    class Trap:
        def verify_targets(self,*args):raise AssertionError('target read before global barrier')
    with TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
        out=Path(folder);seal={}
        for name in ('forecasts.csv.gz','codes.csv.gz','coefficients.csv.gz','frozen.csv.gz'):
            blob=out/name;blob.write_bytes(b'NO_LABELS');seal[name]=sha(blob)
        json_gz(out/'FORECAST_SEAL.json.gz',seal)
        json_gz(out/'PREPARATION.json.gz',dict(admitted=False))
        with pytest.raises(PermissionError):evaluate(Trap(),out,sha(out/'FORECAST_SEAL.json.gz'))
        assert not (out/'R18_EARLY_LEDGER.csv.gz').exists()


def test_arrow_filters_future_J_and_dates_before_materialization():
    import pandas as pd
    import pyarrow.dataset as ds
    import reader
    values=[]
    for s in ('2013-12-31','2015-04-14','2015-04-15','2019-01-01'):
        for name in NAMES:
            values.append(dict(ticker=name,date=pd.Timestamp(s),rv=1.,jump=.25 if s<'2015-04-15' else float('nan'),bv=.75))
    with TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
        p=Path(folder)/'synthetic.parquet';pd.DataFrame(values).to_parquet(p,index=False)
        dataset=ds.dataset(p,format='parquet');table=reader.filtered(dataset,'E2016','2015-04-15')
        assert len(table)==17 and table.date.eq(pd.Timestamp('2015-04-14')).all() and table.jump.eq(.25).all()
        assert list(table.columns)==['ticker','date','rv','jump']
        assert list(reader.filtered(dataset,'E2016',dates_only=True).columns)==['ticker','date']
        with pytest.raises(ValueError):reader.filtered(dataset,'E2016','2018-01-01')
    assert reader.ALLOW_TOKEN is None


def test_direct_cli_help_and_standard_statistics_are_safe():
    from statistics import mean as stdmean
    assert stdmean([1,3])==2
    r=subprocess.run(['/usr/bin/python3','-B',str(HERE/'run.py'),'--help'],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    assert r.returncode==0 and '--history-authorized' in r.stdout
    import reader
    with pytest.raises(PermissionError):reader.authorize('')
    with pytest.raises(PermissionError):reader.file_sha(reader.S01)
    assert reader.ALLOW_TOKEN is None


def test_distinct_evaluation_permission_cannot_be_implicit():
    class Trap:
        def verify_targets(self,*args):raise AssertionError('unauthorized targets')
    with TemporaryDirectory(prefix='synthetic_',dir=HERE) as folder:
        out=Path(folder)
        with pytest.raises(PermissionError):evaluate(Trap(),out)
        with pytest.raises(PermissionError):evaluate(Trap(),out,'bad')
        json_gz(out/'FORECAST_SEAL.json.gz',{})
        with pytest.raises(PermissionError):evaluate(Trap(),out,'0'*64)
        assert not (out/'R18_EARLY_LEDGER.csv.gz').exists()
