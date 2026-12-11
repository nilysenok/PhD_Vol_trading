"""Post-RUN schema regression: pure saved fixtures, no historical policy calls."""
from pathlib import Path
import sys
import json
import subprocess
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'docs/plany/diap/krugi'),str(ROOT/'scripts/diap')]
import postcheck_c106_saved as C
import c_pokazateli as P


def fixture(folder):
    days=pd.DataFrame([dict(ticker=f'T{i}',den=pd.Timestamp(d),net=n,eksp=e,vhody=v,oborot=v)
        for i in range(17) for d,n,e,v in [('2015-01-02',.01,.5,1),('2015-01-05',-.002,.2,0),('2015-01-06',.004,.3,0)]])
    rates=pd.DataFrame(dict(date=pd.date_range('2015-01-01','2021-12-30'),rate=.1))
    days.to_parquet(folder/'days.parquet',index=False);rates.to_parquet(folder/'rate.parquet',index=False)
    allm=P.pokazateli(days,pd.Series(rates.rate.to_numpy(),index=rates.date),
        (pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30')),sorted(days.ticker.unique()))
    own={k:allm[k] for k in P.KLYUCHI}
    own.update(years={'2015':1.},R1=1.,R2=2.,without_best5=.2,removed_best5=1,
        mera=.5,deviations={'sharpe_ew':.5})
    author=dict(own,**{k:allm[k] for k in C.SERVICE})
    return own,author


def test_original_strict_comparator_reproduces_schema_failure(tmp_path):
    from c106_independent_compare import scalar
    own,author=fixture(tmp_path)
    with pytest.raises(AssertionError):scalar(own,author)
    assert C.compare_metrics(own,author,tmp_path)==0.


@pytest.mark.parametrize('key',sorted(C.SERVICE))
def test_every_extra_reporting_field_is_verified_not_dropped(tmp_path,key):
    own,author=fixture(tmp_path);author[key]+=1.
    with pytest.raises(AssertionError):C.compare_metrics(own,author,tmp_path)


@pytest.mark.parametrize('key',['sharpe_ew','prosadka_pct','without_best5','R1','R2','mera','years','deviations'])
def test_main_aux_and_nested_fields_remain_strict(tmp_path,key):
    own,author=fixture(tmp_path)
    if isinstance(author[key],dict):author[key]=dict(author[key]);author[key][next(iter(author[key]))]+=1.
    else:author[key]+=1.
    with pytest.raises(AssertionError):C.compare_metrics(own,author,tmp_path)


def test_unknown_or_missing_metric_fails_closed(tmp_path):
    own,author=fixture(tmp_path);author['new_unreviewed_financial']=1.
    with pytest.raises(AssertionError):C.compare_metrics(own,author,tmp_path)
    del author['new_unreviewed_financial'];del author['R2']
    with pytest.raises(AssertionError):C.compare_metrics(own,author,tmp_path)


def test_incomplete_own_book_cannot_recover_diagnostics(tmp_path):
    own,author=fixture(tmp_path);d=pd.read_parquet(tmp_path/'days.parquet')
    d[d.ticker!='T16'].to_parquet(tmp_path/'days.parquet',index=False)
    with pytest.raises(AssertionError):C.compare_metrics(own,author,tmp_path)


def test_existing_output_fails_before_reads_and_preserves_bytes(tmp_path):
    out=tmp_path/'out';out.mkdir();sentinel=out/'proof';sentinel.write_bytes(b'unchanged')
    result=subprocess.run([sys.executable,str(ROOT/'docs/plany/diap/krugi/postcheck_c106_saved.py'),
        '--own',str(tmp_path/'missing'),'--author-run',str(tmp_path/'missing'), '--out',str(out)],capture_output=True,text=True)
    assert result.returncode!=0 and 'FileExistsError' in result.stderr
    assert sentinel.read_bytes()==b'unchanged' and list(out.iterdir())==[sentinel]
