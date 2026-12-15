"""Synthetic integration and registry checks, never reads project inputs."""
from decimal import Decimal, localcontext
from unittest.mock import patch
import pytest
from model import METHODS, issue
from numeric import gain
from io16 import issue_inputs
from test_r16 import row, fixtures


def synthetic_blocks():
    allrows=[]
    for branch,end in (('E2016',2016),('E2018',2018)):
        blocks=[(str(y)+'Q'+str(q),y,1+3*(q-1))
                for y in range(2015,end) for q in (1,2,3,4)]
        blocks.append((str(end),end,1))
        for block,year,month in blocks:
            for i in range(17):
                for j in range(2):
                    date=f'{year}-{month:02d}-{4+j:02d}'
                    r=row(f'T{i:02d}',date,1.3+i/31+j/7)
                    r.update(branch=branch,block=block,tp=f'{year}-{month:02d}-{20+j:02d}',den='34')
                    e=(1.,2.,4.)
                    mu=dict(zip(METHODS,(1.1,1.4,1.9,2.1,2.8)))
                    r.update({'mu_'+m:mu[m] for m in METHODS})
                    dec=issue(e,mu)
                    for (menu,m),(code,f) in dec.items():
                        r[('M0_' if menu=='M0' else 'R16_'+menu+'_')+m]=f
                    allrows.append(r)
    return allrows


def test_1182_registry_and_all_menus():
    from report import aggregate
    rows=synthetic_blocks()
    ledger,dates,decisions,verdict,old=aggregate(rows)
    from collections import Counter
    assert Counter(r['kind'] for r in ledger)==dict(loss=270,contrast=216,name=408,
                                                  transfer=216,reference=72)
    assert sum(r['attempts'] for r in ledger)==270
    assert len(decisions)==72 and len(verdict)==12 and len(old)==90
    assert not any(r['full_openings'] or r['test2019_openings'] for r in ledger)


def test_empty_eval_has_full_registry():
    from report import aggregate
    rows=[dict(r,status='zero') for r in synthetic_blocks()]
    ledger,dates,decision,verdict,old=aggregate(rows)
    assert len(ledger)==1182 and dates==[]
    assert all(r['status']=='unavailable' for r in decision+verdict)
    assert all('reason' in r for r in ledger)


def test_no_history_gate_or_import_io():
    from run import run, gate
    with patch('builtins.open',side_effect=AssertionError('forbidden input')):
        with pytest.raises(PermissionError):
            run('not-authorized')
    from io16 import path_for
    with pytest.raises(ValueError):
        path_for('../../S01')


def test_gain_formula_high_precision():
    with localcontext() as c:
        c.prec=120
        y=Decimal.from_float(1.7)
        w=Decimal.from_float(0.9)
        r=Decimal.from_float(1.1)
        direct=(y/w-(y/w).ln()-1)-(y/r-(y/r).ln()-1)
    interval=gain(1.7,0.9,1.1)
    assert interval.lo < direct < interval.hi


def test_missing_or_duplicate_source_keys_stop():
    f,m,c=fixtures()
    with pytest.raises(ValueError):
        issue_inputs(f,m[:-1],c)
    with pytest.raises(ValueError):
        issue_inputs(f+f,m+m,c+c)


def test_exact_aggregate_log_zero():
    from expression import evaluate, zero_log
    from fractions import Fraction as Q
    terms=[(Q(1,17),Q(2)),(Q(1,17),Q(3)),(-Q(1,17),Q(6))]
    assert zero_log(terms)
    assert evaluate(0,terms).sign()==0
    assert not zero_log([(Q(1),Q(2)),(-Q(1),Q(3))])


def test_registered_name_parts_use_whole_date_mean():
    from metrics import contrast
    rows=[row('T%02d'%j,y=1.+j/4) for j in range(17)]
    for j,r in enumerate(rows):
        r['R']=1.+j/20
    c,n,d,e,parts=contrast(rows,'R','W','R')
    from numeric import total
    for field in ('D','P','J','within_gain','eligible_gain','mse_mu_gain'):
        summed=total(p[field] for p in parts.values())
        assert summed.lo <= c[field].hi and summed.hi >= c[field].lo


def test_rmse_interval_and_freeze_schema():
    from numeric import I
    from fractions import Fraction as Q
    x=I.of(Q(2)).sqrt()
    with localcontext() as c:
        c.prec=120
        exact=Decimal(2).sqrt()
    assert x.lo < exact < x.hi
    assert I.of(0).sqrt().sign()==0
    import io16
    f,m,c=fixtures()
    out,mask=issue_inputs(f,m,c)
    files={}
    with patch.object(io16,'write',side_effect=lambda path,rows:files.update({path.name:rows})):
        frozen=io16.freeze(out,mask,__import__('pathlib').Path('synthetic-only'))
    assert len(frozen)==15 and sum(r['rows'] for r in frozen)==30
    assert all(len(r['index_sha256'])==64 for r in frozen)
    assert set(files)=={'forecasts.csv.gz','codes.csv.gz','frozen.csv.gz'}


def test_exact_opposite_date_contributions_choose_first():
    from metrics import contrast
    rows=[]
    for j in range(17):
        a=row('T%02d'%j,y=4.)
        a.update(den='34',tp='2016-02-04')
        b=dict(a,date='2016-01-05',tp='2016-02-05',W=2.,R=1.)
        rows += [a,b]
    c,*_=contrast(rows,'R','W','R')
    assert c['D'].sign()==0
    assert c['max_date']=='2016-02-04'
