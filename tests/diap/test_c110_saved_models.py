"""Exact chosen-node and nested-moment corruption witnesses, no market inputs."""
import copy
import json
import sys
from pathlib import Path
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'docs/plany/diap/krugi'),str(ROOT/'scripts/diap')]
from .test_c110_research import train_rows,closed_papers


@pytest.fixture(scope='module')
def long_head():
    from c110_independent_models import tree_fit
    from c110_independent_public import public_tree
    rows=train_rows('long');return public_tree(tree_fit(rows,'target'),rows),[r['target'] for r in rows],[r['bins4'] for r in rows]


def both_head_checks(model,target,bins):
    import numpy as np
    from c110_independent_saved_models import head
    from c110_saved_models import audit_head,require_exact_core
    head(model,target,bins);require_exact_core(model);audit_head(model,target,np.asarray(bins))


def test_real_long_integer_head_witness_and_json_roundtrip(long_head):
    model,target,bins=long_head
    assert any(abs(r.get('gain_numerator',0))>=2**63 for r in model['trace'])
    restored=json.loads(json.dumps(model));assert restored==model
    both_head_checks(restored,target,bins)


@pytest.mark.parametrize('mutation',['float','feature4','gain','membership','leaf','stages','predictions'])
def test_both_saved_head_validators_reject_core_corruption(long_head,mutation):
    model,target,bins=long_head;model=copy.deepcopy(model)
    if mutation=='float':model['f0']=float(model['f0'])
    elif mutation=='feature4':model['trees'][0]['feature']=4
    elif mutation=='gain':
        split=next(row for row in model['trace'] if 'gain_numerator' in row);split['gain_numerator']+=1
    elif mutation=='membership':model['trace'][0]['membership_sha256']='0'*64
    elif mutation=='leaf':
        node=model['trees'][0]
        while 'leaf' not in node:node=node['left']
        node['leaf']+=1
    elif mutation=='stages':model['trees']=model['trees'][:-1]
    else:model['train_predictions'][0]+=1
    import numpy as np
    from c110_independent_saved_models import head
    from c110_saved_models import audit_head,require_exact_core
    with pytest.raises(ValueError):head(model,target,bins)
    with pytest.raises(ValueError):
        require_exact_core(model);audit_head(model,target,np.asarray(bins))


@pytest.fixture(scope='module')
def shrink_fixture():
    from c110_independent_models import fit_one
    records=closed_papers()
    for i,row in enumerate(records):
        row['ticker']='A' if i<300 else 'B';row['X4']=[0.,1.,0.,0.] if i<500 else [.6,4.,0.,0.]
        row['Y']=(300 if i<300 else 0 if i<500 else -100)*1e-8
    model=fit_one(records,'S5-2','2015-01-01')['model']
    frame=pd.DataFrame([dict(ticker=r['ticker'],**{f'x{j}':r['X4'][j] for j in range(4)}) for r in records])
    return model,frame,[round(r['Y']/1e-8) for r in records]


def test_both_nested_shrink_witnesses_accept_exact_empty_cells_and_ticker_priors(shrink_fixture):
    from c110_independent_saved_models import shrink
    from c110_saved_models import audit_shrink
    from c110_independent_compare import scientific_shrink
    model,selected,targets=shrink_fixture
    shrink(model,selected,targets);audit_shrink(scientific_shrink(model),selected,targets)


@pytest.mark.parametrize('field',['global_prior','cell_prior','theta','cells','strength'])
def test_own_nested_shrink_witness_rejects_resealed_sufficient_statistic(shrink_fixture,field):
    from c110_independent_saved_models import shrink
    model,selected,targets=shrink_fixture;model=copy.deepcopy(model)
    if field=='strength':model[field]=50
    elif field=='global_prior':model[field][0]+=1
    else:model[field][next(iter(model[field]))][0]+=1
    with pytest.raises(ValueError):shrink(model,selected,targets)


def test_lossless_nullable_bigint_fields_before_parquet_inference(tmp_path):
    from c110_independent_persist import frame,exact_integer
    n=2**90+7;value=frame([dict(bar=1,FY=n),dict(bar=None,FY=None)])
    path=tmp_path/'nullable.parquet';value.to_parquet(path,index=False);loaded=pd.read_parquet(path)
    assert loaded.dtypes.equals(value.dtypes) and exact_integer(loaded.FY.iloc[0])==n
    assert pd.isna(loaded.bar.iloc[1])
    with pytest.raises(ValueError):frame([dict(FY=float(n))])
