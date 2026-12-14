"""Independent diagnostic review; reusable e.g. review_audit.py 140 or 150.
Reads only already published T2019 forecasts at/before the requested round.
No new forecasts, weights or fitted models are produced.
"""
from pathlib import Path
import argparse
import json
import importlib.util
from functools import lru_cache
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[4]
DOC=REPO/'docs/plany/gibrid'
DATA=REPO/'data/regen/gl3v_gibrid'


@lru_cache(None)
def compact_reader():
    spec=importlib.util.spec_from_file_location('review_compact519',Path(__file__).with_name('compact519.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def read_forecast(path,source):
    if source<519:return pd.read_parquet(path)
    return compact_reader().read(path)


def loss(z):
    z=np.asarray(z,dtype=float)
    assert np.isfinite(z).all() and (z>0).all()
    return z-1-np.log(z)


def decompose(z,w,group):
    A=float(np.dot(w,z))
    groups=pd.DataFrame({'z':z,'w':w,'group':np.asarray(group)})
    numerator=(groups.z*groups.w).groupby(groups.group).sum()
    denominator=groups.w.groupby(groups.group).sum()
    a=groups.group.map(numerator/denominator).to_numpy()
    return float(loss(A)),float(np.dot(w,loss(a/A))),float(np.dot(w,loss(z/a)))


def calculations(frame,rule):
    assert frame.ticker.nunique()==17
    assert not frame.duplicated(['ticker','tp']).any()
    count=frame.groupby('ticker').ticker.transform('size').to_numpy()
    w=1/(17*count);z=(frame.rv/frame[rule]).to_numpy();ell=loss(z)
    np.testing.assert_allclose(w.sum(),1.,rtol=0,atol=2e-15)
    qlike=float(np.dot(w,ell))
    time=decompose(z,w,frame.tp);papers=decompose(z,w,frame.ticker)
    np.testing.assert_allclose(sum(time),qlike,rtol=2e-12,atol=2e-13)
    np.testing.assert_allclose(sum(papers),qlike,rtol=2e-12,atol=2e-13)
    large=z>=4
    large_count=pd.Series(large).groupby(frame.tp.reset_index(drop=True)).transform('sum').to_numpy()
    masks={'single':large&(large_count==1),'few':large&(large_count>=2)&(large_count<=5),
           'many':large&(large_count>=6),'rest':~large}
    assert sum(mask.astype(int) for mask in masks.values()).min()==1
    assert sum(mask.astype(int) for mask in masks.values()).max()==1
    summary=dict(qlike=qlike,level=time[0],between_tp=time[1],within_tp=time[2],
                 between_ticker=papers[1],within_ticker=papers[2])
    table=pd.DataFrame({'ticker':frame.ticker.to_numpy()})
    for key,mask in masks.items():
        summary[key]=float(np.dot(w,ell*mask));summary[key+'_n']=int(mask.sum())
        table[key]=w*ell*mask
    np.testing.assert_allclose(sum(summary[key] for key in masks),qlike,rtol=2e-12,atol=2e-13)
    summary['div_share']=float(np.dot(w,ell*(frame.D.to_numpy()>0))/qlike) if 'D' in frame else np.nan
    table=table.groupby('ticker')[list(masks)].sum()
    for key in masks:np.testing.assert_allclose(table[key].sum(),summary[key],rtol=2e-12,atol=2e-13)
    return summary,table


def latest_source(boundary):
    for source in range(boundary,0,-1):
        if list((DATA/f'krug_{source}').glob('H*_T2019_h1.parquet')):
            return source
    raise AssertionError('No published forecast round before boundary')


def audit(boundary):
    source=latest_source(boundary);directory=DOC/f'review_{boundary}'
    summary=pd.read_csv(directory/'SUMMARY.csv').set_index(['h','rule']).sort_index()
    papers=pd.read_csv(directory/'PAPERS.csv').set_index(['h','rule','ticker']).sort_index()
    register=pd.read_csv(directory/'REGISTER.csv')
    expected=[];paper_count=0;maximum=0.
    for path in sorted((DATA/f'krug_{source}').glob('H*_T2019_h*.parquet')):
        rule,suffix=path.stem.rsplit('_T2019_h',1);h=int(suffix)
        assert h in (1,5,22)
        frame=read_forecast(path,source).reset_index(drop=True)
        own,by_paper=calculations(frame,rule);key=(h,rule);stored=summary.loc[key]
        assert int(stored['round'])==boundary and int(stored.source)==source
        for column,value in own.items():
            if column.endswith('_n'):assert stored[column]==value
            else:
                np.testing.assert_allclose(value,stored[column],rtol=2e-12,atol=2e-13,err_msg=str((key,column)))
                maximum=max(maximum,abs(value-stored[column]))
        saved=papers.loc[key].sort_index()
        pd.testing.assert_index_equal(by_paper.index,saved.index)
        np.testing.assert_allclose(by_paper.to_numpy(),saved[by_paper.columns].to_numpy(),rtol=2e-12,atol=2e-13)
        expected.append(key);paper_count+=len(by_paper)
    assert len(summary)==len(expected) and set(summary.index)==set(expected)
    assert len(papers)==paper_count
    assert len(register)==1
    row=register.iloc[0]
    assert int(row['round'])==boundary and int(row.source)==source and row.period=='T2019'
    assert int(row.decompositions)==len(expected) and int(row.paper_rows)==paper_count
    assert int(row.new_forecasts)==0
    result=dict(boundary=boundary,source=source,decompositions=len(expected),paper_rows=paper_count,
                new_forecasts=0,maximum_scalar_difference=maximum,status='PASS')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('boundary',type=int)
    audit(parser.parse_args().boundary)
