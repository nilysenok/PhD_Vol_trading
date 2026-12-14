"""Independent diagnostic convex envelopes, never oracle forecasts or weights."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[4]
DOC=REPO/'docs/plany/gibrid/review_180';DATA=REPO/'data/regen/gl3v_gibrid'
KEY=['ticker','date','tp','rv']
COLUMNS=['lower','under','over','under_share','over_share']


def losses(rv,low,high):
    rv=np.asarray(rv,float);low=np.asarray(low,float);high=np.asarray(high,float)
    assert np.isfinite(rv).all() and np.all(rv>0)
    assert np.isfinite(low).all() and np.all(low>0) and np.isfinite(high).all() and np.all(high>=low)
    # under means the complete forecast interval underpredicts RV.
    under=rv>high;over=rv<low
    logratio=np.zeros(len(rv))
    logratio[under]=np.log(rv[under])-np.log(high[under])
    logratio[over]=np.log(rv[over])-np.log(low[over])
    loss=np.expm1(logratio)-logratio
    return pd.DataFrame({'lower':loss,'under':loss*under,'over':loss*over,
                         'under_share':under.astype(float),'over_share':over.astype(float)})


def aggregate(keys,values):
    assert keys.ticker.nunique()==17
    p=values.copy();p['ticker']=keys.ticker.to_numpy()
    # Every paper row is its contribution to the final M17, including shares.
    papers=p.groupby('ticker')[COLUMNS].mean()/17
    return papers.sum(),papers


def selftest():
    v=losses([.5,2.,4.],[1.,1.,1.],[3.,3.,3.])
    np.testing.assert_allclose(v.lower,[.5-1-np.log(.5),0,4/3-1-np.log(4/3)],atol=1e-15)
    np.testing.assert_array_equal(v.under_share,[0,0,1]);np.testing.assert_array_equal(v.over_share,[1,0,0])
    keys=pd.DataFrame({'ticker':['A','A']+[f'B{i}' for i in range(16)]})
    values=losses([4,4]+[2]*16,np.ones(18),np.full(18,3.))
    total,papers=aggregate(keys,values)
    np.testing.assert_allclose(total.under_share,1/17,atol=1e-16)
    np.testing.assert_allclose(papers.loc['A','lower'],(4/3-1-np.log(4/3))/17,atol=1e-16)
    assert total.under_share!=2/18
    print('PASS analytic interval optimum, direction labels, unequal-paper M17 and 1/17 contributions',flush=True)


def bounds(period,h):
    reference=pd.read_parquet(DATA/f'krug_152/H152_P22_{period}_h{h}.parquet',columns=KEY)
    reference=reference.sort_values(['ticker','date']).reset_index(drop=True)
    assert not reference.duplicated(['ticker','date']).any()
    if period=='full':assert reference.date.dt.year.between(2017,2025).all()
    elif period=='T2019':assert reference.date.dt.year.eq(2019).all()
    else:
        assert reference.date.max()<=pd.Timestamp('2026-02-03')
        assert reference.tp.max()<=pd.Timestamp('2026-02-03')
    assert reference.date.lt(reference.tp).all()
    extrema={start:[np.full(len(reference),np.inf),np.zeros(len(reference)),0] for start in (147,150)}
    for n in range(147,183):
        files=sorted((DATA/f'krug_{n}').glob(f'H{n}_*_{period}_h{h}.parquet'))
        assert len(files)==3,(n,period,h,len(files))
        for path in files:
            name=path.stem.rsplit(f'_{period}_h',1)[0]
            p=pd.read_parquet(path,columns=KEY+[name]).sort_values(['ticker','date']).reset_index(drop=True)
            pd.testing.assert_frame_equal(p[KEY],reference,check_exact=True)
            f=p[name].to_numpy(float);assert np.isfinite(f).all() and np.all(f>0)
            for start in (147,150):
                if n>=start:
                    low,high,count=extrema[start]
                    np.minimum(low,f,out=low);np.maximum(high,f,out=high);extrema[start][2]=count+1
    assert extrema[147][2]==108 and extrema[150][2]==99
    assert np.all(extrema[147][0]<=extrema[150][0]) and np.all(extrema[147][1]>=extrema[150][1])
    return reference,extrema


def audit():
    selftest()
    summary=pd.read_csv(DOC/'ENVELOPE.csv').set_index(['start','period','h'])
    papers=pd.read_csv(DOC/'ENVELOPE_PAPERS.csv').set_index(['start','period','h','ticker'])
    assert len(summary)==18 and summary.index.is_unique
    assert len(papers)==306 and papers.index.is_unique
    expected=set();maximum=0.;source_files=0;cells=0
    for period in ('full','T2019','extended'):
        for h in (1,5,22):
            keys,extrema=bounds(period,h);source_files+=108
            for start in (147,150):
                low,high,count=extrema[start];values=losses(keys.rv,low,high)
                own,by_paper=aggregate(keys,values);key=(start,period,h);expected.add(key)
                row=summary.loc[key];assert row['rules']==count
                np.testing.assert_allclose(own[COLUMNS],row[COLUMNS],rtol=1e-12,atol=1e-13)
                saved=papers.xs(key,level=('start','period','h')).sort_index()
                pd.testing.assert_index_equal(by_paper.index,saved.index)
                assert saved.rules.eq(count).all()
                np.testing.assert_allclose(by_paper[COLUMNS],saved[COLUMNS],rtol=1e-12,atol=1e-13)
                np.testing.assert_allclose(saved[COLUMNS].sum(),row[COLUMNS],rtol=1e-12,atol=1e-13)
                np.testing.assert_allclose(own['under']+own['over'],own['lower'],rtol=1e-13,atol=1e-14)
                maximum=max(maximum,float(np.max(abs(own[COLUMNS].to_numpy()-row[COLUMNS].to_numpy()))))
                cells+=len(keys)*count
            assert summary.loc[(147,period,h),'lower']<=summary.loc[(150,period,h),'lower']+1e-13
            print('PASS envelopes',period,h,flush=True)
    assert set(summary.index)==expected
    register=pd.read_csv(DOC/'ENVELOPE_REGISTER.csv');assert len(register)==1
    assert register.iloc[0].to_dict()==dict(diagnostics=18,papers=306,new_forecasts=0)
    result=dict(status='PASS',diagnostics=18,papers=306,unique_source_files=source_files,
        key_goal_member_row_checks=cells,maximum_summary_difference=maximum,new_forecasts=0)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':audit()
