"""Compare only registered T0 axes and early windows with own raw recomputation."""
import audit as a
import pandas as pd
import numpy as np


def main():
    own=pd.read_csv(a.OUT/'AXIS.csv')
    saved=pd.read_csv(a.OUT.parents[1]/'calendar/axes.csv')
    index=['period','h','ticker']
    p=own.query("source=='H152' and axis=='individual' and ticker!='ALL'").set_index(index)
    union=own.query("source=='H152' and axis=='union' and ticker!='ALL'").set_index(index)
    saved=saved.set_index(index).sort_index();p=p.sort_index();union=union.sort_index()
    assert saved.index.equals(p.index)
    columns={'n':'n','weekend':'weekend_targets','year_change':'year_crossings','shortest':'days_min','longest':'days_max','last':'max_date','last_tp':'max_tp','personal_bad':'tp_mismatch','actual_bad':'rv_mismatch','actual_max':'max_abs_rv_diff','total_same':'sum_matches','average_same':'mean_matches'}
    for theirs,ours in columns.items():
        if theirs in ('last','last_tp'):assert (pd.to_datetime(saved[theirs])==pd.to_datetime(p[ours])).all(),theirs
        else:np.testing.assert_allclose(saved[theirs],p[ours],rtol=0,atol=0,err_msg=theirs)
    np.testing.assert_array_equal(saved.market_bad,union.tp_mismatch)
    for col in ('formula_bad','frozen_bad','frozen_y_bad','frozen_k_bad','frozen_l_bad'):
        assert saved[col].eq(0).all(),col
    assert saved.formula_max.le(1e-12).all()
    for col in ('frozen_y_max','frozen_k_max','frozen_l_max'):assert saved[col].eq(0).all(),col
    raw=a.read(a.PRICE,['ticker','date','rv'],False)
    rows=[]
    intervals=[(2014,2015),(2016,2016),(2014,2017),(2018,2018)]
    for h in (1,5,22):
        for ticker,r in raw.groupby('ticker'):
            tp=r.date.shift(-h);target=r.rv.shift(-h)
            for start,end in intervals:
                origin=r.date.dt.year.between(start,end)
                inside=tp.dt.year.between(start,end)
                rows.append(dict(h=h,start=start,end=end,ticker=ticker,n=int(origin.sum()),cross=int((origin&~inside).sum()),eligible=int((origin&inside).sum()),zero=int((origin&inside&target.eq(0)).sum())))
    independent=pd.DataFrame(rows).set_index(['h','start','end','ticker']).sort_index()
    parent=pd.read_csv(a.OUT.parents[1]/'calendar/history.csv').set_index(independent.index.names).sort_index()
    pd.testing.assert_frame_equal(independent,parent,check_dtype=False)
    independent.to_csv(a.OUT/'RAW_HISTORY.csv')
    print('PASS T0: 153 axes, 204 raw early windows, exact counts and facts; forecast identity tolerance 1e-12')


if __name__=='__main__':main()
