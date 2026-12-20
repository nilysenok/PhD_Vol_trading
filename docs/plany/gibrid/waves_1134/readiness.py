"""Reconcile opportunity bounds without claiming further forecast issues."""
import pandas as pd
import numpy as np
from .audit import HERE


def main():
    data=pd.read_csv(HERE/'target_limits.csv',float_precision='round_trip')
    k=['kind','source','h','branch']
    assert len(data)==2700 and not data.duplicated(k+['block']).any()
    assert data.error.max()<1e-11 and (data.high>=data.low-1e-12).all()
    assert (data.possible==(data.low<=1e-10)).all()
    assert (data.eligible<=data.cells).all()
    assert (data.groupby(['branch','block'])[['eligible','cells']].nunique()==1).all().all()
    assert len(data.groupby(['branch','block']))==18
    numeric=data[['low','high','error']].to_numpy()
    assert np.isfinite(numeric).all()
    print('Coverage by branch including repeated periods')
    print(data.drop_duplicates(['branch','block']).groupby('branch')[['eligible','cells']].sum())
    print('Interval width', (data.high-data.low).max(), 'arithmetic',data.error.max(),
          'borderline',((data.low<=1e-10)&(data.high>=-1e-10)).sum())
    for name,val in [('optimistic',data.possible),('strict',data.high < -1e-10)]:
        q=data.block.str.contains('Q')
        b=data.assign(value=val)
        tab=b[q].groupby(k).value.sum().to_frame('q')
        tab['year']=b[~q].set_index(k).value
        tab['met']=tab.q>=np.where(tab.index.get_level_values('branch')=='full',3,9)
        tab['ok']=tab.met&(tab.year==1)
        assert len(tab)==300
        print(name,tab.groupby(['kind','branch','h']).agg({'q':'max','met':'sum','year':'sum','ok':'sum'}))
        print('Both branches',tab.groupby(k[:3]).ok.min().groupby(['kind','h']).sum())
        print('All horizons',tab.groupby(k[:2]).ok.min().sum())
    # A witness for the larger family: either use personal intercepts alone
    # or set them all to zero. This supplies a feasible point, not an optimum.
    bounds=pd.read_csv(HERE/'bounds.csv',float_precision='round_trip')
    k=['branch','block','h']
    v=bounds[(bounds['round']==1281)&(bounds.partition=='name')][k+['limit_gap']]
    assert len(v)==54
    d=data.merge(v,on=k,validate='many_to_one')
    d['witness']=np.minimum(d.high,d.limit_gap)<-1e-10
    q=d.block.str.contains('Q')
    cols=['kind','source','h','branch']
    by=d[q].groupby(cols).witness.sum()
    annual=d[~q].set_index(cols).witness
    ok=(by>=np.where(by.index.get_level_values('branch')=='full',3,9))&annual.reindex(by.index)
    count=ok.groupby(cols[:3]).min().groupby(['kind','h']).sum()
    print('Larger family, sufficient constructions',count)
    assert count.tolist()==[1,25,25,1,25,25]
    assert ok.groupby(cols[:2]).min().sum()==2
    print('PASS target opportunity only, no forecast round counted')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    main()
