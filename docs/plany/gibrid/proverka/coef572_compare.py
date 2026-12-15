"""Compare only registered COEF; same strict component tolerances as forecasts."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]
KEY=['cut','h','ticker','b','k']

def main():
    own=pd.concat([pd.read_csv(R/'proverka/COEF_572.csv',float_precision='round_trip'),pd.read_csv(R/'proverka/early_572/coef.csv',float_precision='round_trip')],ignore_index=True)
    other=pd.read_csv(R/'deep_572/COEF.csv',float_precision='round_trip')
    check_cols=list(other.columns)
    assert not own[check_cols].drop_duplicates().duplicated(KEY).any()
    own=own.drop_duplicates(KEY).set_index(KEY).sort_index();other=other.set_index(KEY,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(own.index,other.index)
    assert len(own)==45*612
    exact={'n','eligible','active','s_count','k_count','n_count'}
    total=0;worst=0.;failed=[]
    for col in other:
        x=own[col].to_numpy(float);y=other[col].to_numpy(float)
        np.testing.assert_array_equal(np.isnan(x),np.isnan(y),err_msg=col)
        valid=np.isfinite(y)
        delta=abs(x-y);lim=np.zeros(len(y)) if col in exact else 1e-14+1e-12*abs(y)
        for i in np.flatnonzero(valid&(delta>lim)):
            failed.append(dict(zip(KEY,own.index[i]),field=col,own=x[i],reported=y[i],delta=delta[i],limit=lim[i]))
        total+=int(valid.sum());worst=max(worst,float(delta[valid].max(initial=0)))
    if failed:
        pd.DataFrame(failed).to_csv(R/'proverka/COEF_EXCEED_572.csv',index=False,mode='x')
        raise AssertionError(f'COEF572 {len(failed)} exceedances')
    print('PASS572 COEF',len(own),'rows,45cuts,finite components',total,'maxdiff',worst)
if __name__=='__main__':main()
