"""Cross-check K525–530 additional matched groups from audited DEEP data only."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
AXES={'year','month','ticker','shock','state'}
KEY=['period','h','axis','key']
DELTA=['dq','dmse','dmae']
REFS={522:'H517_P22',523:'H522_P5',524:'H522_P5',525:'H517_P22',526:'H522_P5',527:'H525_P22'}


def read(n,name):
    return pd.read_csv(ROOT/f'deep_{n}/{name}.csv',dtype={'key':str},float_precision='round_trip')


def audit(n,ref):
    baseline=read(int(ref[1:4]),'GROUPS')
    baseline=baseline.loc[baseline.axis.isin(AXES)&baseline.rule.eq(ref)].set_index(KEY,verify_integrity=True).sort_index()
    current=read(n,'GROUPS')
    actual=read(n,'DELTA_GROUPS')
    assert set(actual.columns)==set(KEY+['rule','ref',*DELTA])
    assert set(actual.ref)=={ref} and set(actual.axis)==AXES
    rules=set(current.rule)
    assert set(actual.rule)==rules=={f'H{n}_P{k}' for k in (5,22,63)}
    total=read(n,'SUMMARY').set_index(['rule','period','h'])
    old=read(int(ref[1:4]),'SUMMARY').set_index(['rule','period','h'])
    maximum=0.
    for rule in sorted(rules):
        q=current[current.rule.eq(rule)&current.axis.isin(AXES)].set_index(KEY,verify_integrity=True).sort_index()
        recorded=actual[actual.rule.eq(rule)].set_index(KEY,verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(q.index,baseline.index)
        pd.testing.assert_index_equal(q.index,recorded.index)
        np.testing.assert_array_equal(q.n,baseline.n)
        delta=q[DELTA]-baseline[DELTA]
        np.testing.assert_allclose(recorded[DELTA],delta,rtol=1e-12,atol=1e-14)
        maximum=max(maximum,abs(recorded[DELTA]-delta).to_numpy().max())
        sums=delta.groupby(['period','h','axis']).sum()
        for (period,h),block in sums.groupby(['period','h']):
            target=total.loc[(rule,period,h),DELTA]-old.loc[(ref,period,h),DELTA]
            np.testing.assert_allclose(block.iloc[0],target,rtol=1e-12,atol=1e-14)
            assert len(block)==5
            np.testing.assert_allclose(block.to_numpy(),np.repeat(block.iloc[:1].to_numpy(),5,axis=0),rtol=1e-12,atol=1e-14)
    print(n,ref,len(actual),'rows',len(DELTA)*len(actual),'cells','max',maximum,flush=True)
    return len(actual)


if __name__=='__main__':
    total=sum(audit(n,ref) for n,ref in REFS.items())
    print('PASS 6 DELTA_GROUPS tables',total,'rows',total*3,'cells; 5 matched axes; same counts, unique keys, totals agree against SUMMARY')
