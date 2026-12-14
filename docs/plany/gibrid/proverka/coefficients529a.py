"""K532A paragraph 11, registered parameters only. No test-period scores."""
import hashlib
from pathlib import Path
import krug529 as k
from krug529 import ROOT,np,pd

SOURCE=ROOT/'g006/precision529a/coefficients.csv'
TABLE=ROOT/'proverka/COEFFICIENTS_529A.csv'
KEYS=['period','h','cut']
PERIODS={'full':('2017Q1','2025Q4'),'T2019':('2019Q1','2019Q4'),'extended':('2017Q1','2026Q1')}


def audit():
    digest=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    d=pd.read_csv(SOURCE,float_precision='round_trip')
    assert set(d.columns)==set(KEYS+['original','refined'])
    assert not d.duplicated(KEYS).any()
    assert np.isfinite(d[['original','refined']]).all().all()
    assert (d[['original','refined']]>0).all().all()
    expected=[]
    for period,(start,end) in PERIODS.items():
        dates=list(pd.period_range(start,end,freq='Q').start_time)
        dates[0]=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
        for h in k.H:
            expected.extend((period,h,t.strftime('%Y-%m-%d')) for t in dates)
    assert set(expected)==set(d[KEYS].itertuples(index=False,name=None))
    d['delta']=(d.refined-d.original).abs()
    print('SHA256',digest,'matched keys',len(d),'changed',d.delta.gt(0.).sum(),flush=True)
    print('Largest absolute change',d.loc[d.delta.idxmax()].to_dict(),flush=True)
    assert (d.delta<=1e-12).all()
    print('PASS paragraph 11 all changes <= 1e-12 absolute',flush=True)
    k.FINAL_APPROVED=True
    d['independent']=[k.registered_model(period,pd.Timestamp(cut))[h][2][2]
                      for period,h,cut in d[KEYS].itertuples(index=False,name=None)]
    d['abs_vs_independent']=(d.refined-d.independent).abs()
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==digest
    d.sort_values(KEYS).to_csv(TABLE,index=False)
    print(d.groupby(['period','h']).agg(n=('cut','size'),changed=('delta',lambda s:int((s>0).sum())),max_change=('delta','max'),max_error=('abs_vs_independent','max')).to_string(),flush=True)
    print('Largest difference vs independent',d.loc[d.abs_vs_independent.idxmax()].to_dict(),flush=True)
    print(d.query("cut=='2021-10-01' and h==1").to_string(index=False,float_format=lambda x:f'{x:.17g}'))
    np.testing.assert_allclose(d.refined,d.independent,rtol=0.,atol=1e-12)
    np.testing.assert_allclose(d.refined,d.independent,rtol=1e-12,atol=1e-14)
    print('PASS refined vs independent. No extra forecasts, losses or test statistics.')


if __name__=='__main__':audit()
