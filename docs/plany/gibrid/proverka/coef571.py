"""Independent K574 support and KKT on the 45 authorized evaluation cuts."""
import numpy as np
import pandas as pd
import krug571 as m
from checks571 import kkt
from compare571 import read,COEFF,coef

def main():
    m.FINAL_APPROVED=True
    assert (m.ROOT/'proverka/VERDIKT_EARLY_571.md').exists()
    report=read(m.ROOT/'deep_571/COEF.csv');assert report.cut.nunique()==45
    assert not report.duplicated(COEFF).any()
    history=m.final_history('extended')[1];records=[]
    for cut,part in report.groupby('cut'):
        model=m.fit(history,pd.Timestamp(cut))
        assert len(part)==len(m.TICKERS)*len(m.H)*len(m.K)*3
        for row in part.itertuples():
            job=model[1].get((row.h,row.ticker));key=row.k,row.model
            active=job is not None and key in job['co']
            eligible=0 if job is None else job['available'][row.k]
            assert active==row.active and eligible==row.eligible and model[2][row.h,row.ticker]==row.n
            rec=dict(cut=cut,h=row.h,ticker=row.ticker,k=row.k,model=row.model,active=active,eligible=eligible)
            if active:rec.update(kkt(job['co'][key],row.model,row))
            else:assert np.isnan([getattr(row,'b'+str(j)) for j in range(17)]).all()
            records.append(rec)
        print('KKT571',cut,len(records),flush=True)
    t=pd.DataFrame(records);target=m.ROOT/'proverka/KKT_571.csv'
    if target.exists():pd.testing.assert_frame_equal(t,read(target),check_exact=True)
    else:t.to_csv(target,index=False,mode='x')
    print('PASS final KKT/support',len(t),'active',t.active.sum(),'maxKKT',t.error.max(),'maxorth',t.orthogonality.max(),flush=True)
    # Control sum arithmetic must not alter any coefficient used in the original freeze.
    fields=['c','d','q','prior']+[f'b{i}' for i in range(17)]
    own=pd.DataFrame(m.COEF).drop_duplicates(COEFF).set_index(COEFF).sort_index()
    frozen=pd.concat([read(m.ROOT/'proverka/COEF_571.csv'),read(m.ROOT/'proverka/early_571/coef.csv')],ignore_index=True).drop_duplicates(COEFF).set_index(COEFF).sort_index()
    frozen=frozen.reindex(own.index)
    np.testing.assert_array_equal(own[fields],frozen[fields])
    print('PASS explicit-sum coefficient identity to original freeze',len(own),flush=True)
    coef(m.ROOT/'proverka/COEF_571.csv')
if __name__=='__main__':main()
