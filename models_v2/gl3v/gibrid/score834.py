"""K837 calibration observability statistics after independent schedule admission."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT
from .train832 import inputs
from .screen832 import EXPECTED
from . import betting834 as betting

OUT=ROOT/'early_834'


def main():
    repo=ROOT.parents[2]
    assert repo.name=='PhD_Vol_trading_gl3v_gibrid'
    assert subprocess.check_output(['git','branch','--show-current'],cwd=repo).strip()==b'gl3-v-gibrid'
    for path in (ROOT/'kartochki/K837_krug834.md',Path(__file__).resolve(),Path(betting.__file__).resolve()):
        committed=subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(repo))],cwd=repo)
        assert committed.strip()==path.read_bytes().strip()
    validation=json.loads((ROOT/'review_834/support_validation.json').read_text())
    assert validation['passed']
    assert json.loads((ROOT/'deep_834/synthetic.json').read_text())['passed']
    assert not (OUT/'statistics.csv').exists()
    cohorts=pd.read_csv(OUT/'cohorts.csv',keep_default_na=False)
    assert len(cohorts.groupby(['branch','start','h']))==18
    cache={}
    for tag,yr in [('full',2016),('T2019',2018)]:
        assert sha256((ROOT/f'early_830/prefix_{tag}.npz').read_bytes()).hexdigest()==EXPECTED[tag]
        cache[tag]=inputs(tag,yr)
    stats=[];capital_rows=[];summary=[]
    for (tag,start,h),table in cohorts.groupby(['branch','start','h'],sort=True):
        state=betting.Capital();data,f,blocks,_=cache[tag];k=(1,5,22).index(h)
        process=[]
        for row in table.sort_values('attempt').itertuples():
            record=dict(branch=tag,start=start,h=h,attempt=row.attempt,origin=row.origin,
                        receipt=row.receipt,available_from=row.available_from,status=row.status)
            if row.status=='VALID':
                pos=int(row.position);assert str(data['s'][pos])==row.origin
                own=np.flatnonzero(data['ok'][pos]);assert len(own)==row.names
                target=data['v'][pos,own,k]
                assert not np.isnat(target).any() and str(target.max())==row.receipt
                assert np.all(target>data['s'][pos])
                y=data['y'][pos,own,k];assert np.isfinite(y).all() and (y>0).all()
                r=y/f[pos,own,k]
                m=float(r.mean())
                result=state.step('VALID',m)
                loge=float(result['log_e'])
                record.update(m=m,checked=1,log_e=loge,alarm=int(result['alarm']))
                for j,lam in enumerate(betting.LAMBDAS):
                    capital_rows.append(dict(branch=tag,start=start,h=h,attempt=row.attempt,
                                             lambda_=float(lam),log_s=float(state.log_s[j])))
            else:
                result=state.step(row.status)
                assert not result['checked'] and not result['alarm']
                record.update(m='',checked=0,log_e=-np.inf if row.status=='KILLED_RAW' else '',alarm=0)
            process.append(record);stats.append(record)
        valid=[r for r in process if r['checked']]
        hits=[r for r in valid if r['alarm']]
        first=hits[0] if hits else None
        persistence='NO_ALARM';future_mean='';positive=''
        if first is not None:
            after=[r for r in process if r['attempt']>first['attempt']][:3]
            if len(after)==3 and all(r['checked'] for r in after):
                persistence='THREE_SETTLED';future_mean=float(np.mean([r['m'] for r in after]))
                positive=sum(r['m']>1 for r in after)
            else:persistence='INSUFFICIENT_OR_CENSORED'
        summary.append(dict(branch=tag,start=start,h=h,valid=len(valid),terminal=process[-1]['status'],
            max_log_e=max([0.]+[r['log_e'] for r in valid]),
            first_alarm_receipt=first['receipt'] if first else '',
            first_alarm_available_from=first['available_from'] if first else '',
            persistence=persistence,next3_mean=future_mean,next3_positive=positive))
    for name,rows in [('statistics',stats),('capital',capital_rows),('alarms',summary)]:
        with (OUT/(name+'.csv')).open('xb') as f:f.write(pd.DataFrame(rows).to_csv(index=False).encode())
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':main()
