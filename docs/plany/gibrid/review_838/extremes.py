"""Independent fixed daily extremes and private-session target alignment."""
from pathlib import Path
import sys,json,datetime as dt
import numpy as np
import pandas as pd
from input_verify import physical
BASE=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parents[2]))
REFS=('XP','T0','C_J','L_J','D','R','F835','V837','N','A','K')

def main():
    assert json.loads((OUT/'quality_validation.json').read_text())['passed']
    from models_v2.gl3v.gibrid.screen591 import source
    rows=[]
    for tag,year in [('full',2016),('T2019',2018)]:
        frame=source(f'{year}-12-31');block=str(year)
        for h in (1,5,22):
            with np.load(BASE/f'early_838/{tag}_{block}_{h}.npz') as a,np.load(BASE/f'early_828/evaluate_{tag}_{block}_{h}.npz') as old,np.load(BASE/f'early_835/{tag}_{block}_{h}.npz') as p835,np.load(BASE/f'early_837/{tag}_{block}_{h}.npz') as p837:
                s=a['query_s'];_,dates=physical(frame,a['names'],s);dates=dates[:,:,(1,5,22).index(h)]
                y=old['y'];valid=y>0;w=np.broadcast_to(1/(17*valid.sum(0)),y.shape)
                candidate=a['forecasts'][2];refs={key:old[key] for key in ('XP','T0','C_J','L_J','D','R')}
                refs.update(F835=p835['forecasts'][1],V837=p837['forecasts'][2],N=a['forecasts'][0],A=a['forecasts'][1],K=a['forecasts'][3])
                for ref in REFS:
                    r=y[valid]/refs[ref][valid];q=y[valid]/candidate[valid];gain=np.zeros_like(y);gain[valid]=w[valid]*(r-q+np.log(q/r))
                    daily=pd.DataFrame(dict(date=s.astype(str),gain=gain.sum(1)))
                    for tail,ascending in [('best',False),('worst',True)]:
                        for rank,(_,row) in enumerate(daily.sort_values('gain',ascending=ascending).head(5).iterrows(),1):
                            position=int(np.flatnonzero(s.astype(str)==row.date)[0]);origin=dt.date.fromisoformat(row.date);cut=origin-dt.timedelta(days=2)
                            vintage=cut-dt.timedelta(days=(cut.weekday()-4)%7)
                            assert str(a['query_source_vintage'][position])==str(vintage)
                            known=dates[position][~np.isnat(dates[position])]
                            if len(known):
                                unique,counts=np.unique(known,return_counts=True);mode=str(unique[counts.argmax()]);n=int(counts.max());m=len(unique)
                            else:mode='';n=m=0
                            rows.append(dict(branch=tag,block=block,h=h,control=ref,tail=tail,rank=rank,date=row.date,gain=float(row.gain),source_vintage=str(vintage),
                              target_mode=mode,target_mode_names=n,target_unique_dates=m,target_known_names=len(known)))
    keys=['branch','block','h','control','tail','rank'];own=pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
    actual=pd.read_csv(BASE/'deep_838/daily_extremes.csv',dtype={'block':str},keep_default_na=False).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(own[actual.columns],actual,check_dtype=False,atol=1.e-11,rtol=0);assert len(rows)==660
    selected=own[(own.branch=='T2019')&(own.control=='V837')&(own['tail']=='best')&(own['rank']==1)].sort_values('h')
    assert selected.date.tolist()==['2018-04-06','2018-04-02','2018-03-07']
    assert selected.target_mode.eq('2018-04-09').all() and selected.target_mode_names.eq(17).all() and selected.target_unique_dates.eq(1).all()
    result=dict(passed=True,rows=660,raw_personal_calendar=True,independent_daily_gains=True,same_target_episode=selected.to_dict('records'),new_forecasts=False)
    (OUT/'extremes_validation.json').write_text(json.dumps(result,indent=2)+'\n');print('PASS 660 extremes/source/target alignment; best V837 across h shares 2018-04-09 target17/17')

if __name__=='__main__':main()
