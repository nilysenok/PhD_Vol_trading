"""K596 strict path support, zero signs, coefficients and metadata certificates."""
from pathlib import Path
import csv,io,gzip
import numpy as np,pandas as pd
import restore593 as restore,inputs593 as inp,core593 as core
R=inp.ROOT;P=R/'proverka';KEY=['branch','block','h','rule'];MAPP={'test':'T2019','full':'full'}
def run():
 # Path geometry is independent of targets and is checked before downstream summaries.
 ref=pd.read_csv(R/'early_593/paths.csv.gz',float_precision='round_trip');own=[]
 for year,branch in [(2016,'full'),(2018,'T2019')]:
  x=pd.read_csv(P/f'states593_{year}.csv',float_precision='round_trip');x['branch']=branch;own.append(x)
 a=pd.concat(own).set_index(['branch','ticker','day']).sort_index();b=ref.set_index(['branch','ticker','day']).sort_index();pd.testing.assert_index_equal(a.index,b.index)
 good=b.reason.eq('ok');np.testing.assert_array_equal(a.geometry,good)
 for i in range(26):
  x=a.loc[good,f'x{i}'].to_numpy();y=b.loc[good,f'x{i}'].to_numpy();np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-11)
  if i>=20:np.testing.assert_array_equal(x==0,y==0);np.testing.assert_array_equal(np.sign(x),np.sign(y))
 print('PASS path dates, geometry reasons and exact contrast zeros/signs',len(a),flush=True)
 params=pd.read_csv(P/'params593.csv',float_precision='round_trip');params.branch=params.branch.map(MAPP);params['block']=params.cut.map(lambda s:str(pd.Period(pd.Timestamp(s),freq='Q')))
 reference=pd.read_csv(R/'early_593/params.csv',float_precision='round_trip');reference['cut']=reference.block.map(lambda s: str((pd.Period(s,freq='Q').start_time if 'Q' in s else pd.Timestamp(s+'-01-01')).date()))
 keys=['branch','cut','h','rule'];a=params.set_index(keys).sort_index();b=reference.set_index(keys).sort_index();pd.testing.assert_index_equal(a.index,b.index);assert a.norm.le(1e-9).all() and b.norm.le(1e-9).all();np.testing.assert_array_equal(a.n,b.n);np.testing.assert_array_equal(a.last_tp.fillna(''),b['last'].fillna(''))
 maxdiff=0.;maxratio=0.
 for i in range(25):
  col=f'b{i}';x=a[col].to_numpy();y=b[col].to_numpy();np.testing.assert_array_equal(np.isnan(x),np.isnan(y));bound=(a.norm.to_numpy()+b.norm.to_numpy())/22+1e-11*(1+abs(y));bad=abs(x-y)>bound;assert not bad.any(),(col,a.index[np.flatnonzero(bad)[0]])
  if np.isfinite(x).any():maxdiff=max(maxdiff,float(np.nanmax(abs(x-y))));maxratio=max(maxratio,float(np.nanmax(abs(x-y)/bound)))
 print('PASS432 fitted solutions, source norms<=1e-9; strong-convex coordinate bound; maxdiff',maxdiff,'maxratio',maxratio,flush=True)
 # Support has training counts and counts on all hypothetical requests.
 support=pd.read_csv(P/'support593.csv');support.branch=support.branch.map(MAPP);support=support[support.rule.isin(['L1','D1','L2','D2','L3','D3'])]
 nz=pd.read_csv(P/'nz593.csv');nz.branch=nz.branch.map(MAPP)
 support['cut']=support.block.map(lambda s:str((pd.Period(s,freq='Q').start_time if 'Q' in s else pd.Timestamp(s+'-01-01')).date()))
 own=support.merge(nz,on=['branch','cut','h','rule','ticker'],suffixes=('_requests','_train'),validate='many_to_one');own=own.set_index(KEY+['ticker']).sort_index();target=pd.read_csv(R/'early_593/support.csv').set_index(KEY+['ticker']).sort_index();pd.testing.assert_index_equal(own.index,target.index)
 for left,right in [('n_train','n'),('nz','nz'),('supported','requested'),('use','nonzero'),('changed','changed')]:np.testing.assert_array_equal(own[left],target[right],err_msg=right)
 print('PASS5508 support records including exact changed, training nz and hypothetical support',flush=True)
 groups=pd.read_csv(P/'groups593.csv',dtype={'key':str},float_precision='round_trip');groups.branch=groups.branch.map(MAPP);groups=groups[groups.axis.ne('month_t')];groups.axis=groups.axis.replace({'month_s':'month'});groups=groups.set_index(KEY+['axis','key']).sort_index();actual=pd.read_csv(R/'early_593/groups.csv',dtype={'key':str},float_precision='round_trip').set_index(KEY+['axis','key']).sort_index();pd.testing.assert_index_equal(groups.index,actual.index);np.testing.assert_array_equal(groups.n,actual.n);np.testing.assert_allclose(groups.dq,actual.dq,rtol=1e-10,atol=1e-11);print('PASS1656 registered annual groups; unregistered month_tp kept separately and unused',flush=True)
 # Only the required B rows are imported from the earlier experiment.
 with (R/'early_591/ledger.csv').open() as f:
  old=[row for row in csv.DictReader(f) if row['rule']=='B']
 old=pd.DataFrame(old).astype({'h':int,'n':int,'zeros':int,'days':int,'loss':float,'rmse':float,'mae':float}).set_index(['branch','block','h']);now=pd.read_csv(R/'early_593/ledger.csv',float_precision='round_trip');now=now[now.rule.eq('B')].set_index(['branch','block','h']);pd.testing.assert_index_equal(old.sort_index().index,now.sort_index().index)
 for col in ['n','zeros','days']:np.testing.assert_array_equal(old.sort_index()[col],now.sort_index()[col])
 for col in ['loss','rmse','mae']:np.testing.assert_allclose(old.sort_index()[col],now.sort_index()[col],rtol=1e-10,atol=1e-11)
 print('PASS all54 B/count/metric records against591, no evaluation outcomes',flush=True)
if __name__=='__main__':run()
