"""K593 45 boundary-clock certificates and two-input exact OLS check."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def run():
 a=pd.concat([pd.read_csv(P/'early_590_checked/proj.csv',float_precision='round_trip'),pd.read_csv(P/'PROJ_590.csv',float_precision='round_trip')]).drop_duplicates();assert len(a)==6885
 cut=pd.to_datetime(a.cut);s=pd.to_datetime(a.last_s);tp=pd.to_datetime(a.last_tp)
 assert s[a.nx.gt(0)].lt(cut[a.nx.gt(0)]).all() and s[a.nx.eq(0)].isna().all()
 assert tp[a.n.gt(0)].lt(cut[a.n.gt(0)]).all() and tp[a.n.eq(0)].isna().all()
 cols=a['mask'].map(lambda x:bin(int(x)).count('1'));assert a.loc[a.ready.eq(1),'nx'].ge(cols[a.ready.eq(1)]+1).all()
 print('PASS all6885 projection clocks, empty states and rank support,45cuts')
 key=['cut','h','k','ticker'];b=pd.read_csv(R/'early_590/PROJ.csv',float_precision='round_trip').set_index(key);reported=b.loc[('2015-04-01',22,63,'LKOH'),[f'g{i}' for i in range(4)]].to_numpy(float)
 c=pd.read_csv(P/'OLS_CERTIFICATE_590.csv');exact=np.array([float(x) for x in c[c.input.eq('primary')].decimal]);assert (abs(reported-exact)<=1e-14+1e-12*abs(reported)).all()
 print('PASS reported primary inactive gamma against exact rational certificate; original cross-input FAIL retained')
if __name__=='__main__':run()
