"""Registered audit499 failure localization, no alternative forecast selection."""
import krugi498_500 as a
import numpy as np
import pandas as pd
p=a.source.stream('full',1);f=pd.read_parquet(a.DATA/'krug_480/H480_P22_full_h1.parquet',columns=['x1','x2','x3']);x=f.to_numpy();B,b=a.regression(p,x,499,5)
saved=pd.read_parquet(a.DATA/'krug_499/H499_P5_full_h1.parquet');s=saved[['b1','b2','b3']].to_numpy();difference=abs(b-s);bad=~np.isclose(b,s,rtol=1e-12,atol=1e-14);ix=np.flatnonzero(bad.any(axis=1));maximum=np.unravel_index(difference.argmax(),difference.shape)[0]
for i in [ix[0],maximum]:
 print('KEY',p.iloc[i][['ticker','date','tp']].to_dict(),flush=True);print('own',b[i],flush=True);print('saved',s[i],flush=True);print('delta',b[i]-s[i],flush=True)
start=p.iloc[ix[0]].date.to_period('Q').start_time;mask=p.tp.lt(start).to_numpy();R=(p.C*p.M*(p.w*p.f_harj+(1-p.w)*p.L)).to_numpy();T=(p.C*p.D).to_numpy();rv=p.rv.to_numpy();weights=a.market_weights(p.ticker.to_numpy()[mask]);trace=[];common=a.fit(x[mask],R[mask],T[mask],rv[mask],weights,np.zeros(3),17,6,trace)
print('FIRST_QUARTER',start,'common',common,'trace',trace,flush=True)
pd.DataFrame(dict(ticker=p.ticker,date=p.date,own1=b[:,0],own2=b[:,1],own3=b[:,2],saved1=s[:,0],saved2=s[:,1],saved3=s[:,2])).loc[bad.any(axis=1)].to_csv(a.ROOT/'proverka/FAIL_499_BETA.csv',index=False)
