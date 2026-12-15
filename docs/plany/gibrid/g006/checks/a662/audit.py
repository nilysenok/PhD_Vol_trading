"""Independent A662-A; no author implementation import."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
KEY=['branch','block','s','ticker']
NUM=['total','active','g','a','r','z','w']
def aggregate(df, extra):
    z=df.copy()
    z['total']=1
    z['active']=z.ready661.astype('int64')
    for k in ['g','a','r','z','w']:
        z[k]=((z[k]!=0)&z.ready661).astype('int64')
    keys=['branch','block','ready']+extra
    return z.groupby(keys,sort=True,dropna=False)[NUM].sum().reset_index()
def synthetic():
    z=pd.DataFrame(dict(branch=['X']*3,block=['Q']*3,ticker=['A','A','B'],
        ready=[0,1,1],ready661=[True,True,False],second=[1,1,2],
        g=[0.,1.,3.],a=[1.,0.,4.],r=[0.,0.,1.],z=[1.,0.,3.],w=[0.,1.,4.]))
    v=aggregate(z,[])
    assert v.total.sum()==3 and v.active.sum()==2
    assert v.g.sum()==1 and v.a.sum()==1 and v.r.sum()==0
    assert v.z.sum()==1 and v.w.sum()==1
    assert aggregate(z,['ticker']).total.sum()==3
    assert aggregate(z,['second']).total.sum()==3
    assert int(1419933600)%86400==36000
    assert (-1 if -1<0 else -1%86400)==-1
    assert np.sign(0.)==0 and np.sign(-1.)*np.sign(2.)==-1
    print('SYNTHETIC PASS: grouping, inactive masking, exact zero, timestamp modulo')
def run():
    synthetic()
    names=['graph661.csv','graph662.csv','opened661.csv','opened662.csv']
    sources={n:hashlib.sha256((BASE/'proverka'/n).read_bytes()).hexdigest() for n in names}
    read=lambda n:pd.read_csv(BASE/'proverka'/n,float_precision='round_trip',
        keep_default_na=False,dtype={'branch':str,'block':str,'s':str,'ticker':str})
    g1,g2=read(names[0]),read(names[1])
    o1,o2=read(names[2]),read(names[3])
    assert not g1.duplicated(KEY).any() and not g2.duplicated(KEY).any()
    dk=['branch','block','s']
    assert not o1.duplicated(dk).any() and not o2.duplicated(dk).any()
    dates=o1.merge(o2,on=dk,how='outer',validate='one_to_one',indicator=True,suffixes=('1','2'))
    assert dates._merge.eq('both').all() and dates.d1.eq(dates.d2).all()
    z=g1.merge(g2[KEY+['ready','start']],on=KEY,how='outer',validate='one_to_one',
        indicator=True,suffixes=('661','662'))
    assert z._merge.eq('both').all()
    z=z.merge(dates[dk+['d1']],on=dk,how='left',validate='many_to_one')
    assert z.d1.notna().all()
    assert z.ready661.isin([0,1]).all() and z.ready662.isin([0,1]).all()
    z.ready661=z.ready661.astype(bool)
    z['ready']=z.ready662.astype('int64')
    assert not ((z.ready==1)&~z.ready661).any()
    active=z[z.ready661]
    for k in ['g','a','r','z','w']:
        assert np.isfinite(active[k]).all()
    expected=np.sign(active.g)*np.sign(active.a)
    assert np.array_equal(expected.to_numpy(),active.W4.to_numpy())
    assert np.isfinite(z.start).all() and (z.start==np.floor(z.start)).all()
    assert z.start.ge(-1).all()
    assert not (z.start.eq(-1)&z.ready661).any()
    z['second']=np.where(z.start.eq(-1),-1,z.start.astype('int64')%86400).astype('int64')
    stats={}
    for name,extra in [('block',[]),('ticker',['ticker']),('second',['second'])]:
        out=aggregate(z,extra)
        out.to_csv(HERE/(name+'.csv'),index=False)
        assert out.total.sum()==len(z)
        assert out.active.sum()==int(z.ready661.sum())
        stats[name]={'rows':len(out),'sha256':hashlib.sha256((HERE/(name+'.csv')).read_bytes()).hexdigest()}
    frozen={'inputs':sources,'rows':len(z),'day_rows':len(dates),
        'blocks':z[['branch','block']].drop_duplicates().shape[0],
        'tickers':int(z.ticker.nunique()),'ready661':int(z.ready661.sum()),
        'ready662':int(z.ready.sum()),'sign_checks':len(active),'outputs':stats}
    (HERE/'FROZEN.json').write_text(json.dumps(frozen,indent=2,sort_keys=True)+'\n')
    print(json.dumps(frozen,indent=2,sort_keys=True))
if __name__=='__main__':run()
