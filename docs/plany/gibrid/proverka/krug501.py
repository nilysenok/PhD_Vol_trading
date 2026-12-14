"""Independent K504 diagnostic class limits. No rowwise boundaries saved."""
from pathlib import Path
import hashlib
import importlib.util
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[4];DOC=ROOT/'docs/plany/gibrid';DATA=ROOT/'data/regen/gl3v_gibrid'
KEY=['ticker','date','tp','rv'];BASE='H152_P22';RULES=('LB501_POOL','LB501_ADD','LB501_BAND')
GOALS={'full':{1:.292,5:.469,22:.678},'T2019':{1:.207,5:.293,22:.310}}
TICKERS={'AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR'}
APPROVED=False

def require_gate():assert APPROVED,'Wait for explicit parent signal after synthetic tests'

def primary(frame):
 assert set(KEY).issubset(frame.columns) and not frame[KEY].isna().any().any()
 assert not frame.duplicated(['ticker','date']).any(),'Duplicate primary key'
 assert set(frame.ticker)==TICKERS and np.isfinite(frame.rv).all() and frame.rv.gt(0).all()
 assert pd.api.types.is_datetime64_any_dtype(frame.date) and pd.api.types.is_datetime64_any_dtype(frame.tp)
 return frame.sort_values(['ticker','date'],kind='stable').reset_index(drop=True)

def aligned(reference,frame,name):
 p=primary(frame);pd.testing.assert_frame_equal(reference[KEY],p[KEY],check_exact=True,check_dtype=False,check_categorical=False)
 values=p[name].to_numpy(dtype=float);assert np.isfinite(values).all() and (values>0).all(),'Invalid procedure prediction'
 return values

def band(base):
 U=base.w.to_numpy()*base.f_harj.to_numpy()+(1-base.w.to_numpy())*base.L.to_numpy();MU=base.M.to_numpy()*U;C=base.C.to_numpy();D=base.D.to_numpy();F0=base[BASE].to_numpy()
 low=C*(MU/2+D);high=C*(2*MU+D);assert np.isfinite(low).all() and np.isfinite(high).all() and (low>0).all() and (high>=low).all();assert (low<=F0).all() and (F0<=high).all(),'Band must contain frozen F0'
 return low,high

def minimum_loss(rv,low,high):
 rv,low,high=np.broadcast_arrays(np.asarray(rv,float),np.asarray(low,float),np.asarray(high,float));assert np.isfinite(rv).all() and (rv>0).all() and np.isfinite(low).all() and (low>0).all();assert not np.isnan(high).any() and np.all(high>=low)
 out=np.zeros(rv.shape);below=rv<low;above=rv>high
 for mask,endpoint in ((below,low),(above,high)):
  z=rv[mask]/endpoint[mask];out[mask]=z-np.log(z)-1
 assert np.isfinite(out).all() and (out>=0).all();return out

def aggregate(frame,values):
 assert len(frame)==len(values);by=pd.Series(values,index=frame.index).groupby(frame.ticker).mean();assert set(by.index)==TICKERS;return by,float(by.mean())

def calculate():
 require_gate();rows=[];papers=[];evidence=[]
 for period in ('full','T2019'):
  for h in (1,5,22):
   cols=KEY+[BASE,'C','M','w','f_harj','L','D'];base=primary(pd.read_parquet(DATA/f'krug_152/{BASE}_{period}_h{h}.parquet',columns=cols));assert base.date.dt.year.between(2017,2025).all() if period=='full' else base.date.dt.year.eq(2019).all()
   F0=base[BASE].to_numpy();assert np.isfinite(F0).all() and (F0>0).all();low=np.full(len(base),np.inf);high=np.full(len(base),-np.inf);chain=hashlib.sha256();count=0
   for n in range(150,501):
    for k in (5,22,63):
     name=f'H{n}_P{k}';path=DATA/f'krug_{n}/{name}_{period}_h{h}.parquet';values=aligned(base,pd.read_parquet(path,columns=KEY+[name]),name);np.minimum(low,values,out=low);np.maximum(high,values,out=high);chain.update(name.encode()+b'\0'+values.astype('<f8',copy=False).tobytes());count+=1
   assert count==1053 and np.isfinite(low).all() and np.isfinite(high).all() and (low<=F0).all() and (F0<=high).all()
   limits=((low,high),(F0,np.full(len(base),np.inf)),band(base));target=GOALS[period][h]
   for name,(left,right) in zip(RULES,limits):
    values=minimum_loss(base.rv.to_numpy(),left,right);by,score=aggregate(base,values)
    rows.append(dict(period=period,h=h,pravilo=name,m17=score,target=target,gap=score-target,blocked=bool(score-target>1e-10),diagnostic_only=True,n=len(base)))
    papers.extend(dict(period=period,h=h,pravilo=name,ticker=ticker,lower_bound=float(value),n=int(base.ticker.eq(ticker).sum())) for ticker,value in by.items())
   evidence.append(dict(period=period,h=h,rows=len(base),procedures=count,sha256_keys=hashlib.sha256(pd.util.hash_pandas_object(base[KEY],index=False).to_numpy().tobytes()).hexdigest(),sha256_procedure_chain=chain.hexdigest(),band_contains_F0=True))
   print('PASS all1053 primary-key sets and positive procedure arrays',period,h,flush=True)
 return pd.DataFrame(rows),pd.DataFrame(papers),pd.DataFrame(evidence)

def central_check(rez):
 import io
 own=rez.rename(columns={'h':'gorizont'}).set_index(['period','gorizont','pravilo']).sort_index()
 for file in ('POPYTKI.csv','OTKRYTIYA.csv'):
  with (DOC/file).open() as stream:
   header=stream.readline();lines=[]
   for line in stream:
    fields=line.split(',',2)
    if len(fields)>1 and fields[1]=='501':lines.append(line)
  selected=pd.read_csv(io.StringIO(header+''.join(lines)));assert len(selected)==18
  idx=pd.MultiIndex.from_frame(selected[['period','gorizont','pravilo']]).sort_values();pd.testing.assert_index_equal(idx,own.index);assert selected.krug.eq(501).all()
  if file=='POPYTKI.csv':
   selected=selected.set_index(['period','gorizont','pravilo']).sort_index();np.testing.assert_allclose(selected.m17,own.m17,rtol=1e-12,atol=1e-13);assert selected.kartochka.eq('K504').all()
  else:assert selected.vid.eq('диагностическая нижняя граница').all()

def check(rez,papers):
 directory=DOC/'krug_501';saved=pd.read_csv(directory/'REZ.csv').set_index(['period','h','pravilo']).sort_index();own=rez.set_index(['period','h','pravilo']).sort_index();pd.testing.assert_index_equal(own.index,saved.index);assert len(own)==18
 for col in ('m17','target','gap'):np.testing.assert_allclose(own[col],saved[col],rtol=1e-12,atol=1e-13,err_msg=col)
 for col in ('blocked','diagnostic_only','n'):np.testing.assert_array_equal(own[col],saved[col],err_msg=col)
 by=papers.set_index(['period','h','pravilo','ticker']).sort_index();other=pd.read_csv(directory/'PO_BUMAGAM.csv').set_index(['period','h','pravilo','ticker']).sort_index();pd.testing.assert_index_equal(by.index,other.index);assert len(by)==306;np.testing.assert_allclose(by.lower_bound,other.lower_bound,rtol=1e-12,atol=1e-13);np.testing.assert_array_equal(by.n,other.n)
 pop=pd.read_csv(directory/'POPYTKI_k501.csv');opened=pd.read_csv(directory/'OTKRYTIYA_k501.csv');assert len(pop)==len(opened)==18
 expected_keys=own.index
 for table in (pop,opened):
  actual=pd.MultiIndex.from_frame(table.rename(columns={'gorizont':'h'})[['period','h','pravilo']]).sort_values();pd.testing.assert_index_equal(expected_keys,actual);assert table.krug.eq(501).all()
 assert pop.kartochka.eq('K504').all()
 joined=pop.merge(rez.rename(columns={'h':'gorizont'}),on=['period','gorizont','pravilo'],validate='one_to_one');np.testing.assert_allclose(joined.m17_x,joined.m17_y,rtol=1e-12,atol=1e-13)
 assert opened.vid.eq('диагностическая нижняя граница').all()
 seen={'full':set(),'T2019':set()};numbers={'full':0,'T2019':0};opened=opened.sort_values('nomer');np.testing.assert_array_equal(opened.nomer,np.arange(1,19));np.testing.assert_array_equal(pop.sort_values('nomer').nomer,np.arange(1,19))
 for r in opened.itertuples():
  seen[r.period].add(r.pravilo);numbers[r.period]+=1
  assert r.nakop_pary_full==len(seen['full']) and r.nakop_pary_T2019==len(seen['T2019']) and r.nakop_chisla_full==numbers['full'] and r.nakop_chisla_T2019==numbers['T2019']
 assert not (DATA/'krug_501').exists() and not (directory/'ZNACH.csv').exists()
 central_check(rez)
 print('PASS 18 bounds/306 paper aggregates/local and central18attempts+openings; no rowwise bounds or oracle forecasts saved',flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--approved',action='store_true');args=p.parse_args();APPROVED=args.approved
 rez,papers,evidence=calculate();check(rez,papers);rez.to_csv(DOC/'proverka/BOUND501_REZ_INDEPENDENT.csv',index=False);papers.to_csv(DOC/'proverka/BOUND501_PAPERS_INDEPENDENT.csv',index=False);evidence.to_csv(DOC/'proverka/BOUND501_INPUT_AUDIT.csv',index=False)
