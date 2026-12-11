if __name__!='__runtime_authorized__':raise SystemExit('Use frozen runner.py with explicit GO')
import sys,os,shutil,hashlib,json,copy
from pathlib import Path
BASE=Path(stage_base).resolve();REPO=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
SRC=REPO/'docs/plany/trend/cel'
OUT=BASE/'docs/plany/trend/cel'
OVERS=['/tmp/trend44_impl/scripts/trend']
os.environ['NUMBA_CACHE_DIR']=str(BASE/'numba_cache');os.environ['MPLCONFIGDIR']=str(BASE/'mplcache')
sys.dont_write_bytecode=True
class Prioritized(list):
    def insert(self,index,item):
        super().insert(index,item)
        for item in OVERS:
            while item in self:self.remove(item)
        for item in reversed(OVERS):super().insert(0,item)
sys.path=Prioritized([*OVERS,str(REPO/'scripts/trend'),*sys.path])
sealed=set()
def safe(path):
    if isinstance(path,(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(path)).resolve()
        if p!=BASE and BASE not in p.parents: raise PermissionError('write outside isolated44: '+str(p))
        if p in sealed: raise PermissionError('write to immutable old series: '+str(p))
def audit(event,args):
    if event=='open':
        path,mode,flags=args
        if (mode and any(c in mode for c in 'wax+')) or (flags and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):safe(path)
    if event in ('os.mkdir','os.remove','os.rmdir'):safe(args[0])
    if event in ('os.rename','os.replace','os.link','os.symlink'):safe(args[0]);safe(args[1])
sys.addaudithook(audit)
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
real_read=pd.read_parquet
def stable_stat(path):
    v=Path(path).stat();return (v.st_size,v.st_mtime_ns,v.st_ctime_ns,v.st_ino,v.st_dev)
allowed_parquet={str(Path(p).resolve()) for p in (REPO/'moex_volatility/results/final/strategies/data/ohlcv_hourly_full.parquet',)}
def bounded(path,*args,**kw):
    p=Path(path).resolve()
    if 'vorota' in p.parts:raise PermissionError('gate input forbidden')
    if p.name=='daily.parquet':
        if not p.is_relative_to(OUT):raise PermissionError('Only isolated saved-development series may be loaded')
        kw['filters']=[('date','<',pd.Timestamp('2021-12-31'))]
    elif str(p) not in allowed_parquet:raise PermissionError('Unexpected market input '+str(p))
    allow_filters(kw.get('filters'))
    stat_before=stable_stat(p)
    frame=real_read(path,*args,**kw)
    if stable_stat(p)!=stat_before:raise RuntimeError('Source stat changed while reading')
    for key in ('date','datetime','begin'):
        if key in frame:
            dates=pd.to_datetime(frame[key])
            if dates.isna().any() or (dates>=pd.Timestamp('2021-12-31')).any():raise ValueError('Reader returned missing/future timestamp')
    if str(p) in manifest['precount_bounded_frames']:
        digest=hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).values.tobytes()).hexdigest()
        if digest!=manifest['precount_bounded_frames'][str(p)]:raise RuntimeError('Bounded data differs from accepted pre-count')
    with (BASE/'reads.jsonl').open('a') as f:f.write(json.dumps({'path':str(p),'filters':str(kw['filters']),'rows':len(frame),'bounded_frame_sha256':hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).values.tobytes()).hexdigest()})+'\n')
    return frame
pd.read_parquet=bounded
real_write=pq.write_table
def guarded_write(table,where,*args,**kw):safe(where);return real_write(table,where,*args,**kw)
pq.write_table=guarded_write
import cel_grid44 as G
import cel_grid38 as G38
import cel_grid42 as G42
import cel_run as R
import cel_run44 as RUN
import cel_cmd44 as CMD
import cel_doc44 as DOC
import cel_cmd7 as C7
import cel_run9 as R9
import cel_run13 as R13
import cel_metr as M
import cel_dannye as D
import cel_sel44 as S
import cel_sel25 as S25
import cel_unit44 as U
import cel_sel18 as S18
def no_gate(*a,**k):raise PermissionError('gate is disabled')
D.gate=no_gate
allowed_parquet.update(str(Path(p).resolve()) for p in (D.HOURLY,D.IMOEX,D.RATE_MACRO))
for modname,mod in list(sys.modules.items()):
    if not modname.startswith('cel_'):continue
    for key,value in list(vars(mod).items()):
        if isinstance(value,Path):
            try:rel=value.relative_to(REPO/'docs/plany/trend')
            except ValueError:continue
            setattr(mod,key,BASE/'docs/plany/trend'/rel)
(BASE/'prelaunch.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
(BASE/'unit_acceptance.json').write_text(json.dumps(acceptance,ensure_ascii=False,indent=2))
OUT.mkdir(parents=True,exist_ok=True)
snapshot=(SRC/'reestr.csv').read_bytes()
assert hashlib.sha256(snapshot).hexdigest()==manifest['prefix_sha256']
old=R.read_reestr_all(SRC/'reestr.csv')
assert len(old)==2553 and not (old.krug==44).any()
inputs={str(SRC/'reestr.csv'):hashlib.sha256(snapshot).hexdigest()}
(OUT/'reestr.csv').write_bytes(snapshot)
control_names=(G.S4X,G.S4X[:-3],G.S3H,G38.CONTROL,G38.CONTROL[:-3],'S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63wpa504p50top3wS50+dv')
for n in (control_names if stage!='smoke' else ()):
    source=SRC/n/'daily.parquet'
    dest=OUT/n/'daily.parquet';dest.parent.mkdir(parents=True,exist_ok=True)
    data=source.read_bytes()
    if hashlib.sha256(data).hexdigest()!=manifest['control_series_sha256'][n]:raise RuntimeError('Frozen old train control changed: '+n)
    if dest.exists():assert dest.read_bytes()==data
    else:dest.write_bytes(data)
    inputs[str(source)]=hashlib.sha256(data).hexdigest();sealed.add(dest.resolve())
(BASE/'inputs.json').write_text(json.dumps(inputs,indent=2))
(BASE/'test_hashes.json').write_text(json.dumps(manifest['test_hashes'],indent=2))
(BASE/'code_hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(OVERS[0]).glob('*.py')},indent=2))
control=None
if stage!='smoke':
    control=CMD.measure_control()
    (BASE/'control44.json').write_text(json.dumps(control,indent=2))
    assert abs(control['wr_orig']-51.88235294117647)<1e-12
    print('MEASURED CONTROL orig17',repr(control['wr_orig']),flush=True)
source_inventory=manifest['frozen']
(BASE/'closed_source_hashes.json').write_text(json.dumps(source_inventory,indent=2))
for p,h in source_inventory.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
runtime_sources={name:str(Path(mod.__file__).resolve()) for name,mod in sys.modules.items() if name.startswith('cel_') and getattr(mod,'__file__',None)}
(BASE/'runtime_sources.json').write_text(json.dumps(runtime_sources,indent=2))
print('LOAD development only',flush=True)
mk,rate=C7.market7()
assert max(mk.cal['D'])<=np.datetime64('2021-12-30')
bundle=R9.Bundle(mk)
initial_market=RUN.input_state44(bundle,rate)
(BASE/'market_fingerprint.json').write_text(json.dumps(initial_market,indent=2))
if stage=='smoke':
    point=G.make44('G44A',4,63);ticker='IRAO'
    assert point.name==G.dv_points()[0].name
    market,cache=__import__('cel_run24').market_of(bundle,point)
    assert all(t in market.bars['D'] and t in market.bars['H4'] for t in D.TICKERS)
    print('SMOKE G44A01+dv IRAO P&L only; unchanged global17 rank/WPA/allocation inputs',flush=True)
    pos=S25.positions25(market,point,cache)
    assert set(pos)==set(D.TICKERS)
    # Full-universe allocation/cashguard is preserved; only ONE new ticker P&L.
    U.assert_cash44(market.bars[point.tf][ticker],pos[ticker],ticker)
    one=M.bar_series(market.bars[point.tf][ticker],pos[ticker])
    for key in ('pos','g_close','g_next','cost','entries'):assert np.isfinite(one[key]).all(),key
    assert RUN.input_state44(bundle,rate)==initial_market
    sm={'name':point.name,'id':'G44A01+dv','ticker':ticker,'global_input_universe':list(D.TICKERS),'global_actual_position_guard':True,
        'new_ticker_PnL_count':1,'full17_new_wide_calculated':False,'financial_columns_finite':True,'days':len(one['pos']),
        'scope':'one IRAO P&L, unchanged global17 rank/WPA/mf/allocation; not full17 validation','new_full17_attempts':0}
    (BASE/'smoke.json').write_text(json.dumps(sm,indent=2))
if stage=='controls':
    print('CONTROL SIX: S4x dv/raw, S3h, wpa252 dv/raw, already-computed G8C02 wpa504p50 dv',flush=True)
    CMD.verify_control(bundle)
    evidence={}
    for n in control_names:
        got=R13.wides13(bundle,G.all_by_name44()[n]);saved=R.load_series(OUT/n/'daily.parquet')
        item={}
        for execution,(a,b) in enumerate(zip(got,saved)):
            ix=np.searchsorted(a.dates,b.dates);assert np.array_equal(a.dates[ix],b.dates) and a.scale==b.scale
            for key in ('P','G','C','E','M'):
                av,bv=getattr(a,key),getattr(b,key)
                if av is None or bv is None:assert av is None and bv is None
                else:assert np.array_equal(av[ix],bv,equal_nan=True),(n,execution,key)
            item[str(execution)]='P/G/C/E/M/scale exact'
        evidence[n]=item
    (BASE/'legacy_control.json').write_text(json.dumps(evidence,indent=2))
if stage=='run24':
    print('RUN24 A/B/C with unit44.1 and mandatory attempt ledger',flush=True)
    ledger=RUN.development_ledger44(bundle,rate,OUT/'attempts44.jsonl','runtime44-full17-1')
    original_wides=R13.wides13
    produced=[]
    def save_once(bundle_arg,point,*args,**kw):
        pair=original_wides(bundle_arg,point,*args,**kw)
        if getattr(point,'q44_kind',''):
            if point.name in produced:raise RuntimeError('Duplicate new descriptor computation')
            for w in pair:
                for key in ('P','G','C','E','M'):
                    value=getattr(w,key)
                    if value is not None and not np.isfinite(value).all():raise ValueError('Nonfinite output '+point.name+' '+key)
                if not np.isfinite(w.scale):raise ValueError('Nonfinite scale')
            R.save_series(OUT/point.name/'daily.parquet',*pair)
            produced.append(point.name)
        return pair
    R13.wides13=save_once
    try:new,stats,selection=RUN.run_krug44(bundle,rate,old,control['wr_orig'],ledger=ledger)
    finally:R13.wides13=original_wides
    assert produced==[pt.name for pt in G.krug44()]
    rows=RUN._ledger_rows44((OUT/'attempts44.jsonl').read_text())
    assert len(rows)==48 and all(rows[2*i]['status']=='started' and rows[2*i+1]['status']=='completed' for i in range(24))
    assert RUN.attempt_count44(OUT/'attempts44.jsonl',new.name)==24
    RUN.VOL44.write_text(json.dumps(stats,ensure_ascii=False,indent=1,sort_keys=True))
    RUN.SELECTION44.write_text(selection.to_csv(index=False,float_format='%.17g'))
    (OUT/'control44.json').write_text(json.dumps(control,indent=2))
    CMD.append44(new,OUT/'reestr.csv',snapshot)
    assert (OUT/'reestr.csv').read_bytes().startswith(snapshot)
    full=R.read_reestr_all(OUT/'reestr.csv');assert len(full)==2577
    # Persist first; canonical saved renderer only, avoiding the isolated43 order bug.
    DOC.DOC44.write_text(DOC.build(full))
    bad=CMD.check_reestr44(old,new)+CMD.check_selection44(new)
    assert not bad,bad
    named,none,dropped=DOC.PICK.select44(selection)
for p,h in inputs.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
assert RUN.input_state44(bundle,rate)==initial_market,'bounded effective market mutated'
for p,h in source_inventory.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
assert hashlib.sha256(Path(unit_acceptance_path).read_bytes()).hexdigest()==unit_acceptance_sha
summary={'stage':stage,'rows':24 if stage=='run24' else 0,'models':'onepaper IRAO G44A01+dv' if stage=='smoke' else ('six legacy controls only' if stage=='controls' else '12dv+12raw'),
         'source_unchanged':True,'market_fingerprint_unchanged':True,'card_sha256':manifest['card_sha256'],'card_commit':manifest['registration_commit'],'cap44':122,'unit_policy':U.VERSION,
         'prefix_sha256':hashlib.sha256(snapshot).hexdigest(),'deviation':'isolated runner; no opened-row overlap; no gate or2022 data; separate stage GO required'}
if stage=='run24':summary.update(control=control,named=named,none=none,dropped=dropped,selection=selection.to_dict(orient='records'),families=list(G.FAMILY_RU44))
if stage=='smoke':summary.update(ticker=ticker,smoke=sm,global_input_universe_preserved=True)
if stage=='controls':summary.update(controls=evidence,control=control)
(BASE/'result.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print('STAGE COMPLETE; STOP',stage,flush=True)
