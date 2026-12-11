"""One-shot, explicitly authorized DATA audit only; no models or total returns."""
import argparse,csv,hashlib,json,sys,traceback
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
OUT=BASE/'result'
END='2021-12-30'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def frozen(m):
    for p,h in m['frozen'].items():
        if sha(p)!=h:raise RuntimeError('Frozen file changed: '+p)
def allow_filters(filters):
    from datetime import date,datetime
    import re
    if not isinstance(filters,(list,tuple)) or not filters:raise PermissionError('Missing Arrow train bound')
    branches=[filters] if isinstance(filters[0],tuple) else filters
    for branch in branches:
        if not isinstance(branch,(list,tuple)) or not branch:raise PermissionError('Malformed DNF')
        good=False
        for item in branch:
            if not isinstance(item,tuple) or len(item)!=3:raise PermissionError('Malformed Arrow predicate')
            key,op,val=item
            if not isinstance(key,str) or op not in ('<','<=','>','>=','==','!=','in','not in'):raise PermissionError('Invalid Arrow predicate')
            if key not in ('date','datetime','begin') or op not in ('<','<='):continue
            if not isinstance(val,(str,date,datetime)):raise PermissionError('Invalid upper-bound type')
            text=val if isinstance(val,str) else val.isoformat()
            if re.search(r'\.\d{7,}',text):raise PermissionError('Sub-microsecond upper bound rejected, never truncated')
            try:bound=datetime.fromisoformat(text)
            except (TypeError,ValueError) as e:raise PermissionError('Invalid upper-bound timestamp') from e
            if bound.tzinfo is not None:raise PermissionError('Ambiguous timezone bound')
            if op=='<' and bound<=datetime(2021,12,31):good=True
            if op=='<=' and bound<=datetime(2021,12,30,23,59,59,999999):good=True
        if not good:raise PermissionError('Unbounded Arrow DNF branch')
def audit_writes(event,args):
    if event=='open':
        path,mode,flags=args
        if isinstance(path,int):return
        write=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags & (1|2|64|512|1024))
        if write and not Path(path).resolve().is_relative_to(OUT):raise PermissionError('Write outside isolated result: '+str(path))
    if event in ('os.remove','os.rmdir','os.rename','os.mkdir','os.symlink','os.link'):
        for p in args[:2] if event in ('os.rename','os.symlink','os.link') else args[:1]:
            if not isinstance(p,(str,bytes,Path)):continue
            if not Path(p).resolve().is_relative_to(OUT):raise PermissionError('Mutation outside result')
def execute(m):
    # Imports happen ONLY after explicit GO plus complete byte-integrity preflight.
    sys.dont_write_bytecode=True
    sys.path[:0]=['/tmp/trend43_impl/scripts/trend',str(ROOT/'scripts/trend')]
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import cel_dannye as D
    import cel_dannye3 as D3
    import cel_div as DIV
    import cel_ref43 as REF
    def no_gate(*a,**k):raise PermissionError('Real gate forbidden in pre-count')
    D.gate=no_gate
    allowed={str(Path(p).resolve()) for p in (D.HOURLY,D.IMOEX,D.RATE_MACRO)}
    reader=pd.read_parquet;reads=[];frames={}
    def stat(p):
        v=Path(p).stat();return {'size':v.st_size,'mtime_ns':v.st_mtime_ns,'ctime_ns':v.st_ctime_ns,'inode':v.st_ino,'device':v.st_dev}
    tracked=[D.HOURLY,D.IMOEX,D.RATE_MACRO,DIV.SVOD,ROOT/'data/corporate_actions.csv']
    input_before={str(Path(p).resolve()):stat(p) for p in tracked}
    def bounded(path,*args,**kw):
        p=Path(path).resolve()
        if str(p) not in allowed:raise PermissionError('Unexpected parquet input '+str(p))
        allow_filters(kw.get('filters'))
        schema=pq.read_schema(p) # metadata only; never unbounded head/table
        stat_before=stat(p);df=reader(path,*args,**kw)
        if stat(p)!=stat_before or stat_before!=input_before[str(p)]:raise RuntimeError('Input changed during bounded read')
        cols=[k for k in ('date','datetime','begin') if k in df]
        if not cols or any(pd.to_datetime(df[k]).isna().any() or (pd.to_datetime(df[k])>=pd.Timestamp('2021-12-31')).any() for k in cols):raise ValueError('Reader returned missing/future timestamp')
        digest=hashlib.sha256(pd.util.hash_pandas_object(df,index=True).values.tobytes()).hexdigest()
        reads.append({'path':str(p),'filters':str(kw['filters']),'rows':len(df),'bounded_frame_sha256':digest,'schema_sha256':hashlib.sha256(str(schema).encode()).hexdigest(),'bytes':p.stat().st_size})
        frames[str(p)]=df.copy()
        return df
    pd.read_parquet=bounded
    h=D3.read_hourly('razrabotka');rate=D.read_rate('razrabotka');idx=D.read_imoex('razrabotka')
    if set(h.ticker)!=set(D.TICKERS) or len(D.TICKERS)!=17:raise ValueError('Missing fixed-universe ticker')
    if h.duplicated(['ticker','datetime']).any():raise ValueError('Duplicate actual H1 timestamp')
    prices=h[['open','high','low','close']].to_numpy(float)
    if not np.isfinite(prices).all() or not (prices>0).all():raise ValueError('Bad actual H1 price')
    if not ((h.low<=h[['open','close']].min(axis=1))&(h.high>=h[['open','close']].max(axis=1))).all():raise ValueError('Malformed actual H1 OHLC')
    mk=D3.build_market3(h,idx,'razrabotka',D.last_day('razrabotka'),rate)
    svod=DIV.read_svod('razrabotka');expected=[];source_rows=[]
    with open(DIV.SVOD,newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rec=pd.Timestamp(r['record_date'])
            if pd.isna(rec):raise ValueError('Dividend record date missing')
            if rec>pd.Timestamp(END):continue
            gross=float(r['dps_rub']);mult=DIV.unit_mult(r['ticker'],rec)
            if not np.isfinite(gross) or gross<0:raise ValueError('Bad gross DPS')
            expected.append((r['ticker'],rec,gross*mult,pd.Timestamp(r['announce_pit']) if r['announce_pit'] else pd.NaT,int(r['godna']),int(r['godna_korr'])))
            source_rows.append({'ticker':r['ticker'],'record':str(rec.date()),'gross_source':gross,'unit_multiplier':mult,'gross_old_book':gross*mult,'net_old_book':gross*mult*DIV.DIV_NALOG,'accepted':int(r['godna_korr'])==1 and gross>0 and r['ticker'] in D.TICKERS})
    want=pd.DataFrame(expected,columns=DIV.COLS)
    pd.testing.assert_frame_equal(svod,want)
    if not len(svod):raise ValueError('Empty dividend source: cannot certify zero events')
    ev=DIV.events_by_ticker(svod,mk.cal['D']);cash=DIV.with_dividends(mk,ev,False)
    from types import SimpleNamespace
    REF.validate_cash_book(SimpleNamespace(mk=mk,svod=svod,ev=ev),cash)
    # No build_reference/reference_arrays/excess_flags, grid, positions, P&L.
    coverage=[];present=np.zeros((len(mk.cal['D']),17),bool)
    for j,t in enumerate(D.TICKERS):
        b=mk.bars['H1'][t];db=mk.bars['D'][t];REF.check_ohlc(b,t)
        own=h[h.ticker==t];ts=own.datetime.to_numpy()
        if np.any(np.diff(ts)<=np.timedelta64(0,'ns')):raise ValueError('Unordered raw timestamps')
        last=np.r_[b.day[1:]!=b.day[:-1],True];days=b.day[last];di=np.searchsorted(db.days,days)
        if not np.array_equal(db.days[di],days) or not np.array_equal(db.c[di],b.c[last]):raise ValueError('Observed D close differs from last raw H1')
        present[:,j]=np.isin(mk.cal['D'],days)
        coverage.append({'ticker':t,'actual_h1_rows':len(b.c),'actual_days':len(days),'missing_global_days':int((~present[:,j]).sum()),'ffill_not_presence':True})
    rf=frames[str(Path(D.RATE_MACRO).resolve())]
    s=rf.set_index(pd.to_datetime(rf.date)).value.sort_index().astype(float)/100
    if s.index.has_duplicates or not np.isfinite(s).all():raise ValueError('Invalid original rate schedule')
    expected_rate=s.reindex(pd.date_range(s.index[0],END,freq='D'),method='ffill')
    pd.testing.assert_series_equal(rate,expected_rate)
    if rate.index[0]>pd.Timestamp(mk.cal['D'][0]) or rate.isna().any():raise ValueError('Missing prior/asof rate coverage')
    anchor=[];train_actions=[]
    with open(ROOT/'data/corporate_actions.csv',newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            # This one known non-price metadata anchor is the existing contract,
            # not a new post-2021 data source or price observation.
            if r['ticker']=='VTBR' and r['date']=='2024-07-15' and r['status']=='provider_adjusted':anchor.append(r)
            elif r['date']<=END:train_actions.append(r)
    if len(anchor)!=1 or '5000:1' not in anchor[0]['kind'] or DIV.UNIT_FIX!={'VTBR':(np.datetime64('2024-07-15'),5000.)} or DIV.DIV_NALOG!=.87:raise ValueError('Old VTBR unit/tax contract differs')
    vt=[r for r in source_rows if r['ticker']=='VTBR' and r['accepted']]
    if not vt or any(r['unit_multiplier']!=5000 for r in vt):raise ValueError('VTBR old-unit cash not demonstrated')
    complete=present.all(axis=1);valid=np.r_[False,complete[1:]&complete[:-1]]
    input_after={str(Path(p).resolve()):stat(p) for p in tracked}
    if input_before!=input_after:raise RuntimeError('Mixed input provenance: source stat changed')
    bounded_book_sha=hashlib.sha256(json.dumps(source_rows,sort_keys=True).encode()).hexdigest()
    bounded_corp_sha=hashlib.sha256(json.dumps({'anchor':anchor,'train':train_actions},sort_keys=True).encode()).hexdigest()
    return {'input_stat_before':input_before,'input_stat_after':input_after,'bounded_dividend_book_sha256':bounded_book_sha,'bounded_corporate_metadata_sha256':bounded_corp_sha,'status':'BLOCKED_PENDING_PARENT_UNIT_PROVENANCE_REVIEW','mechanical_checks_passed':True,'trading_authorized':False,'models_executed':0,'new_attempts':0,'reads':reads,'coverage17':coverage,'complete_quote_days':int(complete.sum()),'unknown_quote_intervals':int((~valid[1:]).sum()),'cash_events':source_rows,'vtbr_anchor':anchor[0],'train_corporate_metadata':train_actions,'unresolved_unit_provenance':['Parent acceptance required for every listed train corporate action and documented provider unit contract; no source completeness certification from internal consistency'],'rate':{'source':str(D.RATE_MACRO),'first':str(rate.index[0]),'last':str(rate.index[-1]),'calendar_rows':len(rate),'weekend_rows':int((rate.index.weekday>=5).sum()),'asof_reconciled':True,'report_kr_diss_used':False},'limits':'Data/cash consistency under the existing declared provider unit contract; not new external source completeness certification, not daily-TR==H1-reinvestment, not model approval. Missing accepted dividend event means D0 only under the old source assumption. Parent must accept provenance/corporate metadata before any model.'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--go',action='store_true');p.add_argument('--manifest-sha');a=p.parse_args()
    if not a.go:print('PLAN ONLY. No imports/market reads. Await explicit parent GO.');return
    if a.manifest_sha!=sha(BASE/'MANIFEST.json'):raise SystemExit('Manifest SHA mismatch')
    m=json.loads((BASE/'MANIFEST.json').read_text());frozen(m)
    OUT.mkdir(exist_ok=False);sys.addaudithook(audit_writes)
    result={}
    try:result=execute(m)
    except BaseException:
        result={'status':'BLOCKED','trading_authorized':False,'traceback':traceback.format_exc()};raise
    finally:
        try:frozen(m);result['frozen_before_after_exact']=True
        except BaseException:result['frozen_before_after_exact']=False;result['integrity_traceback']=traceback.format_exc();raise
        finally:(OUT/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str)+'\n')
if __name__=='__main__':main()
