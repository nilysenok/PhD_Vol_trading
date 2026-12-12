"""Independent development-only44 admission; NO numerical execution before GO.
CLI after root GO only: python3 proverka44.py --development45 --output result.json
"""
import sys,json,hashlib,copy,argparse,csv
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
import pandas as pd
import saved45 as A
from own45_core import TICKERS,positions as own_positions,reconstruct,key_of
from own45_metrics import metrics,yearly
HERE=Path(__file__).resolve().parent;ROOT=A.ROOT;READS=[]
CURRENT_SPEC=None


def positions(mk):
    if CURRENT_SPEC is None:raise ValueError('independent candidate spec unset')
    return own_positions(mk,CURRENT_SPEC)


def spec_for(selected):
    family,x,y=selected['family'],selected['x'],selected['y']
    if family=='G45A':return (x,y/100,None,None,.50,3)
    if family=='G45B':return (63,.75,None,None,x/100,y)
    if family=='G45C':return (63,.75,x,y/100,.50,3)
    raise ValueError('unknown independently enumerated family')


def _write_result(output,result):
    target=Path(output).resolve()
    if not target.is_relative_to(Path('/tmp').resolve()):raise ValueError('output must be exclusive TMP file')
    with target.open('x',encoding='utf-8') as handle:
        handle.write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


def source_stat(path):
    s=Path(path).stat()
    return {'size':s.st_size,'mtime_ns':s.st_mtime_ns,'ctime_ns':s.st_ctime_ns,'inode':s.st_ino,'device':s.st_dev}


def bounded_book_rows(DIV):
    expected=[];rows=[]
    with Path(DIV.SVOD).open(newline='',encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            rec=pd.Timestamp(r['record_date'])
            if pd.isna(rec):raise ValueError('missing dividend record date')
            if rec>pd.Timestamp('2021-12-30'):continue
            gross=float(r['dps_rub']);mult=DIV.unit_mult(r['ticker'],rec)
            if not np.isfinite(gross) or gross<0:raise ValueError('invalid bounded dividend')
            expected.append((r['ticker'],rec,gross*mult,pd.Timestamp(r['announce_pit']) if r['announce_pit'] else pd.NaT,int(r['godna']),int(r['godna_korr'])))
            rows.append({'ticker':r['ticker'],'record':str(rec.date()),'gross_source':gross,'unit_multiplier':mult,'gross_old_book':gross*mult,
                         'net_old_book':gross*mult*DIV.DIV_NALOG,'accepted':int(r['godna_korr'])==1 and gross>0 and r['ticker'] in DIV.D.TICKERS})
    return pd.DataFrame(expected,columns=DIV.COLS),rows


def _book_provenance(DIV,raw,accepted):
    paths=[Path(DIV.SVOD).resolve(),(ROOT/'data/corporate_actions.csv').resolve()]
    before={str(p):source_stat(p) for p in paths}
    if any(v!=accepted['input_stat_before'].get(p) for p,v in before.items()):raise ValueError('accepted cash/corporate source stat changed')
    svod=DIV.read_svod('razrabotka');want,source_rows=bounded_book_rows(DIV)
    pd.testing.assert_frame_equal(svod,want)
    digest=hashlib.sha256(json.dumps(source_rows,sort_keys=True).encode()).hexdigest()
    if digest!=accepted['bounded_dividend_book_sha256']:raise ValueError('bounded accepted cash book digest mismatch')
    events=DIV.events_by_ticker(svod,raw.cal['D'])
    if before!={str(p):source_stat(p) for p in paths}:raise RuntimeError('cash/corporate source changed during bounded read')
    return svod,events,{'stat_before':before,'bounded_dividend_book_sha256':digest,
                        'accepted_corporate_proof_sha256':accepted['bounded_corporate_metadata_sha256'] if 'bounded_corporate_metadata_sha256' in accepted else None}


def deny_ROOT_writes(event,args):
    if event=='open':
        path,mode,flags=args
        if isinstance(path,int):return
        write=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags&(1|2|64|512|1024))
        if write and Path(path).resolve().is_relative_to(ROOT.resolve()):raise PermissionError('ROOT write denied')
    if event in ('os.remove','os.rmdir','os.rename','os.mkdir','os.symlink','os.link'):
        for path in args[:2] if event in ('os.rename','os.symlink','os.link') else args[:1]:
            if isinstance(path,(str,bytes,Path)) and Path(path).resolve().is_relative_to(ROOT.resolve()):raise PermissionError('ROOT mutation denied')


def pinned():
    pins=json.loads((HERE/'PINS.json').read_text())
    for path,digest in pins['files'].items():
        if A.sha(path)!=digest:raise ValueError('pinned source/input changed: '+path)
    return pins


def load_data():
    # DATA ONLY imports: no production strategy, metric, allocator or Bundle.
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(ROOT/'scripts/trend'))
    import cel_dannye as D
    import cel_dannye3 as D3
    import cel_div as DIV
    reader=pd.read_parquet
    allowed={str(Path(p).resolve()) for p in (D.HOURLY,D.IMOEX,D.RATE_MACRO)}
    before=json.loads(Path('/tmp/trend43_precount/result/result.json').read_text())
    expected={str(Path(x['path']).resolve()):x['bounded_frame_sha256'] for x in before['reads']}
    tracked_before={p:source_stat(p) for p in before['input_stat_before']}
    if tracked_before!=before['input_stat_before']:raise ValueError('accepted raw/cash/corporate source stat changed before IO')
    def bounded(path,*args,**kw):
        path=Path(path).resolve()
        if str(path) not in allowed:raise ValueError('Unexpected raw input '+str(path))
        filters=kw.get('filters')
        if not filters or len(filters)!=1:raise ValueError('strict Arrow filter missing BEFORE IO')
        col,op,date=filters[0]
        bound=pd.Timestamp(date)
        if col not in ('datetime','date','begin') or op!='<' or pd.isna(bound) or bound.tzinfo is not None or bound>pd.Timestamp('2021-12-31'):raise ValueError('Arrow bound')
        q=reader(path,*args,**kw)
        if pd.to_datetime(q[col]).max()>=pd.Timestamp('2021-12-31'):raise ValueError('out-of-bound loader rows')
        digest=hashlib.sha256(pd.util.hash_pandas_object(q,index=True).values.tobytes()).hexdigest()
        if digest!=expected[str(path)]:raise ValueError('raw frame differs accepted precount43')
        READS.append({'path':str(path),'filters':str(filters),'rows':len(q),'sha256':digest})
        return q
    pd.read_parquet=bounded
    try:
        h=D3.read_hourly('razrabotka');rate=D.read_rate('razrabotka');idx=D.read_imoex('razrabotka')
        raw=D3.build_market3(h,idx,'razrabotka',D.last_day('razrabotka'),rate)
        svod,events,book_proof=_book_provenance(DIV,raw,before)
        if len(svod) and svod.record.max()>pd.Timestamp('2021-12-30'):raise ValueError('dividend bound')
        DIV.check_events(raw,events);market=DIV.with_dividends(raw,events,False)
    finally:pd.read_parquet=reader
    if tracked_before!={p:source_stat(p) for p in tracked_before}:raise ValueError('raw/cash/corporate source changed during loading')
    book_proof['all_source_stat_before']=tracked_before
    if set(market.bars['D'])!=set(TICKERS):raise ValueError('missing ticker')
    for per in market.bars.values():
        for b in per.values():
            if b.day.max()>np.datetime64('2021-12-30'):raise ValueError('market bound')
    return market,rate,book_proof


def compare(result,q):
    # max(0., NaN) returns 0.: reject nonfinite inputs before subtraction.
    for key in ('P','G','Gn','C','E','scale'):
        if not np.isfinite(np.asarray(result[key],dtype=float)).all():
            raise ValueError('Nonfinite own reconstruction '+key)
    for col in ('pos','g_close','g_next','cost','entries','scale'):
        if not np.isfinite(q[col].to_numpy(dtype=float)).all():
            raise ValueError('Nonfinite recorded reconstruction '+col)
    errors={k:0. for k in ('P','G','Gn','C','E','M','scale')};dates=result['dates']
    for j,t in enumerate(TICKERS):
        z=q[q.ticker==t].sort_values('date');want=z.date.values.astype('datetime64[D]')
        expected=dates[(dates>=np.datetime64('2015-01-05'))&result['M'][:,j]]
        if not np.array_equal(expected,want):raise ValueError('M/coverage mismatch '+t)
        ix=np.searchsorted(dates,want)
        for key,col in [('P','pos'),('G','g_close'),('Gn','g_next'),('C','cost'),('E','entries')]:errors[key]=max(errors[key],float(np.max(abs(result[key][ix,j]-z[col].values))))
        errors['scale']=max(errors['scale'],float(np.max(abs(z.scale.to_numpy()-result['scale']))))
    if max(errors.values())>1e-11:raise ValueError('Own candidate mismatch '+str(errors))
    return errors


def fingerprint(mk):
    out={}
    for tf,per in mk.bars.items():
        for t,b in per.items():
            for f,v in vars(b).items():
                if v is not None:out[tf+'/'+t+'/'+f]=hashlib.sha256(np.asarray(v).tobytes()).hexdigest()
    for label,(days,c) in [('idx',mk.ref['idx']),*mk.ref['own'].items()]:out['ref/'+label]=hashlib.sha256(days.tobytes()+c.tobytes()).hexdigest()
    out['rate']=hashlib.sha256(mk.rate.index.values.tobytes()+mk.rate.values.tobytes()).hexdigest()
    return out


def corrupt(mk,cutoff,intrabar=None):
    bad=copy.deepcopy(mk)
    for tf,per in bad.bars.items():
        for b in per.values():
            mask=b.day>cutoff
            if intrabar is not None:
                if tf=='H4':mask=key_of(b)>intrabar
                elif tf=='H1':
                    # The first full H4's included H1 observations remain fixed.
                    own=np.arange(len(b.c))-np.searchsorted(b.day,b.day)
                    mask=(b.day>cutoff)|((b.day==cutoff)&(own>=4))
                elif tf=='D':mask=b.day>=cutoff
            for f in ('o','h','l','c'):
                a=getattr(b,f);a[mask]*=1.5
            if b.div is not None:b.div[mask]*=2
    for _,(days,c) in [('idx',bad.ref['idx']),*bad.ref['own'].items()]:c[days>cutoff]*=1.5
    bad.rate.loc[bad.rate.index>pd.Timestamp(cutoff)]=.9
    return bad


def causal_check(mk,result):
    out={}
    for cutoff,intrabar in [(np.datetime64('2018-06-01'),None),(np.datetime64('2020-06-01'),None),
                            (np.datetime64('2020-06-02'),int(np.datetime64('2020-06-02').astype(int))*64)]:
        bad=corrupt(mk,cutoff,intrabar);p,_=positions(bad);got=reconstruct(bad,p)
        keep=result['dates']<=cutoff if intrabar is None else result['dates']<cutoff
        delta={}
        for key in ('P','G','Gn','C','E','M'):
            delta[key]=float(np.max(abs(result[key][keep].astype(float)-got[key][keep].astype(float))))
        prefix=result['grid']<=intrabar if intrabar is not None else (result['grid']//64).astype('datetime64[D]')<=cutoff
        delta['weights']=float(np.max(abs(result['weights'][prefix]-got['weights'][prefix])))
        if max(delta.values())>1e-12:raise ValueError('Causal future mutation failed '+str((cutoff,delta)))
        out[str(cutoff)+('/intraday' if intrabar is not None else '')]=delta
    return out


def run(output):
    output_path=Path(output).resolve()
    if not output_path.is_relative_to(Path('/tmp').resolve()):raise ValueError('TMP output required before any IO')
    if output_path.exists():raise FileExistsError(output_path)
    sys.addaudithook(deny_ROOT_writes)
    before=pinned();mk,rate,book_proof=load_data();rawfp=fingerprint(mk)
    audit=A.audit(rate)
    results=[]
    global CURRENT_SPEC
    for family,selected in audit['selected'].items():
        CURRENT_SPEC=spec_for(selected)
        pos,unit_diagnostics=positions(mk);own=reconstruct(mk,pos)
        own['scale']=17/CURRENT_SPEC[-1]
        candidate=selected['name']
        diff=compare(own,A.read(candidate))
        values={k:metrics(own,rate,k) for k in ('full','h1','h2')};nextval=metrics(own,rate,'full','next')
        for key in values:
            for field in ('sharpe','orig17','active','dd','ret252'):
                if abs(values[key][field]-selected['metrics'][key][field])>1e-8:raise ValueError('independent aggregate mismatch '+key+' '+field)
        if nextval['sharpe']!=selected['next_metrics']['sharpe']:raise ValueError('own next Sharpe mismatch')
        if min(v['sharpe'] for v in values.values())<.92 or values['full']['orig17']<audit['control_orig17'] or values['full']['calendar_income_legacy']<14.8:raise ValueError('own development admission failed')
        causal=causal_check(mk,own)
        results.append({'candidate':candidate,'family':family,'max_diff':diff,'metrics':values,'next_metrics':nextval,
            'yearly':yearly(own,rate),'leverage_max':own['leverage_max'],'future_mutations':causal,'unit_diagnostics':unit_diagnostics})
    if fingerprint(mk)!=rawfp:raise ValueError('own raw input mutated')
    after=pinned()
    if before!=after:raise ValueError('pin metadata changed')
    result={'verdict':'ADMIT DEVELOPMENT ONLY' if results else 'NO ELIGIBLE DISTINCT CANDIDATE',
            'gate_authorized':False,'saved24':audit,'own_candidates':results,'cash_book_proof':book_proof,'reads':READS,
            'historical_cap':123,'current_gate_preservation':124,
            'limits':'Only independently selected family candidates simulated; other saved24 aggregates checked. No2022market/gate series. Conditional old-unit contract; no source correction certification.'}
    _write_result(output,result)
    print(json.dumps({'verdict':result['verdict'],'candidates':[r['candidate'] for r in results]},indent=2),flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--development45',action='store_true');parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if not args.development45:raise PermissionError('Explicit development44/root GO required')
    run(args.output)
