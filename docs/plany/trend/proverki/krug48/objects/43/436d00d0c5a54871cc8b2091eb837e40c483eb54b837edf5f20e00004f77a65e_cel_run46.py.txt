"""Round46 standard rows plus separate original-mean17 selection table."""
import numpy as np
import pandas as pd
import cel_grid46 as G
import cel_run as R
import cel_run13 as R13
import cel_run6 as R6
import cel_run9 as R9
import cel_run4 as R4
import cel_run32 as R32
import cel_metr as M
import cel_select46 as PICK
import cel_sel46 as S
import cel_run24 as R24
import cel_unit44 as U
import datetime,fcntl,hashlib,json,os,re,sys,uuid
from pathlib import Path

VOL46=R.CEL/'vol_krug46.json'
SELECTION46=R.CEL/'selection46.csv'
MODE46='razrabotka_full17_close_next'
LEDGER_FIELDS=('time_utc','run_id','point_name','mode','sourceSHA','inputSHA','status','reason')

def _sha46(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _utc46():return datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00','Z')

def _ledger_rows46(text):
    result=[];state={};names={p.name for p in G.krug46()}
    for line in text.splitlines():
        row=json.loads(line)
        if not isinstance(row,dict) or not set(LEDGER_FIELDS)<=set(row):raise ValueError('ledger46 missing schema')
        if any(not isinstance(row[k],str) for k in LEDGER_FIELDS):raise ValueError('ledger46 fields must be strings')
        if row['mode']!=MODE46 or row['point_name'] not in names or not isinstance(row['run_id'],str) or not row['run_id']:raise ValueError('ledger46 mode/name/run')
        if row['status'] not in ('started','completed','blocked_unit') or not isinstance(row['reason'],str):raise ValueError('ledger46 status/reason')
        if row['status']=='blocked_unit' and not row['reason']:raise ValueError('ledger46 empty unit reason')
        if not row['time_utc'].endswith('Z'):raise ValueError('ledger46 UTC required')
        datetime.datetime.fromisoformat(row['time_utc'][:-1]+'+00:00')
        if any(not isinstance(row[k],str) or not re.fullmatch('[0-9a-f]{64}',row[k]) for k in ('sourceSHA','inputSHA')):raise ValueError('ledger46 manifest SHA')
        key=(row['run_id'],row['point_name'])
        if (row['status']=='started' and key in state) or (row['status']!='started' and state.get(key)!='started'):raise ValueError('ledger46 event order/repeat')
        state[key]=row['status'];result.append(row)
    return result

def attempted_names46(path,registry_names=()):
    p=Path(path);rows=_ledger_rows46(p.read_text()) if p.exists() else []
    known={q.name for q in G.krug46()}
    return (set(registry_names)&known)|{r['point_name'] for r in rows if r['status']=='started'}

def attempt_count46(path,registry_names=()):return len(attempted_names46(path,registry_names))

def _typed46(value):
    """Deterministic typed content, including None/NaN bits; never object repr."""
    if value is None:return ['none']
    if value is pd.NaT:return ['pandas_NaT']
    if isinstance(value,np.ndarray):
        data=[_typed46(x) for x in value.flat] if value.dtype.hasobject else hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        return ['ndarray',value.dtype.str,list(value.shape),data]
    if isinstance(value,pd.DataFrame):return ['frame',_typed46(value.index),_typed46(value.columns),[_typed46(value[c]) for c in value.columns]]
    if isinstance(value,pd.Series):return ['series',_typed46(value.name),_typed46(value.index),_typed46(value.to_numpy())]
    if isinstance(value,pd.Index):return ['index',type(value).__name__,_typed46(value.name),_typed46(value.to_numpy())]
    if isinstance(value,(pd.Timestamp,datetime.datetime,datetime.date,np.datetime64)):
        if isinstance(value,np.datetime64):return ['numpy_clock',value.dtype.str,value.tobytes().hex()]
        return ['clock',type(value).__name__,str(value)]
    if isinstance(value,np.generic):return ['numpy_scalar',value.dtype.str,value.tobytes().hex()]
    if isinstance(value,bool):return ['bool',value]
    if isinstance(value,int):return ['int',str(value)]
    if isinstance(value,float):return ['float64',np.float64(value).tobytes().hex()]
    if isinstance(value,str):return ['str',value]
    if isinstance(value,(tuple,list)):return [type(value).__name__,[_typed46(x) for x in value]]
    if isinstance(value,dict):
        pairs=[[_typed46(k),_typed46(v)] for k,v in value.items()]
        return ['dict',sorted(pairs,key=lambda x:json.dumps(x[0],sort_keys=True))]
    raise TypeError('ledger46 unsupported input type: '+type(value).__name__)

def _digest46(value):return hashlib.sha256(json.dumps(_typed46(value),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def _clock46(value,path):
    clock=np.asarray(value,dtype='datetime64[D]')
    if np.isnat(clock).any() or (clock>=np.datetime64('2021-12-31')).any():raise ValueError('ledger46 required clock missing/future: '+path)

def _market_clocks46(mk):
    _clock46(mk.last,'market.last')
    for tf,days in mk.cal.items():_clock46(days,'market.cal.'+tf)
    for tf,per in mk.bars.items():
        for ticker,b in per.items():
            for key in ('day','days'):_clock46(getattr(b,key),'bars.'+tf+'.'+ticker+'.'+key)
    if mk.rate is not None:_clock46(mk.rate.index.values,'market.rate.index')
    ref=mk.ref or {}
    if 'idx' in ref:_clock46(ref['idx'][0],'ref.idx.dates')
    for ticker,pair in ref.get('own',{}).items():_clock46(pair[0],'ref.own.'+ticker+'.dates')

def input_state46(bundle,rate):
    _clock46(rate.index.values,'report.rate.index')
    markets={'raw':bundle.mk}
    if callable(getattr(bundle,'market',None)):markets['dv']=bundle.market('dv')
    state={}
    for kind,mk in markets.items():
        _market_clocks46(mk)
        state[kind]={'bars':{tf:{t:vars(b) for t,b in per.items()} for tf,per in mk.bars.items()},
                     'cal':mk.cal,'ref':mk.ref,'rate':mk.rate,'ev':mk.ev,'mode':mk.mode,'last':mk.last}
    return {'version':U.VERSION,'mode':MODE46,'market_state_sha256':_digest46(state),'report_rate_sha256':_digest46(rate),'accepted_svod_sha256':_digest46(bundle.svod)}

class AttemptLedger46:
    """Append-only scientific receipts; controls/smoke/audit are not these trials."""
    def __init__(self,path,run_id,source_manifest,input_manifest,*,resume_of=None):
        self.path=Path(path);self.run_id=run_id;self.source=Path(source_manifest);self.inputs=Path(input_manifest)
        if not isinstance(run_id,str) or not run_id:raise ValueError('ledger46 run_id required')
        for p in (self.source,self.inputs):
            if p.suffix!='.json' or not isinstance(json.loads(p.read_text()),dict):raise ValueError('ledger46 frozen JSON manifests required')
        self.sourceSHA=_sha46(self.source);self.inputSHA=_sha46(self.inputs)
        previous=_ledger_rows46(self.path.read_text()) if self.path.exists() else []
        prior={r['run_id'] for r in previous}
        if run_id in prior or (prior and resume_of not in prior) or (not prior and resume_of is not None):raise ValueError('ledger46 explicit new-run/resume receipt required')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        receipt=self.path.parent/('receipt46_'+hashlib.sha256(run_id.encode()).hexdigest()[:16]+'.json')
        meta={'time_utc':_utc46(),'run_id':run_id,'resume_of':resume_of,'mode':MODE46,'source_manifest':str(self.source),'input_manifest':str(self.inputs),'sourceSHA':self.sourceSHA,'inputSHA':self.inputSHA}
        with receipt.open('x') as h:json.dump(meta,h,indent=2);h.write('\n');h.flush();os.fsync(h.fileno())

    def _event(self,name,status,reason=''):
        if _sha46(self.source)!=self.sourceSHA or _sha46(self.inputs)!=self.inputSHA:raise ValueError('ledger46 frozen manifest changed')
        row=dict(time_utc=_utc46(),run_id=self.run_id,point_name=name,mode=MODE46,sourceSHA=self.sourceSHA,inputSHA=self.inputSHA,status=status,reason=reason)
        with self.path.open('a+') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX);handle.seek(0);before=handle.read()
            _ledger_rows46(before+json.dumps(row,ensure_ascii=False)+'\n')
            handle.seek(0,2);handle.write(json.dumps(row,ensure_ascii=False)+'\n');handle.flush();os.fsync(handle.fileno());fcntl.flock(handle,fcntl.LOCK_UN)

    def started(self,name):self._event(name,'started')
    def completed(self,name):self._event(name,'completed')
    def blocked_unit(self,name,reason):self._event(name,'blocked_unit',reason)

    def assert_inputs(self,bundle,rate):
        if json.loads(self.inputs.read_text())!=input_state46(bundle,rate):raise ValueError('ledger46 effective bounded input state changed')

def validate_development46(bundle,rate):
    if bundle.mode!='razrabotka' or bundle.mk.mode!='razrabotka':raise ValueError('ledger46 development mode only')
    end=np.datetime64('2021-12-31','D')
    for per in bundle.mk.bars.values():
        for b in per.values():
            days=np.asarray(b.day,dtype='datetime64[D]')
            if np.isnat(days).any() or (days>=end).any():raise ValueError('ledger46 market exceeds development bound')
    dates=rate.index.values.astype('datetime64[D]')
    if np.isnat(dates).any() or (dates>=end).any():raise ValueError('ledger46 rate exceeds development bound')

def development_ledger46(bundle,rate,path=None,run_id=None,*,resume_of=None):
    """Only already-bounded supplied arrays; never reread market files for hashing."""
    validate_development46(bundle,rate)
    path=Path(path) if path is not None else R.CEL/'attempts46.jsonl';run_id=run_id or uuid.uuid4().hex
    folder=path.parent/'attempt46_manifests';folder.mkdir(parents=True,exist_ok=True)
    token=hashlib.sha256(run_id.encode()).hexdigest()[:16]
    directories={Path(__file__).resolve().parent,Path(__import__('cel_dannye').__file__).resolve().parent}
    source={'version':U.VERSION,'files':{str(p):_sha46(p) for d in directories for p in sorted(d.glob('*.py'))}}
    inputs=input_state46(bundle,rate)
    sp=folder/(token+'.source.json');ip=folder/(token+'.input.json')
    for p,value in ((sp,source),(ip,inputs)):
        with p.open('x') as handle:json.dump(value,handle,sort_keys=True,indent=2);handle.write('\n')
    return AttemptLedger46(path,run_id,sp,ip,resume_of=resume_of)

def add_k46(df,previous):
    out=df.copy()
    for col,key in [('K','mera'),('K_t','mera_t')]:
        values=dict(zip(out.name,out[key]))
        out[col]=[np.mean([values[n]]+[values[x] for x in G.neighbours_names(n)]) for n in out.name]
    out['admitted']=[M.admitted(r.sharpe,r.sharpe_h1,r.sharpe_h2,r.sharpe_next) for r in out.itertuples()]
    return out

def run_krug46(bundle,rate,previous,control_wr,log=print,*,ledger=None,series_sink=None):
    # Card46: lag1 autocorrelation, downside squares, gap/body disagreement; legacy columns unchanged.
    if not isinstance(ledger,AttemptLedger46):raise ValueError("full17 round46 requires frozen scientific attempt ledger context")
    validate_development46(bundle,rate)
    rows=[];stats={};orig={}
    ledger.assert_inputs(bundle,rate)
    reference=R13.wides13(bundle,G.all_by_name46()[G.CONTROL])[0]
    for i,pt in enumerate(G.krug46(),len(previous)+1):
        ledger.assert_inputs(bundle,rate)
        ledger.started(pt.name)
        try:
            wc,wn=R13.wides13(bundle,pt)
            assert (abs(wc.P).sum(axis=1)/M.NT).max()<=1+1e-9
            orig[pt.name]=PICK.orig_share(wc,M.rows_of(wc,*R.WIN['full']))
            rows.append(dict(num=i,name=pt.name,strat=pt.strat,tf=pt.tf_label,params=pt.params,sides='L',filt=pt.filt,a=pt.a,b=pt.b,
                             **R6.eval6(wc,wn,rate,pt.strat),krug=46,fam=pt.fam,base=pt.base,wts=pt.wts,dd_port=R4.port_dd(wc)))
            mk,cache=R24.market_of(bundle,pt)
            used=M.rows_of(wc,*R.WIN['full'])
            per=M.ticker_rows(wc,used,__import__('cel_dannye').TICKERS)
            detail=[]
            for j,t in enumerate(__import__('cel_dannye').TICKERS):
                live=used&wc.M[:,j]&(abs(wc.P[:,j])>0)
                detail.append({'ticker':t,'days':int(live.sum()),'wr_orig_ticker':float(per.loc[per.ticker==t,'win_rate'].iloc[0])})
            net=(wc.G[used]-wc.C[used]).mean(axis=1)
            refnet=(reference.G[used]-reference.C[used]).mean(axis=1)
            duplicate=all(np.array_equal(getattr(wc,k)[used],getattr(reference,k)[used]) for k in ('P','G','C'))
            correlation=float(np.corrcoef(net,refnet)[0,1]) if min(np.std(net),np.std(refnet))>0 else None
            stats[pt.name]={**R32.point_stats32(bundle,pt,wc),**S.diagnostics(mk,pt,cache),**S.bar_weight_stats(mk,pt,cache),'individual':detail,'nominal_legacy_scale':float(wc.scale),
                            'sharpe_calendar':round(rows[-1]['sharpe']*np.sqrt(int(used.sum())/7/252),3),
                            'commission_total_pct':float(wc.C[used].mean(axis=1).sum()*100),
                            'base_net_correlation':correlation,'exact_base_duplicate':bool(duplicate)}
            if series_sink is not None:series_sink(pt,wc,wn)
        except U.UnitPricingError as error:
            ledger.blocked_unit(pt.name,str(error))
            raise
        ledger.assert_inputs(bundle,rate)
        ledger.completed(pt.name)
        log(f'{i-len(previous)}/24')
    df=R9.add_kal9(add_k46(pd.DataFrame(rows),previous)[R6.COLS6],previous)
    duplicates=[n for n,s in stats.items() if s['exact_base_duplicate']]
    return df,stats,PICK.selection46(df,control_wr,orig,duplicates)

def split46(df): return df[df.krug<46],df[df.krug==46]

