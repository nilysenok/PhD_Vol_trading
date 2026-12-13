# coding: utf-8
"""Round49 standard rows plus separate original-mean17 selection table."""
import numpy as np
import pandas as pd
import cel_grid49 as G
import cel_run as R
import cel_run13 as R13
import cel_run6 as R6
import cel_run9 as R9
import cel_run4 as R4
import cel_run12 as R12
import cel_metr as M
import cel_select49 as PICK
import cel_sel49 as S
import cel_run24 as R24
import cel_unit44 as U
import datetime,fcntl,hashlib,json,os,re,sys,uuid
from pathlib import Path

VOL49=R.CEL/'vol_krug49.json'
SELECTION49=R.CEL/'selection49.csv'
OUTCOMES49=R.CEL/'outcomes49.json'
CENSUS49=R.CEL/'terminal_census49.json'
def saved_paths49(cel=None):
    base=Path(R.CEL if cel is None else cel)
    return {'CEL':base,'VOL49':base/'vol_krug49.json','SELECTION49':base/'selection49.csv',
            'OUTCOMES49':base/'outcomes49.json','CENSUS49':base/'terminal_census49.json',
            'CONTROL49':base/'control49.json','DOC49':base.parent/'CEL_KRUG49.md'}

def validate_saved_paths49(saved_paths=None):
    active=saved_paths49()
    if saved_paths is None:return active
    if not isinstance(saved_paths,dict) or set(saved_paths)!=set(active):raise ValueError('round49 exact saved namespace required')
    if any(Path(saved_paths[k]).resolve()!=p.resolve() for k,p in active.items()):raise ValueError('round49 foreign/mixed saved namespace')
    return active

ADDENDUM_SHA='df78c8708c963a20a95b83efe56fe26aadafd47457e359b72f2178bf6c371d42'
MODE49='razrabotka_full17_close_next'
LEDGER_FIELDS=('time_utc','run_id','point_name','mode','sourceSHA','inputSHA','status','reason')

def _sha49(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _utc49():return datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00','Z')

def _ledger_rows49(text):
    result=[];state={};names={p.name for p in G.krug49()}
    for line in text.splitlines():
        row=json.loads(line)
        if not isinstance(row,dict) or not set(LEDGER_FIELDS)<=set(row):raise ValueError('ledger49 missing schema')
        if any(not isinstance(row[k],str) for k in LEDGER_FIELDS):raise ValueError('ledger49 fields must be strings')
        if row['mode']!=MODE49 or row['point_name'] not in names or not isinstance(row['run_id'],str) or not row['run_id']:raise ValueError('ledger49 mode/name/run')
        if row['status'] not in ('started','completed','blocked_unit') or not isinstance(row['reason'],str):raise ValueError('ledger49 status/reason')
        if row['status']=='blocked_unit' and not row['reason']:raise ValueError('ledger49 empty unit reason')
        if not row['time_utc'].endswith('Z'):raise ValueError('ledger49 UTC required')
        datetime.datetime.fromisoformat(row['time_utc'][:-1]+'+00:00')
        if any(not isinstance(row[k],str) or not re.fullmatch('[0-9a-f]{64}',row[k]) for k in ('sourceSHA','inputSHA')):raise ValueError('ledger49 manifest SHA')
        key=(row['run_id'],row['point_name'])
        if (row['status']=='started' and key in state) or (row['status']!='started' and state.get(key)!='started'):raise ValueError('ledger49 event order/repeat')
        state[key]=row['status'];result.append(row)
    return result

def attempted_names49(path,registry_names=()):
    p=Path(path);rows=_ledger_rows49(p.read_text()) if p.exists() else []
    known={q.name for q in G.krug49()}
    return (set(registry_names)&known)|{r['point_name'] for r in rows if r['status']=='started'}

def attempt_count49(path,registry_names=()):return len(attempted_names49(path,registry_names))

def _typed49(value):
    """Deterministic typed content, including None/NaN bits; never object repr."""
    if value is None:return ['none']
    if value is pd.NaT:return ['pandas_NaT']
    if isinstance(value,np.ndarray):
        data=[_typed49(x) for x in value.flat] if value.dtype.hasobject else hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        return ['ndarray',value.dtype.str,list(value.shape),data]
    if isinstance(value,pd.DataFrame):return ['frame',_typed49(value.index),_typed49(value.columns),[_typed49(value[c]) for c in value.columns]]
    if isinstance(value,pd.Series):return ['series',_typed49(value.name),_typed49(value.index),_typed49(value.to_numpy())]
    if isinstance(value,pd.Index):return ['index',type(value).__name__,_typed49(value.name),_typed49(value.to_numpy())]
    if isinstance(value,(pd.Timestamp,datetime.datetime,datetime.date,np.datetime64)):
        if isinstance(value,np.datetime64):return ['numpy_clock',value.dtype.str,value.tobytes().hex()]
        return ['clock',type(value).__name__,str(value)]
    if isinstance(value,np.generic):return ['numpy_scalar',value.dtype.str,value.tobytes().hex()]
    if isinstance(value,bool):return ['bool',value]
    if isinstance(value,int):return ['int',str(value)]
    if isinstance(value,float):return ['float64',np.float64(value).tobytes().hex()]
    if isinstance(value,str):return ['str',value]
    if isinstance(value,(tuple,list)):return [type(value).__name__,[_typed49(x) for x in value]]
    if isinstance(value,dict):
        pairs=[[_typed49(k),_typed49(v)] for k,v in value.items()]
        return ['dict',sorted(pairs,key=lambda x:json.dumps(x[0],sort_keys=True))]
    raise TypeError('ledger49 unsupported input type: '+type(value).__name__)

def _digest49(value):return hashlib.sha256(json.dumps(_typed49(value),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def _clock49(value,path):
    clock=np.asarray(value,dtype='datetime64[D]')
    if np.isnat(clock).any() or (clock>=np.datetime64('2021-12-31')).any():raise ValueError('ledger49 required clock missing/future: '+path)

def _market_clocks49(mk):
    _clock49(mk.last,'market.last')
    for tf,days in mk.cal.items():_clock49(days,'market.cal.'+tf)
    for tf,per in mk.bars.items():
        for ticker,b in per.items():
            for key in ('day','days'):_clock49(getattr(b,key),'bars.'+tf+'.'+ticker+'.'+key)
    if mk.rate is not None:_clock49(mk.rate.index.values,'market.rate.index')
    ref=mk.ref or {}
    if 'idx' in ref:_clock49(ref['idx'][0],'ref.idx.dates')
    for ticker,pair in ref.get('own',{}).items():_clock49(pair[0],'ref.own.'+ticker+'.dates')

def input_state49(bundle,rate):
    _clock49(rate.index.values,'report.rate.index')
    markets={'raw':bundle.mk}
    if callable(getattr(bundle,'market',None)):markets['dv']=bundle.market('dv')
    state={}
    for kind,mk in markets.items():
        _market_clocks49(mk)
        state[kind]={'bars':{tf:{t:vars(b) for t,b in per.items()} for tf,per in mk.bars.items()},
                     'cal':mk.cal,'ref':mk.ref,'rate':mk.rate,'ev':mk.ev,'mode':mk.mode,'last':mk.last}
    members={}
    for kind,mk in markets.items():
        if set(mk.bars['H1'])!=set(mk.bars['H4']):raise ValueError('round49 H1/H4 source universe mismatch')
        members[kind]={t:S.membership49(mk.bars['H1'][t],b).tolist() for t,b in mk.bars['H4'].items()}
    return {'version':U.VERSION,'mode':MODE49,'market_state_sha256':_digest49(state),'report_rate_sha256':_digest49(rate),'accepted_svod_sha256':_digest49(bundle.svod),
            'teacher_clock49':S.CLOCK49,'teacher_membership49':members}

class AttemptLedger49:
    """Append-only scientific receipts; controls/smoke/audit are not these trials."""
    def __init__(self,path,run_id,source_manifest,input_manifest):
        self.path=Path(path);self.run_id=run_id;self.source=Path(source_manifest);self.inputs=Path(input_manifest)
        if not isinstance(run_id,str) or not run_id:raise ValueError('ledger49 run_id required')
        for p in (self.source,self.inputs):
            if p.suffix!='.json' or not isinstance(json.loads(p.read_text()),dict):raise ValueError('ledger49 frozen JSON manifests required')
        self.sourceSHA=_sha49(self.source);self.inputSHA=_sha49(self.inputs)
        previous=_ledger_rows49(self.path.read_text()) if self.path.exists() else []
        if previous:raise ValueError('ledger49 fresh scientific ledger required; no silent resume/replay')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        receipt=self.path.parent/('receipt49_'+hashlib.sha256(run_id.encode()).hexdigest()[:16]+'.json')
        meta={'time_utc':_utc49(),'run_id':run_id,'mode':MODE49,'source_manifest':str(self.source),'input_manifest':str(self.inputs),'sourceSHA':self.sourceSHA,'inputSHA':self.inputSHA}
        with receipt.open('x') as h:json.dump(meta,h,indent=2);h.write('\n');h.flush();os.fsync(h.fileno())

    def _event(self,name,status,reason=''):
        if _sha49(self.source)!=self.sourceSHA or _sha49(self.inputs)!=self.inputSHA:raise ValueError('ledger49 frozen manifest changed')
        row=dict(time_utc=_utc49(),run_id=self.run_id,point_name=name,mode=MODE49,sourceSHA=self.sourceSHA,inputSHA=self.inputSHA,status=status,reason=reason)
        with self.path.open('a+') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX);handle.seek(0);before=handle.read()
            _ledger_rows49(before+json.dumps(row,ensure_ascii=False)+'\n')
            handle.seek(0,2);handle.write(json.dumps(row,ensure_ascii=False)+'\n');handle.flush();os.fsync(handle.fileno());fcntl.flock(handle,fcntl.LOCK_UN)

    def started(self,name):self._event(name,'started')
    def completed(self,name):self._event(name,'completed')
    def blocked_unit(self,name,reason):self._event(name,'blocked_unit',reason)

    def assert_inputs(self,bundle,rate):
        if json.loads(self.inputs.read_text())!=input_state49(bundle,rate):raise ValueError('ledger49 effective bounded input state changed')

def validate_development49(bundle,rate):
    if bundle.mode!='razrabotka' or bundle.mk.mode!='razrabotka':raise ValueError('ledger49 development mode only')
    end=np.datetime64('2021-12-31','D')
    for per in bundle.mk.bars.values():
        for b in per.values():
            days=np.asarray(b.day,dtype='datetime64[D]')
            if np.isnat(days).any() or (days>=end).any():raise ValueError('ledger49 market exceeds development bound')
    dates=rate.index.values.astype('datetime64[D]')
    if np.isnat(dates).any() or (dates>=end).any():raise ValueError('ledger49 rate exceeds development bound')

def development_ledger49(bundle,rate,path=None,run_id=None):
    """Only already-bounded supplied arrays; never reread market files for hashing."""
    validate_development49(bundle,rate)
    path=Path(path) if path is not None else R.CEL/'attempts49.jsonl';run_id=run_id or uuid.uuid4().hex
    folder=path.parent/'attempt49_manifests';folder.mkdir(parents=True,exist_ok=True)
    token=hashlib.sha256(run_id.encode()).hexdigest()[:16]
    directories={Path(__file__).resolve().parent,Path(__import__('cel_dannye').__file__).resolve().parent}
    source={'version':U.VERSION,'files':{str(p):_sha49(p) for d in directories for p in sorted(d.glob('*.py'))}}
    inputs=input_state49(bundle,rate)
    sp=folder/(token+'.source.json');ip=folder/(token+'.input.json')
    for p,value in ((sp,source),(ip,inputs)):
        with p.open('x') as handle:json.dump(value,handle,sort_keys=True,indent=2);handle.write('\n')
    return AttemptLedger49(path,run_id,sp,ip)

def family_complete49(names):
    names=set(names)
    return {f:set(G.family_nodes(f)+[n[:-3] for n in G.family_nodes(f)])<=names for f in G.FAMILY_RU49}

def k_values49(values,neighbours,*,saved_paths=None):
    """Only49 incomplete families have UNKNOWN K; old graph errors remain errors."""
    namespace=validate_saved_paths49(saved_paths)
    complete=family_complete49(values);own={p.name:p.fam.rstrip('0') for p in G.krug49()}
    old={n:nb for n,nb in neighbours.items() if n not in own}
    import cel_run48 as R48
    out=R48.k_values48(values,old)
    if any(n in own and not complete[own[n]] for n in neighbours):
        census=json.loads(namespace['CENSUS49'].read_text())
        if 'completed' in census:raise ValueError('round49 original census must not claim completed')
        status=census.pop('status',None)
        if status!='TERMINAL_CENSUS_UNFINALIZED':raise ValueError('round49 unknown K without terminal census')
        census['completed']=True;validate_saved_outcomes49(census,[n for n in values if n in own])
    for n,nb in neighbours.items():
        if n not in own:continue
        out[n]=M.k_values(values,{n:nb})[n] if complete[own[n]] else float('nan')
    return out

def add_k49(df,previous,*,saved_paths=None):
    out=df.copy()
    for col,key in [('K','mera'),('K_t','mera_t')]:
        values=dict(zip(out.name,out[key]));k=k_values49(values,{n:G.neighbours_names(n) for n in out.name},saved_paths=saved_paths);out[col]=out.name.map(k)
    out['admitted']=pd.Series([M.admitted(r.sharpe,r.sharpe_h1,r.sharpe_h2,r.sharpe_next) for r in out.itertuples()],index=out.index,dtype=bool)
    return out

def outcomes49(ledger):
    rows=[r for r in _ledger_rows49(ledger.path.read_text()) if r['run_id']==ledger.run_id];names=[p.name for p in G.krug49()]
    if len(rows)!=16 or [r['point_name'] for r in rows[::2]]!=names or any(a['status']!='started' or a['point_name']!=z['point_name'] or z['status'] not in ('completed','blocked_unit') for a,z in zip(rows[::2],rows[1::2])):raise ValueError('round49 declared8 genuine terminal census required')
    if any(r['sourceSHA']!=ledger.sourceSHA or r['inputSHA']!=ledger.inputSHA for r in rows):raise ValueError('round49 ledger manifest lineage')
    completed=[r['point_name'] for r in rows[1::2] if r['status']=='completed'];blocked=[]
    for r in rows[1::2]:
        if r['status']=='blocked_unit':
            record=json.loads(r['reason']);S.validate_refusal48(record,True);blocked.append({'name':r['point_name'],'refusal':record})
    family={f:{'status':'complete' if done else 'UNKNOWN/unit-incomplete','completed_names':[n for n in completed if n in set(G.family_nodes(f)+[x[:-3] for x in G.family_nodes(f)])],
               'blocked_names':[x['name'] for x in blocked if x['name'] in set(G.family_nodes(f)+[n[:-3] for n in G.family_nodes(f)])]} for f,done in family_complete49(completed).items()}
    return {'version':'declared8-partial-family49-v1','completed':True,'declared8':8,'started8':8,'completed_points':len(completed),'blocked_points':blocked,'valid_rows':len(completed),
            'completed_names':completed,'family_eligibility':family,'ledger_sha256':_sha49(ledger.path),'run_id':ledger.run_id,'sourceSHA':ledger.sourceSHA,'inputSHA':ledger.inputSHA,
            'science_sha256':G.SCIENCE_SHA,'addendum_sha256':ADDENDUM_SHA}

def validate_outcomes49(result,names,ledger_path=None):
    if not isinstance(result,dict) or result.get('completed') is not True or result.get('declared8')!=8 or result.get('started8')!=8 or result.get('science_sha256')!=G.SCIENCE_SHA or result.get('addendum_sha256')!=ADDENDUM_SHA:raise ValueError('round49 outcomes schema/spec')
    if any(type(result.get(k)) is not int for k in ('declared8','started8','completed_points','valid_rows')):raise ValueError('round49 outcome counts must be genuine integers')
    path=Path(ledger_path) if ledger_path is not None else R.CEL/'attempts49.jsonl'
    from types import SimpleNamespace
    proxy=SimpleNamespace(path=path,run_id=result['run_id'],sourceSHA=result['sourceSHA'],inputSHA=result['inputSHA'])
    if outcomes49(proxy)!=result or list(names)!=result['completed_names']:raise ValueError('round49 outcomes do not reproduce physical ledger/completed rows')
    return result

def validate_saved_outcomes49(result,names,ledger_path=None):
    if not isinstance(result,dict):raise ValueError('round49 outcome must be dict')
    if result.get('version')=='declared8-partial-family49-v1':return validate_outcomes49(result,names,ledger_path)
    raise ValueError('round49 unknown outcome version')

def book_stats49(mk,pt,cache=None):
    z=S.book_grid49(mk,pt,cache);grid=z['grid'];days=(grid//64).astype('datetime64[D]')
    use=days>=np.datetime64(__import__('cel_dannye').EVAL_START.date());detail=[]
    for native,held,review in zip(z['books'],z['held'],z['reviews']):
        dates,order,flags=review;selected=np.zeros(order.shape,bool)
        for i,row in enumerate(order):
            chosen=row[:3];chosen=chosen[chosen>=0];selected[i,chosen]=flags[i,chosen]
        active=dates>=np.datetime64(__import__('cel_dannye').EVAL_START.date())
        constituents=[[__import__('cel_dannye').TICKERS[j] for j in np.flatnonzero(row)] for row in selected]
        changes=[len(set(constituents[i])-set(constituents[i-1]))/3 for i in range(1,len(dates)) if active[i]]
        turnover=np.abs(np.diff(native/17,axis=0)).sum(axis=1)
        runs=sum(int((row&~np.r_[False,row[:-1]]&active).sum()) for row in selected.T)
        detail.append({'selection_runs':int(runs),'reviews':int(active.sum()),'turnover':float(np.mean(changes)) if changes else 0.,
                       'empty_fraction':float(np.mean(selected[active].sum(axis=1)<3)) if active.any() else 0.,
                       'max_live':int(held.sum(axis=1).max()) if len(held) else 0,
                       'constituents':[{'date':str(dates[i]),'tickers':constituents[i]} for i in np.flatnonzero(active)],
                       'desired_turnover':float(turnover[use[1:]].sum()) if len(turnover) else 0.})
    native=z['native'];p=z['effective']['p'];pp=z['effective']['pp'];union=np.logical_or.reduce(z['held'])
    phase_cuts={'anchor':{t:int((np.asarray(raw,bool)&~U.phase_units44(raw,mk.bars['H4'][t].day,t)).sum()) for t,(raw,mult) in z['raw']['anchor'].items()},
                'teacher':{t:int((v['h1_raw']&~v['h1_safe']).sum()) for t,v in z['teacher_source'].items()}}
    wp=S.S48.wp_series48(mk,pt,S._legacy_cache49(cache,mk));review_units=[]
    for dates,order,flags in z['reviews']:
        review_units.append([{'date':str(d),'level_invalid':int((~q['level']).sum()),'scalar_invalid':int((~q['scalar']).sum())} for d in dates for q in [U.review_quality44(mk,pt,d,wp)]])
    state_summary={};event_summary={}
    for t in z['tickers']:
        b=mk.bars['H4'][t];own_days,inverse=np.unique(b.day,return_inverse=True);years=own_days.astype('datetime64[Y]').astype(int)+1970
        core_live=np.bincount(inverse,weights=np.asarray(z['original_core'][t][0],int),minlength=len(own_days))>0
        state_summary[t]={}
        for label,by in z['raw'].items():
            raw=np.asarray(by[t][0],bool);live=np.bincount(inverse,weights=raw.astype(int),minlength=len(own_days))>0
            starts=raw&~np.r_[False,raw[:-1]];bar_year=b.day.astype('datetime64[Y]').astype(int)+1970
            if label=='teacher':
                source=z['teacher_source'][t]['h1_raw'];starts=source&~np.r_[False,source[:-1]];bar_year=mk.bars['H1'][t].day.astype('datetime64[Y]').astype(int)+1970
            state_summary[t][label]={str(y):{'raw_phases':int((starts&(bar_year==y)).sum()),'live_own_days':int((live&(years==y)).sum()),
                                    'new_vs_core_days':int((live&~core_live&(years==y)).sum()),'lost_vs_core_days':int((~live&core_live&(years==y)).sum())} for y in range(2015,2022)}
        event_summary[t]={k:int(np.asarray(v).sum()) for k,v in z['events'].get(t,{}).items() if isinstance(v,np.ndarray) and v.dtype.kind=='b'}
    return {'book_count':len(z['books']),'book_weights':z['book_weights'],'maxn':int(union.sum(axis=1).max()) if len(union) else 0,
            'maxn_by_book':[x['max_live'] for x in detail],'book_detail':detail,'sel_runs':sum(x['selection_runs'] for x in detail),
            'nominal_legacy_scale':17/3,'scale':17/3,
            'anchor_internals':{'book_count':2,'book_weights':z['anchor_internals']['book_weights'],
                'maxn_by_book':[int(h.sum(axis=1).max()) if len(h) else 0 for h in z['anchor_internals']['held']],
                'maxn':int(np.logical_or.reduce(z['anchor_internals']['held']).sum(axis=1).max()) if len(grid) else 0},'desired_weight_max':float(abs(native).max()/17),
            'desired_weight_sum_max':float(abs(native).sum(axis=1).max()/17),
            'actual_bar_weight_max':float(abs(p).max()/17),'actual_bar_weight_sum_max':float(abs(p).sum(axis=1).max()/17),
            'actual_pp_weight_max':float(abs(pp).max()/17),'actual_pp_weight_sum_max':float(abs(pp).sum(axis=1).max()/17),
            'unit_phase_cut_bars':phase_cuts,'unit_review_masks':review_units,
            'state_summary':state_summary,'event_summary':event_summary,'shared_monthly_top3':True,
            'state_reasons':{t:{str(v):int((why==v).sum()) for v in np.unique(why)} for t,why in z['reasons'].items()},
            'time_proof':'continuous source origin; original H1 phase/unit before exact actual membership; same legacy ownH4 source-event; frozen on foreign keys; shared C02 top3; one aggregate before cm/lag/fee; physical UTC completion not certified',
            'wpa_shadow_control':G.CONTROL,'unit_policy':U.VERSION,
            'phase_count_scope':'teacher phases/cuts use original H1; projected live own-days use H4; no seat-induced reset',
            'money_attribution_scope':'outer A/T structural desired diagnostics; anchor retains two internal books; no book P&L sum or standalone anchor monetary verdict; unit rejection is not alpha'}

def point_stats49(bundle,pt,wc):
    mk,cache=R24.market_of(bundle,pt)
    return {**R12.point_stats(wc),**book_stats49(mk,pt,cache)}

def validate_native49(wc,wn):
    """Required native output integrity only; no unused raw-price constraints."""
    clocks=[]
    for w in (wc,wn):
        if not np.isfinite(w.scale) or w.scale<=0 or w.scale!=17/3:raise ValueError('round49 nonfinite/invalid fixed native scale')
        d=np.asarray(w.dates)
        if d.ndim!=1 or d.dtype.kind!='M':raise ValueError('round49 native daily clock representation')
        day=d.astype('datetime64[D]')
        if np.isnat(d).any() or not np.array_equal(d,day) or np.any(np.diff(day)<=np.timedelta64(0,'D')) or (day>=np.datetime64('2021-12-31')).any():raise ValueError('round49 native missing/future/unordered clock')
        clocks.append(day)
        for key in ('P','G','C','Ct','E','M'):
            value=getattr(w,key)
            a=np.asarray(value)
            if a.shape!=(len(day),17) or not np.isfinite(a).all():raise ValueError('round49 nonfinite/malformed required native '+key)
        if np.asarray(w.M).dtype.kind!='b':raise ValueError('round49 native M must be genuine bool')
    if not np.array_equal(*clocks):raise ValueError('round49 close/next native clocks differ')

def evaluate_pair49(bundle,rate,pt,wc,wn,reference,*,num):
    """Existing row/diagnostics from supplied actual Wide; no R13 or save."""
    used=M.rows_of(wc,*R.WIN['full'])
    required=np.asarray(wc.dates)[used];reference_dates=np.asarray(reference.dates)
    for dates in (required,reference_dates):
        if dates.ndim!=1 or dates.dtype.kind!='M' or np.isnat(dates).any():raise ValueError('round49 invalid reference/required date clock')
        day=dates.astype('datetime64[D]')
        if not np.array_equal(dates,day) or np.any(np.diff(day)<=np.timedelta64(0,'D')):raise ValueError('round49 duplicate/nonordered/non-daily reference dates')
    ref_index=np.searchsorted(reference_dates,required)
    if (ref_index>=len(reference_dates)).any() or not np.array_equal(reference_dates[ref_index],required):raise ValueError('round49 reference missing exact required evaluation dates')
    wr_orig=PICK.orig_share(wc,used)
    row=dict(num=num,name=pt.name,strat=pt.strat,tf=pt.tf_label,params=pt.params,sides='L',filt=pt.filt,a=pt.a,b=pt.b,
             **R6.eval6(wc,wn,rate,pt.strat),krug=49,fam=pt.fam,base=pt.base,wts=pt.wts,dd_port=R4.port_dd(wc))
    per=M.ticker_rows(wc,used,__import__('cel_dannye').TICKERS);detail=[]
    for j,t in enumerate(__import__('cel_dannye').TICKERS):
        live=used&wc.M[:,j]&(abs(wc.P[:,j])>0)
        detail.append({'ticker':t,'days':int(live.sum()),'wr_orig_ticker':float(per.loc[per.ticker==t,'win_rate'].iloc[0])})
    net=(wc.G[used]-wc.C[used]).mean(axis=1);refnet=(reference.G[ref_index]-reference.C[ref_index]).mean(axis=1)
    duplicate=all(np.array_equal(getattr(wc,k)[used],getattr(reference,k)[ref_index]) for k in ('P','G','C'))
    correlation=float(np.corrcoef(net,refnet)[0,1]) if min(np.std(net),np.std(refnet))>0 else None
    stats={**point_stats49(bundle,pt,wc),'individual':detail,
                    'sharpe_calendar':round(row['sharpe']*np.sqrt(int(used.sum())/7/252),3),
                    'commission_total_pct':float(wc.C[used].mean(axis=1).sum()*100),
                    'base_net_correlation':correlation,'exact_base_duplicate':bool(duplicate)}
    return row,stats,wr_orig

def run_krug49(bundle,rate,previous,control_wr,log=print,*,ledger=None,series_sink=None):
    if not isinstance(ledger,AttemptLedger49):raise ValueError('full17 round49 requires scientific ledger')
    if not callable(series_sink):raise ValueError('round49 same-pass native sink required')
    validate_development49(bundle,rate);rows=[];stats={};orig={};ledger.assert_inputs(bundle,rate)
    reference=R13.wides13(bundle,G.all_by_name49()[G.CONTROL])[0]
    for i,pt in enumerate(G.krug49(),len(previous)+1):
        ledger.assert_inputs(bundle,rate);ledger.started(pt.name)
        try:
            wc,wn=R13.wides13(bundle,pt)
        except S.UnitRefusal48 as error:
            S.validate_refusal48(error.record,True);ledger.assert_inputs(bundle,rate)
            ledger.blocked_unit(pt.name,json.dumps(error.record,sort_keys=True,allow_nan=False));log(f'{i-len(previous)}/8 blocked_unit');continue
        validate_native49(wc,wn)
        row,point_stats,wr_orig=evaluate_pair49(bundle,rate,pt,wc,wn,reference,num=len(previous)+len(rows)+1)
        orig[pt.name]=wr_orig;stats[pt.name]=point_stats
        series_sink(pt,wc,wn)
        ledger.assert_inputs(bundle,rate);ledger.completed(pt.name);rows.append(row);log(f'{i-len(previous)}/8')
    ledger.assert_inputs(bundle,rate);status=outcomes49(ledger)
    if len(rows)!=status['completed_points']:raise ValueError('round49 rows versus genuine outcomes')
    census={k:v for k,v in status.items() if k!='completed'};census['status']='TERMINAL_CENSUS_UNFINALIZED'
    with CENSUS49.open('x') as h:json.dump(census,h,sort_keys=True,indent=2,allow_nan=False);h.write('\n')
    if rows:df=R9.add_kal9(add_k49(pd.DataFrame(rows),previous)[R6.COLS6],previous)
    else:df=pd.DataFrame(columns=R9.COLS9)
    duplicates=[n for n,s in stats.items() if s['exact_base_duplicate']]
    selection=PICK.selection49(df,control_wr,orig,duplicates,outcomes=status)
    with OUTCOMES49.open('x') as h:json.dump(status,h,sort_keys=True,indent=2,allow_nan=False);h.write('\n')
    return df,stats,selection

def split49(df):return df[df.krug<49],df[df.krug==49]
