"""Independent development-only44 admission; NO numerical execution before GO.
CLI after root GO only: python3 proverka44.py --development44 --output result.json
"""
import sys,json,hashlib,copy,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import saved44 as A
from own44_core import TICKERS,positions,reconstruct,key_of
from own44_metrics import metrics,yearly
HERE=Path(__file__).resolve().parent;ROOT=A.ROOT;READS=[]


def pinned():
    pins=json.loads((HERE/'PINS.json').read_text())
    for path,digest in pins['files'].items():
        if A.sha(path)!=digest:raise ValueError('pinned source/input changed: '+path)
    return pins


def load_data():
    # DATA ONLY imports: no production strategy, metric, allocator or Bundle.
    sys.path.insert(0,str(ROOT/'scripts/trend'))
    import cel_dannye as D
    import cel_dannye3 as D3
    import cel_div as DIV
    reader=pd.read_parquet
    allowed={str(Path(p).resolve()) for p in (D.HOURLY,D.IMOEX,D.RATE_MACRO)}
    before=json.loads(Path('/tmp/trend43_precount/result/result.json').read_text())
    expected={str(Path(x['path']).resolve()):x['bounded_frame_sha256'] for x in before['reads']}
    def bounded(path,*args,**kw):
        path=Path(path).resolve()
        if str(path) not in allowed:raise ValueError('Unexpected raw input '+str(path))
        filters=kw.get('filters')
        if not filters or len(filters)!=1:raise ValueError('strict Arrow filter missing BEFORE IO')
        col,op,date=filters[0]
        if col not in ('datetime','date','begin') or op!='<' or pd.Timestamp(date)>pd.Timestamp('2021-12-31'):raise ValueError('Arrow bound')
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
        svod=DIV.read_svod('razrabotka');events=DIV.events_by_ticker(svod,raw.cal['D'])
        if len(svod) and svod.record.max()>pd.Timestamp('2021-12-30'):raise ValueError('dividend bound')
        DIV.check_events(raw,events);market=DIV.with_dividends(raw,events,False)
    finally:pd.read_parquet=reader
    if set(market.bars['D'])!=set(TICKERS):raise ValueError('missing ticker')
    for per in market.bars.values():
        for b in per.values():
            if b.day.max()>np.datetime64('2021-12-30'):raise ValueError('market bound')
    return market,rate


def compare(result,q):
    errors={k:0. for k in ('P','G','Gn','C','E','M','scale')};dates=result['dates']
    for j,t in enumerate(TICKERS):
        z=q[q.ticker==t].sort_values('date');want=z.date.values.astype('datetime64[D]')
        expected=dates[(dates>=np.datetime64('2015-01-05'))&result['M'][:,j]]
        if not np.array_equal(expected,want):raise ValueError('M/coverage mismatch '+t)
        ix=np.searchsorted(dates,want)
        for key,col in [('P','pos'),('G','g_close'),('Gn','g_next'),('C','cost'),('E','entries')]:errors[key]=max(errors[key],float(np.max(abs(result[key][ix,j]-z[col].values))))
        errors['scale']=max(errors['scale'],float(np.max(abs(z.scale.to_numpy()-17/3))))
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
    before=pinned();mk,rate=load_data();rawfp=fingerprint(mk)
    audit=A.audit(rate);selected=audit['selected']['G44C']
    pos,unit_diagnostics=positions(mk);own=reconstruct(mk,pos)
    diff=compare(own,A.read(A.CANDIDATE))
    values={k:metrics(own,rate,k) for k in ('full','h1','h2')};nextval=metrics(own,rate,'full','next')
    for key in values:
        for field in ('sharpe','orig17','active','dd','ret252'):
            if abs(values[key][field]-selected['metrics'][key][field])>1e-8:raise ValueError('independent aggregate mismatch '+key+' '+field)
    if nextval['sharpe']!=selected['next_metrics']['sharpe']:raise ValueError('own next Sharpe mismatch')
    if min(v['sharpe'] for v in values.values())<.92 or values['full']['orig17']<audit['control_orig17'] or values['full']['calendar_income_legacy']<14.8:raise ValueError('own development admission failed')
    causal=causal_check(mk,own)
    if fingerprint(mk)!=rawfp:raise ValueError('own raw input mutated')
    after=pinned()
    if before!=after:raise ValueError('pin metadata changed')
    result={'verdict':'ADMIT DEVELOPMENT ONLY','candidate':A.CANDIDATE,'gate_authorized':False,
            'root_changed':False,'saved24':audit,'own_candidate':{'max_diff':diff,'metrics':values,'next_metrics':nextval,
            'yearly':yearly(own,rate),'leverage_max':own['leverage_max'],'future_mutations':causal,'unit_diagnostics':unit_diagnostics},
            'reads':READS,'source_pins_count':len(before['files']),
            'limits':'Only namedC63q75 independently simulated; A/B+otherC saved aggregates only. No2022market/gate series. Author intrabar artifact absent; directmatch daily only, own intrabar leverage checked. Conditional accepted old-unit/corporate contract; no provider correction/coverage certification.'}
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'verdict':result['verdict'],'candidate':A.CANDIDATE,'diff':diff,'leverage':own['leverage_max']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--development44',action='store_true');parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if not args.development44:raise PermissionError('Explicit development44/root GO required')
    run(args.output)
