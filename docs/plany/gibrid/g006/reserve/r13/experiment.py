"""Build and freeze R13 codes/levels first. Join targets and score only afterwards."""
import csv
from collections import defaultdict
from datetime import date
from fractions import Fraction as Q
import hashlib
from pathlib import Path
import subprocess
import sys
import math
import pandas as pd

import decision
import metrics
from selection import (NAMES,MEM,POLICIES,CONTRASTS,BRK,quarter,blocks,training,
                       profiles,fit,apply,keys)

HERE=Path(__file__).resolve().parent
RES=HERE.parent
ROOT=RES.parents[4]
CARD=RES/'R13.md'
OUT=HERE/'out'
SHA='4a6d3264479ed66b574fac652baa3ca6b0a5c5bbaf74d35b60e0a392cd1aaaae'
SOURCE=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
SPEC={2016:(10955,'2016-12-30','48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b'),
      2018:(19557,'2018-12-29','71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc')}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def preflight():
    if not __debug__ or OUT.exists() or sys.argv[1:]!=['--approved-r13']:
        raise ValueError('single authorised R13 only')
    if ROOT.name!='PhD_Vol_trading_gl3v_gibrid' or git('branch','--show-current').strip()!=b'gl3-v-gibrid':
        raise ValueError('workspace')
    assert sha(CARD.read_bytes())==SHA
    assert git('show','617db2c38:'+str(CARD.relative_to(ROOT)))==CARD.read_bytes()
    tests=subprocess.check_output([sys.executable,'-B','-W','error','-m','pytest','-q',
                                   '-p','no:cacheprovider','test_r13.py'],cwd=HERE)
    OUT.mkdir(exist_ok=False)
    (OUT/'tests.txt').write_bytes(tests)


def read(end):
    n,last,expected=SPEC[end]
    day=pd.Timestamp(end,12,31)
    x=pd.read_parquet(SOURCE,columns=['ticker','date','rv'],filters=[
        ('date','>=',pd.Timestamp('2014-01-01')),('date','<=',day)])
    x=x.sort_values(['ticker','date']).reset_index(drop=True)
    digest=sha(pd.util.hash_pandas_object(x,index=False).to_numpy().tobytes())
    assert len(x)==n and digest==expected and set(x.ticker)==set(NAMES)
    assert x.date.min()==pd.Timestamp('2014-06-09') and x.date.max()==pd.Timestamp(last)
    assert x.date.dt.normalize().equals(x.date) and x.notna().all(axis=None)
    assert not x.duplicated(['ticker','date']).any() and x.rv.ge(0).all() and x.rv.map(math.isfinite).all()
    return x,dict(branch='E'+str(end),end=day.date(),rows=n,sha=digest)


def dump(out,filename,rows,fields=None):
    if fields is None:
        fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/filename).open('x') as fp:
        w=csv.DictWriter(fp,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def materialize(frame):
    data={}
    for name,q in frame.groupby('ticker',sort=False):
        data[name]=[(d,i,float(y)) for i,(d,y) in enumerate(zip(q.date.dt.date,q.rv))]
    return data


def tag(meta,rows):
    return [{**meta,**row} for row in rows]


def block(name,records,h,cut,stop):
    rows=defaultdict(list)
    sample=training(records,h,cut)
    groups,params,eligible,calibration,n,k=fit(sample)
    count=len(sample)
    full=params['all']
    active=count>=22
    for label,group in groups.items():
        for key,(num,total) in group.items():
            state=key[1:]
            mu=params[label][key]
            rows['params'].append(dict(excluded=label,rule=key[0],
                x=state[0] if state else None,z=state[1] if len(state)>1 else None,
                n=num,S=str(total),mu_exact=str(mu) if mu is not None else '',
                mu=float(mu) if mu is not None else None))
    rows['calibration']=calibration
    matured={}
    for s,(v,_,y) in zip(records,h[22:]):
        if v>=cut:
            break
        status='break' if name=='IRAO' and v==BRK else 'ok' if s['ok'] else 'unavailable'
        rows['maturity'].append(dict(date=s['date'],tp=v,status=status))
        if status=='ok':
            matured[s['date']]=v
    assert len(matured)==count
    for row in records:
        t=row['date']
        if not cut<=t<stop:
            continue
        act=apply(row,full,eligible,active,n,k)
        f=dict(date=t,**{r:row['E'+str(act[r])] for r in POLICIES})
        rows['forecasts'].append(f)
        rows['codes'].append(dict(date=t,**act,ok=row['ok'],active=active))
    codes=rows['codes']
    hits=sum(c['candidate'] for c in codes)
    accepted=sum(c['kept'] for c in codes)
    control=sum(c['control'] for c in codes)
    rows['support'].append(dict(n=count,active=active,quarters=len(groups)-1,
        first_t=min(matured,default=None),last_t=max(matured,default=None),
        first_v=min(matured.values(),default=None),last_v=max(matured.values(),default=None),
        N=n,k=k,nondegenerate=0<k<n,threshold=k*2**256,
        calls=len(codes),eligible=sum(a['ok'] for a in codes),
        candidates=hits,kept=accepted,control=control,
        rate_C=accepted/hits if hits else None,rate_TC=control/hits if hits else None,
        rate_gap=(accepted-control)/hits if hits else None))
    return rows,full['U',],0<k<n


def freeze(inputs,out):
    saved=defaultdict(list)
    memory={}
    repeat={}
    for end,df in inputs.items():
        branch=f'E{end}'
        data=materialize(df)
        frames=profiles(data)
        for name in NAMES:
            saved['history'].extend(tag(dict(branch=branch),frames[name]))
        for label,cut,stop in blocks(end):
            tags=dict(branch=branch,block=label,h=22)
            print('freeze',branch,label,flush=True)
            means={}
            valid={}
            forecasts=[]
            for name in NAMES:
                results,means[name],valid[name]=block(name,frames[name],data[name],cut,stop)
                if label.startswith('2015'):
                    if (name,label) in repeat:
                        assert results==repeat[name,label]
                    else:
                        repeat[name,label]=results
                for item,values in results.items():
                    saved[item].extend(tag(dict(**tags,ticker=name),values))
                forecasts.extend(tag(dict(ticker=name),results['forecasts']))
            memory[end,label]=tags,cut,stop,means,valid,forecasts
    for key,rows in saved.items():
        dump(out,key+'.csv',rows)
    digests=[dict(file=key+'.csv',sha=sha((out/(key+'.csv')).read_bytes())) for key in saved]
    dump(out,'frozen.csv',digests)
    return memory


def labels(data,forecasts,stop,external,valid):
    pos={(name,t):k for name,rows in data.items() for t,k,y in rows}
    answers=[]
    scored=[]
    for row in forecasts:
        i,t=row['ticker'],row['date']
        j=pos[i,t]+22
        v=y=None
        if j>=len(data[i]) or data[i][j][0]>=stop:
            status='unavailable' if external else 'outside'
        else:
            v,_,y=data[i][j]
            status='ok' if y>0 else 'zero'
            if y>0:
                levels={r:row[r] for r in POLICIES}
                scored.append((i,t,v,y,dict(**levels,nondegenerate=valid[i])))
        answers.append(dict(ticker=i,date=t,tp=v,rv=y,status=status))
    return answers,scored


def ledger(tags,answers,scores,trials):
    external='Q' not in tags['block']
    def item(kind,rule,ticker=''):
        info=dict(**tags,kind=kind,rule=rule,ticker=ticker,attempts=int(kind=='loss'),
                  full_openings=0,test2019_openings=0,status='ok' if scores else 'missing',
                  loss_keys=rule.replace('/',';'))
        subset=[r for r in answers if not ticker or r['ticker']==ticker]
        for s in ('ok','zero','outside','unavailable'):
            info['n_'+s]=sum(r['status']==s for r in subset)
        if scores:
            totals,byname,_=scores
            info.update(byname[rule,ticker] if ticker else totals[rule])
        if kind!='loss':
            tests=[r['status'] for r in trials if r['rule']==rule]
            info['contrast_status']=next((s for s in ('unavailable','insufficient_support','fail')
                                           if s in tests),'pass')
        return info
    output=[item('loss',r) for r in POLICIES]
    output.extend(item('contrast',r) for r in CONTRASTS)
    if external:
        output.extend(item('name',r,i) for r in CONTRASTS for i in NAMES)
    return output


def assess(memory,inputs,out):
    saved=defaultdict(list)
    all_rows=[]
    repeated={}
    for (end,block),(tags,cut,stop,means,valid,forecasts) in memory.items():
        print('score',end,block,flush=True)
        answers,scored=labels(materialize(inputs[end]),forecasts,stop,'Q' not in block,valid)
        proofs=[]
        scores=metrics.audit(scored,NAMES,means,proofs)
        trials=decision.evaluate(tags,NAMES,scores,valid)
        rows=ledger(tags,answers,scores,trials)
        if block.startswith('2015'):
            checkpoint=[{k:v for k,v in row.items() if k!='branch'} for row in rows+trials]
            if block in repeated:
                assert checkpoint==repeated[block]
            else:
                repeated[block]=checkpoint
        all_rows.extend(rows)
        saved['labels'].extend(tag(tags,answers))
        saved['score_proofs'].extend(tag(tags,proofs))
        saved['decision'].extend(trials)
        if scores:
            saved['dates'].extend(tag(tags,scores[2]))
    saved['decision'].extend(decision.summarize(saved['decision']))
    assert len(all_rows)==544 and sum(r['attempts'] for r in all_rows)==180
    assert len({tuple(r[k] for k in ('branch','block','h','kind','rule','ticker')) for r in all_rows})==544
    for key,rows in saved.items():
        dump(out,key+'.csv',rows,['branch','block','h','label','proof','nonzero_log_coefficients']
             if key=='score_proofs' else None)
    dump(out,'R13_EARLY_LEDGER.csv',all_rows)
    for row in [r for r in saved['decision'] if r['test']=='admission']:
        print(row,flush=True)
def run():
    preflight()
    inputs={}
    refs=[]
    for end in SPEC:
        inputs[end],meta=read(end)
        refs.append(meta)
    df=inputs[2018]
    pd.testing.assert_frame_equal(inputs[2016],df[df.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
    dump(OUT,'inputs.csv',refs)
    memory=freeze(inputs,OUT)
    assess(memory,inputs,OUT)
    paths=[CARD,*sorted(HERE.glob('*.py')),*sorted(OUT.glob('*.csv')),*sorted(OUT.glob('*.txt'))]
    dump(OUT,'manifest.csv',[dict(path=str(p.relative_to(ROOT)),sha=sha(p.read_bytes())) for p in paths])
    print('PASS R13 internal checks, pending independent verification.',flush=True)


if __name__=='__main__':
    run()
