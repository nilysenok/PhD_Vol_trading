"""Build and freeze R12 codes/levels first. Join targets and score only afterwards."""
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
from selection import (NAMES,MEM,POLICIES,CONTRASTS,BRK,quarter,blocks,experts,training,
                       estimate,assign,routing)

HERE=Path(__file__).resolve().parent
RES=HERE.parent
ROOT=RES.parents[4]
CARD=RES/'R12.md'
OUT=HERE/'out'
SHA='b15fc493f3674d8b624c405556e16004f126cbf5f887112715ddeac836925c7b'
SOURCE=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
SPEC={2016:(10955,'2016-12-30','48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b'),
      2018:(19557,'2018-12-29','71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc')}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def preflight():
    if not __debug__ or OUT.exists() or sys.argv[1:]!=['--approved-r12']:
        raise ValueError('single authorised R12 only')
    if ROOT.name!='PhD_Vol_trading_gl3v_gibrid' or git('branch','--show-current').strip()!=b'gl3-v-gibrid':
        raise ValueError('workspace')
    assert sha(CARD.read_bytes())==SHA
    assert git('show','42f9f7652:'+str(CARD.relative_to(ROOT)))==CARD.read_bytes()
    tests=subprocess.check_output([sys.executable,'-B','-W','error','-m','pytest','-q',
                                   '-p','no:cacheprovider','test_r12.py'],cwd=HERE)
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


def calc_block(data,levels,names,cut,stop):
    pairs={i:training(data[i],levels[i],i,cut) for i in names}
    quarters=[f'{y}Q{q}' for y in range(2014,cut.year+1) for q in range(1,5)
              if date(y,3*q-2,1)<cut]
    common,est,params,flags,ov=estimate(pairs,quarters)
    proofs=[]
    codes=assign(names,est,len(common),proofs)
    N,k,alpha,status=routing(codes)
    gate=dict(q_count=len(common),cold=['zero_quarters','one_quarter','ready'][min(len(common),2)],
              N=N,k=k,alpha=float(alpha),status=status)
    exported=[]
    decisions=[]
    for i in names:
        decisions.append(dict(ticker=i,**codes[i],**gate,
                              candidate=int(codes[i]['A']!=codes[i]['U']),
                              kept=int(codes[i]['C']!=codes[i]['U'])))
        for t in sorted(levels[i]):
            if cut<=t<stop:
                values,fb=levels[i][t]
                exported.append(dict(ticker=i,date=t,**{p:values[codes[i][p]] for p in POLICIES},
                                     **{'fb'+str(j):fb[j] for j in MEM}))
    return dict(params=params,support=flags,overlap=ov,codes=decisions,forecasts=exported,
                proofs=proofs),codes,gate,alpha


def freeze(inputs,out):
    saved=defaultdict(list)
    memory={}
    repeat={}
    for end,df in inputs.items():
        data=materialize(df)
        levels={i:experts(data[i],i) for i in NAMES}
        for name in NAMES:
            for t,(e,fb) in levels[name].items():
                saved['history'].append(dict(branch='E'+str(end),ticker=name,date=t,
                    **{'E'+str(j):e[j] for j in MEM},**{'fb'+str(j):fb[j] for j in MEM},
                    training_outcome_excluded=int(name=='IRAO' and t==BRK)))
        for label,cut,stop in blocks(end):
            tags=dict(branch='E'+str(end),block=label,h=22)
            print('freeze',end,label,flush=True)
            artifacts,codes,gate,alpha=calc_block(data,levels,NAMES,cut,stop)
            if label.startswith('2015'):
                if label in repeat:
                    assert artifacts==repeat[label]
                else:
                    repeat[label]=artifacts
            for key,rows in artifacts.items():
                saved[key].extend(tag(tags,rows))
            memory[end,label]=tags,cut,stop,codes,gate,alpha,artifacts['forecasts']
    for key,rows in saved.items():
        dump(out,key+'.csv',rows,['branch','block','h','label','proof','nonzero_log_coefficients']
             if key=='proofs' else None)
    digests=[dict(file=key+'.csv',sha=sha((out/(key+'.csv')).read_bytes())) for key in saved]
    dump(out,'frozen.csv',digests)
    return memory


def labels(data,forecasts,stop,external):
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
                scored.append((i,t,v,y,{k:row[f'E{k}'] for k in MEM}))
        answers.append(dict(ticker=i,date=t,tp=v,rv=y,status=status))
    return answers,scored


def ledger(tags,gate,answers,scores):
    external='Q' not in tags['block']
    def item(kind,rule,ticker=''):
        info=dict(**tags,kind=kind,rule=rule,ticker=ticker,attempts=int(kind=='loss'),
                  full_openings=0,test2019_openings=0,status='ok' if scores else 'missing',
                  **{k:v for k,v in gate.items() if k!='status'},routing=gate['status'])
        relevant=parents(rule)
        key=';'.join(r for r in POLICIES if r in relevant)
        info['loss_keys']=rule if kind=='loss' else key
        subset=[r for r in answers if not ticker or r['ticker']==ticker]
        for s in ('ok','zero','outside','unavailable'):
            info['n_'+s]=sum(r['status']==s for r in subset)
        if scores:
            totals,byname,_=scores
            info.update(byname[rule,ticker] if ticker else totals[rule])
        return info
    def parents(rule):
        mix=metrics.mixtures(Q(gate['k'],gate['N']) if gate['N'] else Q(0))
        return set().union(*(set(mix[a]) for a in rule.split('/')))
    output=[item('loss',r) for r in POLICIES]
    output.extend(item('expectation',r) for r in ['Bbar','Ibar','R'])
    output.extend(item('contrast',r) for r in CONTRASTS)
    if external:
        output.extend(item('name',r,i) for r in CONTRASTS for i in NAMES)
    return output


def assess(memory,inputs,out):
    saved=defaultdict(list)
    all_rows=[]
    repeated={}
    for (end,block),(tags,cut,stop,codes,gate,alpha,forecasts) in memory.items():
        print('score',end,block,flush=True)
        answers,scored=labels(materialize(inputs[end]),forecasts,stop,'Q' not in block)
        proofs=[]
        scores=metrics.evaluate(scored,NAMES,codes,alpha,proofs)
        rows=ledger(tags,gate,answers,scores)
        trials=decision.evaluate(tags['branch'],block,NAMES,gate,scores)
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
    assert len(all_rows)==1068 and sum(r['attempts'] for r in all_rows)==702
    assert len({tuple(r[k] for k in ('branch','block','h','kind','rule','ticker')) for r in all_rows})==1068
    for key,rows in saved.items():
        dump(out,key+'.csv',rows,['branch','block','h','label','proof','nonzero_log_coefficients']
             if key=='score_proofs' else None)
    dump(out,'R12_EARLY_LEDGER.csv',all_rows)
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
    print('PASS R12 internal checks, pending independent verification.',flush=True)


if __name__=='__main__':
    run()
