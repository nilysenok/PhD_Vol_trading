"""Authenticated S5-07 study. Fixture validation and R have disjoint starts and inputs."""
from collections import Counter
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import pandas as pd

from capital05_money import WEIGHT
from control05_scores import emit
from report07 import export
from s507 import check
from s507.admission import Grant, receipt, valid, STAMP
from s507.schema import NAMES
from s507.storage import MIB, packed, directory_sync
from study05.quota import total_previous
from study07 import runner, source
from study07.signs import signature, CHAINS
from study07.source import (HERE, HOME, TEMP, ROLES, VERSION, SYNTH, digest, checked_bytes,
                            parse_entry, require, inspect, saved, compatible)

FOLDER=HERE/'strict07'
CHECK=HERE/'s507/check02.jsonl'
PIN='e8ddbfb9ce531502ec62de348f98395a052741fa8e903e7f5f1717e20d43996c'
WITNESS=dict(version=VERSION,**export.FIX)
TEST=FOLDER/'fixtures01.jsonl'
RESERVE=(1+9)*1024*MIB
LIMIT=48*MIB


def pinned(path,sha):
    raw=checked_bytes(path)
    require(valid(sha) and digest(raw)==sha,'wrong SHA '+path.name)
    return raw


def code():
    original=source.code()
    output=export.code()
    require(digest(packed(original))==export.PIN and
            digest(packed(output))=='3c75fb4d471c7ec41f6b0269d77fb53c75a4555f43a1e12f0d81d0b2f3301b2c',
            'changed study or export')
    modules={p.name:digest(checked_bytes(p)) for p in [*FOLDER.glob('*.py'),*FOLDER.glob('*.md')]}
    modules['report07/UNITS.md']=digest(pinned(HERE/'report07/UNITS.md','86247d1631176e3afa81214bed8b4d74f5c79468787c3e9f52d8e2784c034119'))
    return dict(modules=modules,original=original,output=output,proof=PIN,witness=WITNESS)


def check_method(before):
    rows=list(map(parse_entry,pinned(CHECK,PIN).splitlines()))
    require([e['status'] for e in rows]==['START','BOUND','TEST','CONTROL','PLACEMENT',
            'PAIR','PAIR','PAIR','PASS'] and rows[0]['version']=='02' and
            rows[0]['expected']==check.expected() and rows[1]['sources']==check.current() and
            rows[-1]['all_ids']==rows[-1]['original_calls']==156 and
            rows[-1]['source_sha']==digest(packed(rows[1]['sources'])) and
            all(r['calls_R']==0 for r in rows),'CHECK binding')
    require(rows[1]['sources']['prior_check']['stop']==check.recovery.STOP,'prior CHECK')
    require({e['item']['name']:e['item']['journal'] for e in rows if e['status']=='PAIR'}==SYNTH,
            'pair proofs')
    require(before==code(),'source drift')


def assessment(tables):
    out={}
    for key,n in [('support',80),('complete',80),('exclusions',1640)]:
        frame=tables[key]
        require(len(frame)==n,'contrast inventory')
        out[key]=dict(Counter(signature(r) for r in frame.itertuples()))
    links=set(tables['support'].evidence)
    require(len(links)==1 and valid(next(iter(links))),'chain')
    groups=tables['shapes'].loc[lambda t:t.stage=='weighted'].set_index(['book','part','side'])
    require(len(groups)==160 and groups.index.is_unique,'weighted side')
    peak=0.
    count=0
    for q in tables['support'].itertuples():
        for j in (0,1):
            row=groups.loc[q.book,q.part,j]
            require(row.mass==q.weight or abs(row.mass-q.weight)<2e-12,'weight')
            if not q.weight:
                require(pd.isna(row.net) and pd.isna(row.nominal_money),'artificial mean')
                continue
            ratio=Fraction(json.loads(q.means)[j][0])
            require(Fraction(row.nominal_money)==ratio and
                    ratio-Fraction(row.nominal_rf)==Fraction(row.nominal_x),'exact weighted levels')
            error=abs(row.net/WEIGHT-float(ratio))
            require(error<=2.e-12,'mean on notional')
            peak=max(peak,error)
            count+=1
    return dict(signs=out,chain=next(iter(links)),sides=count,maximum=peak)


def strict(outputs,attempts):
    graph=runner.graph(outputs)
    peak=runner.compare(*outputs.values())
    audits=[assessment(outputs[r]) for r in ROLES]
    for k in ('signs','chain','sides'):
        require(audits[0][k]==audits[1][k],'signed ratios')
    for key in ('support','complete','exclusions'):
        for col in ('sign','fresh','exact','agreement','status','contrasts','means','prefix','within'):
            a,b=(outputs[r][key][col] for r in ROLES)
            require(a.equals(b),'different decisions '+key+' '+col)
    # Exact decisions in the downstream release are already mandatory at this step.
    reports=[export.review(outputs[r],attempts) for r in ROLES]
    runner.compare(*reports)
    for k,fields in [('stage',('required','years','decision','combined_status','money','day','primary',
                              'evening','failed','no_fills','underpowered','unstable','rejected')),
                     ('adjustment',('n','nmax','holm','raw','maxT','N','search','binary'))]:
        for col in fields:
            require(reports[0][k][col].equals(reports[1][k][col]),'release decisions '+col)
    return graph,peak,audits


def witness(mode,decode):
    require(mode in SYNTH and VERSION==dict(cash='01',positive='01',matrix='01'),'artificial only')
    log,root=runner.journal(mode,VERSION[mode])
    raw=pinned(log,WITNESS[mode])
    path,files,end=export.study(mode)
    require(root==path and len(files)==2 and len(end['graph'])==288,'signed publication')
    runner.verify_files(root,files)
    if decode:
        outputs={}
        for role in ROLES:
            tables={}
            for key,info in files[role].items():
                blob=pinned(root/role/(key+'.parquet'),info['sha256'])
                df=pd.read_parquet(io.BytesIO(blob))
                require(df.columns.is_unique and len(df)==info['rows'],'table shape')
                tables[key]=df
            outputs[role]=tables
        edges,peak,audits=strict(outputs,None)
        require(edges==end['graph'] and peak==end['maximum'] and all(
                a['chain']==CHAINS[mode] and a['signs']==end['signs']
                for a in audits),'fixture metrics')
        runner.verify_files(root,files)
    require(checked_bytes(log)==raw,'changed journal')
    result=dict(mode=mode,trial=VERSION[mode],pin=WITNESS[mode],files=digest(packed(files)),
                rows=[sum(x['rows'] for x in files[r].values()) for r in ROLES],
                edges=sum(r['edge'] for r in end['graph']),signs=end['signs'],charged=end['charged'])
    return result,end


def fixtures():
    require(not os.path.lexists(TEST),'fixture reuse')
    before=code()
    emit(TEST,'START',code=before,mode='fixtures',num='01',method=digest(packed(before)))
    try:
        require(shutil.disk_usage(TEMP).free>(9*1024+256+64)*MIB,'free space')
        check_method(before)
        ends=[]
        for mode in SYNTH:
            emit(TEST,'STEP',mode=mode)
            item,end=witness(mode,True)
            ends.append(end)
            emit(TEST,'VERIFIED',item=item)
        used=total_previous(ends)
        require(used==8568832 and TEST.stat().st_size<MIB//2,'synthetic total')
        check_method(before)
    except BaseException as e:
        emit(TEST,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(TEST,'SUCCESS',files=246,total=used)
    print(digest(packed(before)),digest(checked_bytes(TEST)),flush=True)


def validate_test(pin,before):
    rows=list(map(parse_entry,pinned(TEST,pin).splitlines()))
    require([e['event'] for e in rows]==['START']+['STEP','VERIFIED']*3+['SUCCESS'] and
            all(e['calls']==0 for e in rows) and rows[0]['code']==before and
            rows[0]['mode']=='fixtures' and rows[0]['num']=='01' and
            rows[0]['method']==digest(packed(before)) and rows[-1]['files']==246,'fixture proof')
    ends=[]
    for mode,step,row in zip(SYNTH,rows[1::2],rows[2::2]):
        require(step['mode']==mode,'order')
        item,end=witness(mode,False)
        require(row['item']==item,'fixture mismatch')
        ends.append(end)
    require(total_previous(ends)==rows[-1]['total']==8568832,'fixture quota')
    check_method(before)


def grant(raw,method):
    data=parse_entry(raw)
    require(set(data)==set('round mode attempt audit approval calls proof witness pair runs count '
                          'grants pair_grant method test'.split()),'grant fields')
    require(data['round']=='S507' and data['mode']=='R' and data['attempt']==data['audit']=='01'
            and data['approval']=='GO' and type(data['calls']) is int and data['calls']==0
            and data['proof']==PIN and data['method']==method and data['witness']==WITNESS,
            'authorization')
    for key in ('runs','grants'):
        pins=data[key]
        require(type(pins) is dict and set(pins)==set(ROLES) and all(map(valid,pins.values())) and
                len(set(pins.values()))==2,'role identities')
    require(all(valid(data[k]) for k in ('count','pair','pair_grant','method','test')),'receipt pins')
    return data


def counts(raw,data):
    counter=parse_entry(raw)
    require(counter['event']=='PASS' and counter['previous']==STAMP and
            counter['current']==dict(S5=9795,S6=11287) and type(counter['N']) is int and
            counter['N']==21082 and all(type(n) is int for n in counter['current'].values()),'counter')
    records=counter['publications']
    info={q['role']:q for q in records}
    require(len(records)==2 and set(info)==set(ROLES),'count roles')
    for role,q in info.items():
        require(q['strategy']=='S5' and q['proof']==PIN and q['files']==348 and
                q['grant']==data['grants'][role] and q['receipt']==data['runs'][role] and
                len(q['ids'])==26 and all(valid(q[k]) for k in ('registry','lifecycle')),'publication')
    require(len({i for q in records for i in q['ids']})==52 and
            len({q['run'] for q in records})==2,'duplicate starts')
    return info,counter['N']


def paired(raw,data):
    start,end=map(parse_entry,raw.splitlines())
    require(start['status']=='START' and start['proof']==PIN and start['pair']==data['pair_grant'] and
            start['grants']==[data['grants'][r] for r in ROLES] and end['status']=='SUCCESS' and
            all(type(x['calls']) is int and x['calls']==0 for x in (start,end)),'pair receipt')
    result=end['result']
    require(set(result['roles'])==set(ROLES) and all(len(result['roles'][r])==17 for r in ROLES)
            and set(result['books'])==set(NAMES[1:]) and 0<=result['maximum']<=2.e-12,'pair results')


def accepted(data,before):
    validate_test(data['test'],before)
    info,n=counts(pinned(HERE.parent/'S507_COUNT_01.json',data['count']),data)
    approval=Grant('pair','01',CHECK)
    require(approval.sha==data['pair_grant'] and approval.row['runs']==data['runs'],'comparison')
    paired(pinned(approval.root,data['pair']),data)
    grants={r:Grant(r,'01',CHECK) for r in ROLES}
    require({k:g.sha for k,g in grants.items()}==data['grants'] and all(
            g.release==approval.release and g.proof_sha==PIN for g in grants.values()),'grants')
    return grants,info,n


def publication(data,grants,info,role):
    g=grants[role]
    q=info[role]
    pinned(g.root/'run.jsonl',data['runs'][role])
    events=receipt(g)
    base=g.root/role
    require(events[1]['run_id']==q['run'] and events[-2]['charged']==q['charged'] and
            len(events[-2]['files'])==q['files'] and
            [e['start']['attempt_id'] for e in events[2:-2]]==q['ids'],'counter binding')
    pinned(base/'selected/lifecycle.jsonl',q['lifecycle'])
    pinned(base/'attempts.csv',q['registry'])
    views,meta=inspect(base,'R',role,g.evidence(),events[2:-2])
    require(meta['run_id']==q['run'],'run identity')
    return meta,((compatible(t),v) for t,v in saved(base,role,views))


def run(mode,num,sha):
    require(mode=='R' and num=='01' and valid(sha),'separate approval required')
    log=HOME/'study507_R_01.jsonl'
    root=TEMP/'study507_R_01'
    require(TEMP.resolve()==TEMP and not os.path.lexists(log) and not os.path.lexists(root),'new study')
    start=time.monotonic()
    before=code()
    method=digest(packed(before))
    act=HOME/'act01.json'
    data=grant(pinned(act,sha),method)
    emit(log,'START',code=before,mode=mode,num=num,pin=sha,approval=data,bound=LIMIT,reserve=RESERVE)
    try:
        require(LIMIT==runner.MAXIMUM and shutil.disk_usage(TEMP).free>LIMIT+RESERVE,'reserve')
        grants,info,n=accepted(data,before)
        root.mkdir()
        directory_sync(TEMP)
        used=MIB
        out,files={},{}
        for role in ROLES:
            def step(book):
                require(code()==before and grant(pinned(act,sha),method)==data,'grant drift')
                emit(log,'STEP',role=role,book=book)
            step('input')
            entry=publication(data,grants,info,role)
            out[role]=runner.measure(role,mode,*entry,step,n)
            used,files[role]=runner.write(root,root/role,out[role],used,RESERVE)
            emit(log,'PUBLISHED',role=role,files=files[role],charged=used)
            print(role,len(files[role]),sum(map(len,out[role].values())),used,flush=True)
        graph,peak,audits=strict(out,n)
        runner.verify_files(root,files)
        again,account,total=accepted(data,before)
        require(total==n and info==account,'counter drift')
        for role in ROLES:
            publication(data,again,account,role)
        require(code()==before and grant(pinned(act,sha),method)==data and
                log.stat().st_size<MIB//2 and shutil.disk_usage(TEMP).free>RESERVE,'drift')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',graph=graph,signs=audits[0]['signs'],checks=audits,maximum=peak,
         charged=used,total=used,seconds=time.monotonic()-start)
    print(mode,max(peak.values()),digest(checked_bytes(log)),flush=True)


if __name__=='__main__':
    require(__debug__,'assertions')
    os.environ['NUMBA_CACHE_DIR']=str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    if sys.argv[1:]==['fixtures','01']:
        fixtures()
    else:
        run(*sys.argv[1:])
