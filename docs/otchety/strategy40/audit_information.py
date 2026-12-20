"""Audit predeclared views on already published summaries. Never load a tape or rerun a model."""
import csv
from datetime import datetime, timezone
from decimal import Decimal as D
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
S2, S3 = 'S2/series10/', 'S3/series07/'
PLANS = {S2:'d59ab0d8122d34abafaef2b60c7631940843ae9c0f924c259867e6a7fd473d5f',
         S3:'d67531a613def74e669af3310f1b8ccd8dd29319111d9eda7bc6c595e41cad72'}
VIEWS = {418:('cbe3202af9a94ed2838f59557499e18b4e15ba49366dc2763586d12af86f3e33',626,76),
         419:('7fd035153717991df88744f06e928cef70df9a363def5742ff1c0ad85bdb27ee',836,88)}
SCREEN = {310:('700e7513876b590c8757aa4f789b4ec24d93af55c4d7e353c4155c379fa90181','usd'),
          314:('d2eb73f644ffb8ddf5233103002ea9e11d2ae6572573103caf3e21af2bbc6468','metals')}
HASH = lambda b: sha256(b).hexdigest()


def need(ok, what):
    if not ok:
        raise ValueError(what)


def table(b):
    return list(csv.DictReader(StringIO(b.decode())))


def inputs(ref,emit):
    def load(name,pin=None):
        f = HERE/name
        need(f.resolve(strict=True)==f,name)
        raw = subprocess.check_output(['git','show',ref+':./'+name],cwd=HERE)
        need(raw==f.read_bytes() and (pin is None or HASH(raw)==pin),name)
        emit('PIN',file=name,sha=HASH(raw))
        return raw
    return load


def plans(load, emit):
    included = {r['id'] for r in table(load('science/registry.csv')) if r['status']=='included'}
    for family, pin in PLANS.items():
        plan = table(load(family+'PLAN.csv',pin))
        need([r['round'] for r in plan]==list(map(str,range(1,41))),family)
        citations=[]
        if family==S2:
            evidence=table(load(S2+'EVIDENCE.csv','0cc63b375a97e7badfa74677a1a96e30e951fc5c2a20b2bf2a1d5d355300ae3a'))
            need(len(evidence)==40,'evidence')
            for n, (r,t) in enumerate(zip(evidence,plan),418):
                need(r['plan_sha256']==pin and int(r['number'])==n and r['round']==t['round'],n)
                citations.append(r['papers'].split())
        else:
            for r in plan:
                citations.append(['S3-'+x for x in r['history'].split('.')[0][3:].split('/')])
        need(all(c and set(c)<=included for c in citations),'reference set')
        emit('PLAN',where=family,questions=len(plan),citations=sum(map(len,citations)),
             distinct=len({i for c in citations for i in c}))


def close(a,b):
    need(abs(a-b)<=D('1e-8')+D('1e-11')*max(abs(a),abs(b)), (str(a),str(b)))


def distribution(n,view,obs):
    need(len(obs)==len(view)==VIEWS[n][1],'size')
    ids, values, names = set(),{},set()
    for r,o in zip(view,obs):
        uid='.'.join(['S2','10',str(n),'v1',r['role'],r['environment'],r['target'],r['metric']])
        need(uid==r['id']==o['id'] and uid not in ids,uid)
        ids.add(uid)
        need(r['family']==o['family'],uid)
        if r['family']=='primary':
            need(r['environment']=='base' and r['metric']=='difference',uid)
            names.add(r['target'])
        p = D(o['p_upper'])
        need(p.is_finite() and 0<=p<=1 and (p==1 or (o['p_raw'] and p==D(o['p_raw']))),uid)
        v = tuple(D(o[k]) if o[k] else None for k in ('before_2019','since_2019'))
        need(all(x is None or x.is_finite() for x in v),uid)
        sign='incomplete' if None in v else 'positive' if min(v)>0 else 'failed'
        need(o['joint_sign']==sign,uid)
        if r['role']=='screen':
            values[r['environment'],r['target'],r['metric']]=v
    need(names=={'AT','BT','CT'} and len(values)==VIEWS[n][2] and
         sum(r['family']=='primary' for r in view)==3,n)
    for (lag,tag,k),v in values.items():
        if len(tag)==1:
            continue
        def single(code):
            if (lag,code,k) in values:
                return values[lag,code,k]
            need(n==418 and code in ('X','Q') and lag.startswith('late'),tag)
            return values[lag.replace('late','t'),code,k]
        for x,y,z in zip(single(tag[0]),single(tag[1]),v):
            if x is None or y is None:
                need(z is None,tag)
            else:
                close(x-y,z)
    return values


def s2(load, emit):
    count=1083
    for n,(sha,size,_) in VIEWS.items():
        view=table(load(S2+f'VIEWS{n}.csv',sha))
        outcomes=load(S2+f'OUTCOMES{n}.csv')
        need(HASH(outcomes).encode() in load(S2+f'REPORT{n}.md'),n)
        v=distribution(n,view,table(outcomes))
        count+=size
        emit('S2',number=n,m=count,primary=1083+3*(n-417),unique=len(view),
             screen=len(v),minimum=str(D(count)/20001))
        for lag in ('t','late','t_common','late_common'):
            for tag in ('IX','JQ'):
                emit('PAIR',n=n,lag=lag,pair=tag,net=v[lag,tag,'net'],mse_gain=v[lag,tag,'mse_gain'])


def aggregate(parts, full):
    need(sum(r['n'] for r in parts)==full['n']>0,'count')
    for k in ('orders_changed','fills_changed','both','base_net','new_net','net_delta',
              'gross_delta','fee_delta','added_net','dropped_net','joint_losses'):
        close(sum(r[k] for r in parts),full[k])
    for k in ('base_mse','new_mse'):
        close(sum(r[k]*r['n'] for r in parts)/D(full['n']),full[k])
    for r in [*parts,full]:
        for a,b in [('new_net','base_net'),('added_net','dropped_net'),('gross_delta','fee_delta')]:
            close(r[a]-r[b],r['net_delta'])


def s3(load, emit):
    seen=set()
    for n in range(310,315):
        manifest=load(S3+f'views{n}_01.json',SCREEN[n][0] if n in SCREEN else None)
        doc=json.loads(manifest)
        need(doc['ordinary']==list('ABC') and doc['number']==n and doc['attempt']=='01',n)
        need(doc['family']==('usd' if n<314 else 'metals'),n)
        start,*_,end=map(json.loads,load(S3+f'log{n}.jsonl').splitlines())
        need(start['event']=='START' and start['external']==doc and end['event']=='COMPLETE',n)
        need(start['files']['PLAN.csv']==PLANS[S3] and
             start['files'][f'views{n}_01.json']==HASH(manifest),n)
        ids={(n,t) for t in doc['previews']}
        need(len(ids)==len(doc['previews'])==(49 if n in SCREEN else 27),n)
        seen.update(ids)
        result=json.loads(load(S3+f'out{n}.json',end['result']),parse_float=D)
        m=3710+(n-309)*3+len(seen)
        need(all(r['extended_dsr']['N']==m for r in result['candidates'].values()),n)
        emit('S3',number=n,m=m,extra=len(ids))
        if n not in SCREEN:
            need('screens' not in result['evidence'],n)
            continue
        screens=result['evidence']['screens']
        need(set(screens)=={'normal','late'},n)
        for lag,data in screens.items():
            res=data['results']
            need(not data['unresolved'],'censored')
            for i,t in enumerate(('RES/X','RAW/X','RES/RAW','Q/X','QRES/Q','QRES/X')):
                full=res['total'][i]
                for split in ('parts','year','symbol','available'):
                    aggregate([g[i] for g in res[split].values()],full)
                for part in ('first','second'):
                    off,on=[res['available'][part+k][i] for k in '01']
                    whole=res['parts'][part][i]
                    aggregate([off,on],whole)
                    if n==314 and i in (0,1,2,4):
                        need(not off['orders_changed'] and not off['fills_changed'] and
                             off['net_delta']==0 and off['new_mse']==off['base_mse'],t)
                    if t=='QRES/Q':
                        emit('MASK',n=n,lag=lag,part=part,rows=whole['n'],present=on['n'],
                             changed=on['fills_changed'],without=off['fills_changed'],
                             net=whole['net_delta'],updated=on['net_delta'],missing=off['net_delta'],
                             absolute=whole['new_net'],mse_gain=on['base_mse']-on['new_mse'])


def run(ref, trial):
    need(re.fullmatch('[0-9a-f]{40}',ref) and re.fullmatch('[0-9]{2}',trial),'scope')
    with (HERE/f'information_{trial}.jsonl').open('x') as out:
        def emit(event,**fields):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                                  **fields),default=str,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',ref=ref,code=HASH(Path(__file__).read_bytes()),calls=0)
        try:
            load=inputs(ref,emit)
            plans(load,emit)
            s2(load,emit)
            s3(load,emit)
        except BaseException as e:
            emit('STOP',reason=str(e)[:250])
            raise
        emit('PASS',calls=0)


if __name__=='__main__':
    run(*sys.argv[1:])
