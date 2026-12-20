"""Audit already registered screen contrasts and the real primary count, not new forecasts."""
from audit_information import HERE, S2, D, PLANS, HASH, inputs, table, need
from datetime import datetime, timezone
from collections import Counter
import os, json, re, sys

REF='e6d2f2bee5da03a7e1b37bd4fcedeec067106fb0'
PIN='aaf3b8194f4e2361361b9f6bbb9a3ec088faa048253cda5fa30ad56ce5015a86'
FILES=['audit_value427.py','test_audit_value427.py','audit_information.py']
PINS=[
    'cbe3202af9a94ed2838f59557499e18b4e15ba49366dc2763586d12af86f3e33',
    '7fd035153717991df88744f06e928cef70df9a363def5742ff1c0ad85bdb27ee',
    'ad63898c7ff87e52a959ab35e9e86a21a39cee5ec6244254c1d2a5339b240129',
    'd6374017a53499072289d2c521d85b570cd6b0a9925bd62ded0e8379fc0f5a16',
    'aa80aeced74041db61d12b32855454c427765721a2741489b8c8e13d0697e77c',
    'ed1b3898f9b2aaa2d69bb0df48a9f8c578b13a07184418927ad0fe596d6a44c0',
    'ea973042e9ae131ccad16ceca42273cd790f6c4da35d5cb8c957e745177f2c7f',
    'cb3f612a2cd3a8859ea6518cf98d61cbe8870bf5da9b5797bd4a4d3f48a19224',
    '817d4a03eba547f8ecd142679422f8f4ea1137c7634fb9e75c71f6818f453fcf',
    '75894611b14acac7599651758f6524dd3875e7ebe7c7626c06a2f1fd2677a989',
]
COUNTS=(626,836,659,671,780,891,968,957,1056,1067)
SCREENS=(76,88,76,88,76,176,176,176,176,176)


def validate(n,r,o):
    uid=o['id']
    v='v2' if n==423 and r['role']=='screen' and '.v2.' in uid else 'v1'
    need(uid==r['id']=='.'.join(['S2','10',str(n),v,r['role'],r['environment'],r['target'],r['metric']]),uid)
    need(r['family']==o['family'],uid)
    q=D(o['p_upper'])
    need(q.is_finite() and 0<=q<=1 and (q==1 or (o['p_raw'] and q==D(o['p_raw']))),uid)
    values=tuple(D(o[k]) if o[k] else None for k in ('before_2019','since_2019'))
    need(all(x is None or x.is_finite() for x in values),uid)
    sign='incomplete' if None in values else 'positive' if min(values)>0 else 'failed'
    need(o['joint_sign']==sign,uid)
    if n==423 and r['role']=='screen' and v=='v1':
        need(o['attempt']=='s423a' and values==(None,None) and q==1 and not o['p_raw'],uid)
        return None
    return values


def compare(values,env,tag,k):
    z=values[env,tag,k]
    def single(code):
        key=env,code,k
        if key not in values:
            need(env.startswith('late') and code in ('X','Q'),key)
            key=env.replace('late','t'),code,k
        return values[key]
    for a,b,v in zip(single(tag[0]),single(tag[1]),z):
        if a is None or b is None:
            need(v is None,tag)
        else:
            # Printed gains vs zero may share a huge common term. Test at their own scale.
            need(v is not None and abs(a-b-v)<=D('1e-8')+D('1e-11')*max(abs(a),abs(b),abs(v)),(env,tag,k))
    return z


def audit(load,emit):
    registry=table(load(S2+'RESULTS.csv',PIN))
    need(len(registry)==10,'scope')
    seen=set()
    powers=[]
    for i,rec in enumerate(registry):
        n=418+i
        need(rec['round']==str(i+1) and rec['plan_sha256']==PLANS[S2] and
             rec['report']==f'REPORT{n}.md' and rec['decision'] in ('REJECT','INSUFFICIENT'),n)
        report=load(S2+rec['report'],rec['report_sha256'])
        view=table(load(S2+f'VIEWS{n}'+('b' if n==423 else '')+'.csv',PINS[i]))
        obs=load(S2+f'OUTCOMES{n}.csv')
        need(HASH(obs).encode() in report,n)
        outcomes=table(obs)
        need(len(view)==len(outcomes)==COUNTS[i],n)
        if n==423:
            prior=table(load(S2+'VIEWS423.csv','c055c15f23460426058a8ac46275b74338b2f4d7246e991db94a54c99b1ab781'))
            need([x for x in view if '.v2.' not in x['id']]==prior,'original views')
        screen={}
        primary={}
        for r,o in zip(view,outcomes):
            v=validate(n,r,o)
            need(o['id'] not in seen,'duplicate')
            seen.add(o['id'])
            if r['family']=='primary':
                need(r['environment']=='base' and r['role']=='run' and r['metric']=='difference','primary')
                primary[r['target']]=o['joint_sign']
            if v is not None and r['role']=='screen':
                screen[r['environment'],r['target'],r['metric']]=v
        need(set(primary)=={'AT','BT','CT'} and len(screen)==SCREENS[i]-(88 if n==423 else 0),n)
        for env,tag,k in screen:
            if len(tag)==2:
                compare(screen,env,tag,k)
        emit('VERIFIED',number=n,decision=rec['decision'],rows=len(view),screen=len(screen),
             primary=primary,signs=Counter(r['joint_sign'] for r in outcomes))
        for env in sorted({k[0] for k in screen}):
            for tag in ('IX','JQ'):
                q=screen[env,tag,'mse_gain']
                net=screen[env,tag,'net']
                flag='unusable' if (n,tag)==(422,'JQ') else 'absent' if None in (*q,*net) else 'scored'
                good=flag=='scored' and min(*q,*net)>0
                powers.append((n,env,tag,good))
                emit('RESULT',number=n,environment=env,tag=tag,error_gain=q,net=net,status=flag,both=good)
    need(len(seen)==8511 and len(powers)==112,'all published contrasts')
    emit('TOTAL',m=1083+len(seen),primary=1083+30,passed=sum(v for *_,v in powers),
         count=len(powers),stop=88)


def run(trial):
    ref=REF
    need( re.fullmatch('[0-9]{2}',trial),'scope')
    with (HERE/f'value427_{trial}.jsonl').open('x') as out:
        def emit(event,**fields):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                                  **fields),default=str,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',ref=ref,code={p:HASH((HERE/p).read_bytes()) for p in FILES},calls=0)
        try:
            load=inputs(ref,emit)
            audit(load,emit)
        except BaseException as e:
            emit('STOP',reason=str(e)[:250])
            raise
        emit('PASS',calls=0)


if __name__=='__main__':
    run(*sys.argv[1:])
