"""Cross-check only signed synthetic S6-07 receipts. Never open market files."""
from collections import Counter
import json
import re
from hashlib import sha256
from datetime import datetime, timezone
import os

from audit_c131 import HERE, demand, lines, read
from audit_s606_plan import FULL, STD, RK, META, UNIT, CAP, SCHEMA as PRIOR, bounds as template


FORECAST='a8b612dadeecebbc60ba9344f8c541dfe2e36e4b97cfed7e523f665d5826f7e3'
META07='79fecabfbf7127715ef098635d3972d246485130131ef2a1a94241a630048ab7'
CODE='79422dd65aed6fd417c952c87c62b3f37d57074572607412cbb94a4c9dbd15aa'
PAIR='f7356f3c644d8a5549da0f3133c28298c9b156f8d40f79baa330f92031caac86'
MATRIX='43a37c58f910cd4afb1412b02f3f43ca84191bfaf08656eb9776a42690255d10'
SOURCE=HERE/'S6/trajectory'
RULES='Q AS AU AL AP A BH BL B CO CH C'.split()


def pin(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def bounds():
    for key,n in template():
        part,rest=key.split('/',1)
        if part in ('source','CTRL','REF','review'):
            yield key,242 if key=='review//support' else n
        elif part in ('A','E_A'):
            for r in RULES:
                yield part.replace('A',r)+'/'+rest,n


def schema(role,current,previous,review):
    rows={}
    for e in current:
        if e['event']=='SCHEMA' and e['role']==role:
            demand(not rows.keys() & e['items'].keys(),'overlap')
            rows.update(e['items'])
    demand(len(rows)==548 and set(rows)==set(dict(bounds())),'tables')
    check,=[r for r in current if r['event']=='CHECK' and r['role']==role]
    old={e['origin']:e['items'] for e in previous if e['event']=='SCHEMA'
         and e['role']==role and e['policy']=='CTRL'}
    fields={k:[list(col) for col in r['fields']] for k,r in rows.items()}
    demand(pin(fields)==check['before']==review['before'] and
           rows['REF/primary/crossings']['rows']==490,'original schema')
    demand(Counter(k.split('/')[0] for k,v in rows.items() if not v['rows'])==
           {'CTRL':20,'REF':7},'empty')
    for key,row in old['S606'].items():
        demand(row['fields']==fields[key] and bool(row['rows'])==bool(rows[key]['rows']),'CTRL')
    stats=Counter()
    for change in check['edits']:
        k=change['key']
        p,v,t=k.split('/')
        demand(not rows[k]['rows'] and p in ('CTRL','REF') and t not in ('crossings',)
               and change['sha']==rows[k]['sha'],'editable')
        if p=='CTRL':
            reference='schemas06/S605/'+k
            src=old['S605'][k]
        else:
            reference='S607/Q/primary/'+t
            src=rows['Q/primary/'+t]
        demand(change['source']==reference and src['sha']==change['source_sha'] and src['rows']>0,'donor')
        col,=[c for c in fields[k] if c[0]==change['name']]
        demand(col[1]==change['old'] and col[1]!=change['kind'] and
               [col[0],change['kind'],col[2]] in src['fields'],'field')
        stats[p+'/'+col[1]]+=1
        col[1]=change['kind']
    expected=({'CTRL/null':17,'CTRL/double':54,'REF/null':33,'REF/double':18}
              if role=='author' else {'CTRL/null':107,'REF/null':63})
    demand(stats==expected==review['types'] and pin(fields)==check['after']==review['after'],'new schema')
    for k,n in bounds():
        demand(0<=rows[k]['rows']<=n and (not n or all(x[1]!='null' for x in fields[k])),'capacity')


def sizes(role,item,expected):
    entries = item['entries']
    demand(item['role']==role and len(entries)==item['files']==len(expected)
           and {e['key']:e['rows'] for e in entries}==expected,'table limits')
    for i,e in enumerate(entries):
        size=e['logical']
        full=(size+UNIT-1)//UNIT*UNIT+META
        charge=e['charge']
        ref=e['clone']
        demand(0<size and e['full']==full and META<=charge<=full and charge%UNIT==0
               and re.fullmatch('[a-f0-9]{64}',e['sha']),'size and hash')
        if ref is None:
            demand(charge==full,'ordinary file')
        else:
            demand(0<=ref<i,'clone source')
            parent=entries[ref]
            if e['key'].endswith('/positions'):
                demand(parent['key'].endswith('/positions'),'position blocks')
            else:
                demand(charge==META and parent['sha']==e['sha'] and parent['logical']==size,
                       'identical bytes')
    extra=16*1024**2+288*1024
    demand(item['service']+item['margin']==extra and
           sum(e['logical'] for e in entries)==item['logical'] and
           sum(e['clone'] is not None for e in entries)==item['clones'] and
           sum(expected.values())==item['rows'] and
           sum(e['charge'] for e in entries)+extra==item['reserved']<=CAP and
           sum(e['full'] for e in entries)+extra==item['without_clone']>CAP,'budget')

    return {k:item[k] for k in ('role','rows','files','clones','logical','reserved','without_clone')}


def audit(log):
    plan=lines(read(SOURCE/'forecast01.jsonl',FORECAST))
    demand([r['event'] for r in plan]==['START','PINS']+['SCHEMA','STRINGS','FORECAST']*2+['FIT'],'order')
    first=plan[0]
    demand(first['code']==CODE and first['calls']==0 and first['matrix']==MATRIX and
           first['limit']==first['other']==first['reserve']==CAP and first['metadata']==META07 and
           first['standard']==STD and first['full']==FULL,'scope')
    files=plan[1]['inputs']
    demand(pin(files)==CODE and files['metadata']==META07 and len(files['local'])==13,'code')
    for k,h in files['local'].items():
        path=(SOURCE/k).resolve(strict=True)
        demand(HERE in path.parents,'location')
        read(path,h)
    demand(files['library']=={
         'c131_budget.py':'ed99b8eb857af7f24549fb2e64f808a5d03a4dc7486c041e93a5c73740847161',
         'c131_storage.py':'395cb51747be3aa7597708fa291d4692f411f3dc7334bb89e6f0811a3d91d9ee'},'library')
    current=lines(read(SOURCE/'schemas01.jsonl',META07))
    previous=lines(read(HERE/'S6/morning/schemas01.jsonl',PRIOR))
    demand(current[0]['sources']['audit']==PAIR and current[0]['sources']['prior']==PRIOR
           and current[-1]['verified']==1096 and all(not r['calls'] for r in current),'provenance')
    read(SOURCE/'pair_audit01.jsonl',PAIR)
    expected=dict(bounds())
    demand(len(expected)==548 and sum(expected.values())==238173614,'expected')
    for role,meta,fields,table in zip(('author','independent'),plan[2::3],plan[3::3],plan[4::3]):
        demand(role==meta['role']==fields['role']==table['role'],'role')
        schema(role,current,previous,meta)
        limits=dict(trace=(6075,2223,72792800),exact=(6063,964,65903718),move_exact=(6063,964,65903718))
        total=0
        for key,(long,size,bound) in limits.items():
            n,m,cost=fields['fields'][key]
            demand(n==25*RK and m==long and long*size<=cost<=bound==fields['upper'][key],'strings')
            total+=cost
        log('ROLE',strings=total,**sizes(role,table,expected))
    return plan


def run():
    with (HERE/'s607_plan_01.jsonl').open('x') as out:
        def entry(event,**kwargs):
            row=dict(event=event,utc=datetime.now(timezone.utc).isoformat(),calls=0,**kwargs)
            print(json.dumps(row,sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        entry('START',inputs=[META07,PRIOR,FORECAST,PAIR],code=sha256(read(HERE/'audit_s607_plan.py')).hexdigest())
        try:
            audit(entry)
        except BaseException as e:
            entry('STOP',error=repr(e)[:160])
            raise
        entry('PASS',verified=1096)


if __name__=='__main__':
    run()
