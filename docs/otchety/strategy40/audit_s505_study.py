"""Verify S5-05 receipts. The artificial coordinate discrepancy never qualifies on R."""
from io import BytesIO
import json
import re
import sys

import pyarrow.parquet as pq

from audit_s505_order import DIR,FAIL,FRONT,records,relations
from audit_s505_pair import comparison
from audit_s505_run import BASE, BOOKS, CHECK, HERE, PINS, ROLES, decode, demand, digest, lines, read

MIB=2**20
WITNESS=dict(num='01',cash='260607d262f6a623bb603d8a25c8e3420de143aaccf1c5fc13d4dfb2e92462c8',
             positive='07cd9e28cc6de314eef393711a963703ff6d57326acb2467334565e590e867e3',
             matrix='60f1ea73bbe6fcc485b0b151f23521f9326476e7984a37d37781ca3441af6666')
ORIGINAL={**{k:WITNESS[k] for k in PINS},'matrix':FAIL}
FIELDS=set(('slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units '
            'dividends scores risk moves differences composition windows shapes states components '
            'reserve attrition intersections season delay support exclusions funnel maxT').split())


def study_code():
    code=lines(read(DIR/'study505_cash_01.jsonl',WITNESS['cash']))[0]['code']
    for name in ['PROTOCOL.md',*(p.name for p in DIR.glob('*.py'))]:
        read(DIR/name,code[name])
    return code


def bound_code(original):
    folder=HERE/'S5/strict05'
    pin='0fd6a14afecbca4d015178a5ca22020f54a3c608cc1fc3297b9914b954267b7e'
    read(folder/'bound.py',pin)
    code=lines(read(folder/'matrix02.jsonl',WITNESS['matrix']))[0]['code']
    return dict(bound=pin,original=original,supplement=code,matrix=WITNESS['matrix'])


def additional(entries):
    folder=HERE/'S5/strict05'
    log=lines(read(folder/'matrix02.jsonl',WITNESS['matrix']))
    a,b,end=log[0],log[1],log[-1]
    demand([r['event'] for r in log]==['START','BOUND']+['RELATIONS']*18+['SUCCESS'] and
           not any(r['calls'] for r in log),'matrix recheck')
    demand(a['mode']=='matrix' and a['version']=='02' and a['original']==ORIGINAL and
           a['diagnosis']==FRONT and b['files']=={r['role']:r['files'] for r in entries
                                                  if r['event']=='PUBLISHED'},'original bindings')
    for path in [folder/'METHOD.md',folder/'recheck.py',folder/'test_recheck_s505.py',
                 HERE/'S5/audit05/matrix_front.py']:
        read(path,a['code'][path.name])
    pairs=[p for r in log[2:-1] for p in r['rows']]
    desc=lines(read(HERE/'S5/audit05/front01.jsonl',FRONT))
    expected=[p for r in desc for p in r.get('items',[])]
    packed=(json.dumps(pairs,sort_keys=True,separators=(',',':'))+'\n').encode()
    demand(pairs==expected and digest(packed)==end['graph'] and end['coordinates']==4 and
           end['edge_changes']==0 and end['status']=='COORDINATE_DISAGREEMENT','recorded conflicts')
    demand(len(records())==288,'signed pairs')
    return end


def verify(mode,sha,code,prior,approval=None):
    real = mode=='R'
    if real:
        demand(approval and approval[0]['witness']==WITNESS and prior==0,'R only with witnesses')
        code=bound_code(code)
    else:
        demand(mode in ORIGINAL and sha==ORIGINAL[mode] and approval is None,'artificial scope')
    num = '01'
    name = f'study505_{mode}_{num}'
    entries = lines(read(DIR/(name+'.jsonl'),sha))
    first,end = entries[0],entries[-1]
    sequence = ['START']+(['STEP']*28+['PUBLISHED'])*2+['ERROR' if mode=='matrix' else 'SUCCESS']
    demand([r['event'] for r in entries]==sequence and all(r['calls']==0 for r in entries),'sequence')
    grant,pin = approval if real else (None,PINS[mode])
    demand(first['mode']==mode and first['num']==num and first['code']==code and first['pin']==pin
           and first['approval']==grant and first['bound']==48*MIB
           and first['reserve']==(1024 if real else 9472)*MIB,'scope')

    root = BASE/name
    demand({p.name for p in root.iterdir()}==set(ROLES),'roles')
    size,layouts = prior+MIB,[]
    for i,role in enumerate(ROLES):
        steps = entries[1+29*i:30+29*i]
        demand(all(r['role']==role for r in steps)
               and [r['book'] for r in steps[:-1]]==['input',*BOOKS,'comparisons'],'steps')
        pub,folder = steps[-1],root/role
        layout = {}
        demand(set(pub['files'])==FIELDS and {p.name for p in folder.iterdir()}==
               {k+'.parquet' for k in FIELDS},'inventory')
        for key,f in pub['files'].items():
            file = folder/(key+'.parquet')
            buf = read(file,f['sha256'])
            demand(f['charged']==max(file.stat().st_blocks*512,len(buf))+4096,'allocation')
            demand(len(buf)==f['bytes']<=f['charged'] and pq.read_metadata(BytesIO(buf)).num_rows
                   ==f['rows'],'size or footer')
            layout[key] = f['rows']
            size += f['charged']
        layouts.append(layout)
        demand(pub['charged']==size,'publication cost')
    demand(layouts[0]==layouts[1] and size<=48*MIB,'role layouts')
    if mode=='matrix':
        demand(sha==FAIL and size==6979584 and code==study_code(),'old stop')
        end=additional(entries)
        size+=MIB
        demand(size==end['spent']<=48*MIB,'supplementary budget')
    else:
        demand(size==end['total']==prior+end['charged'],'totals')
        relations(end['graph'])
    demand(set(end['maximum'])==FIELDS and all(0<=v<=2e-12 for v in end['maximum'].values()),'tables')
    print(mode,len(layout),sum(layout.values()),max(end['maximum'].values()),size)
    return size


def fixtures():
    code=study_code()
    used=0
    for mode,pin in ORIGINAL.items():
        used=verify(mode,pin,code,used)
    demand(used==8028160,'synthetic total')
    return code


def permission(count,pair):
    comparison(count,pair)
    act = decode(read(HERE/'S505_COUNT_01.json',count))
    return dict(round='S505',mode='R',attempt='01',audit='01',approval='GO',calls=0,proof=CHECK,
                witness=WITNESS,pair=pair,count=count,pair_grant=digest(read(HERE/'S505_pair_01.json')),
                runs={v['role']:v['receipt'] for v in act['publications']},
                grants={v['role']:v['grant'] for v in act['publications']})


if __name__=='__main__':
    action,*args = sys.argv[1:]
    demand(all(re.fullmatch('[a-f0-9]{64}',v) for v in args),'SHA')
    if action=='fixtures' and not args:
        fixtures()
    elif action=='study' and len(args)==4:
        count,pair,grant,receipt = args
        approval = permission(count,pair)
        demand(decode(read(DIR/'act01.json',grant))==approval,'approval')
        verify('R',receipt,fixtures(),0,(approval,grant))
    else:
        raise ValueError('fixtures | study COUNT PAIR ACT RECEIPT')
