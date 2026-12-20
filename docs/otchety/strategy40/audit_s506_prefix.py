"""S5-06 artificial samples only. Check completed pairs and metadata of the failed run."""
from io import BytesIO
import re

import pandas as pd
import pyarrow.parquet as pq

from audit_c131 import HERE, demand, lines, read
from audit_s504 import BASE, GIB, ROLES, digest

SOURCE = HERE/'S5/s506'
PINS = {
    'cash':'a0494e15b743afa1fa0d581a64bbb93bd700616af446cbed78d00c9480b58530',
    'positive':'6fd15d697c9b133eb3e2bbd130ff4a2b400926fe10efc202efe242bf1b027959',
}
MODES={'cash':'01','positive':'01'}
PREFIX='f8004f7923816a08f7122d0d80a9de4e3a8415fe3b309154120bd643757b6e73'
STOP_PIN='0752c86acf9260bf01f51f7f5641350f53a2b0c05e58b096a91f37b2aafec783'
ARMS='Q TA AH GA A TB BY GB B TC GC C'.split()
BOOKS=['REF118','E_REF',*ARMS,*['E_'+x for x in ARMS]]


def synthetic_rules(f):
    """The artificial prices at the decision boundaries are exact binary fractions."""
    ready=f.missing.eq(0)
    demand(((f.missing&512).ne(0)==f.ban).all(),'decision ban')
    g=f[ready]
    demand((g.own_e==g.e).all() and (g.own_f==g.f).all() and (g.f<g.e).all()
           and (g.e<g.date).all() and (g.current==4095).all() and (g.core_e==47).all()
           and (g.core_f==47).all(),'past and present')
    z=f[['c11','c12']].min(axis=1)
    w=f[['u','h']].max(axis=1)
    q=ready & (z>f.v)
    ta=q & (z>w)
    tb=q & (z>f.p)
    tc=q & (f.c10<=f.u) & (z>f.u)
    ga=ready & (f.o>w)
    gb=ready & (f.o<f.p)
    gc=ready & (f.o>f.l) & (f.o<f.u)
    return dict(Q=q,TA=ta,AH=ta & (f.o>f.u),GA=ga,A=ga & ta,
                TB=tb,BY=tb & gb,GB=gb,B=gb & tb & (f.c1<=f.p) & (f.c6>f.p),
                TC=tc,GC=gc,C=gc & tc)


def table(folder,files,arm,kind):
    prefix='selected/id_'+('S5-06:'+arm).encode().hex()+'_'
    key,=[p for p in files if p.startswith(prefix) and p.endswith('/primary/'+kind+'.parquet')]
    data=read(folder/key,files[key])
    return pq.ParquetFile(BytesIO(data)).read(use_threads=False).to_pandas(use_threads=False)


def orders(rows):
    demand(rows.kind.eq('DAY').all() and (~rows.night).all(),'day only')
    if rows.empty:
        return []
    day=rows.known.dt.normalize()
    for col,minutes in [('known',720),('target',730),('expires',730),('due',1040)]:
        demand((rows[col]==day+pd.Timedelta(minutes=minutes)).all(),col)
    return sorted(zip(day.dt.strftime('%Y-%m-%d'),rows.ticker))


def signals(folder,record):
    files=record['files']
    f=table(folder,files,'E_REF','context')
    fields=['date','ticker']
    names=sorted(f.ticker.unique())
    dates=pd.bdate_range('2015-01-01','2021-12-30').strftime('%Y-%m-%d')
    demand(len(names)==17 and list(zip(f.date,f.ticker))==[(d,p) for d in dates for p in names],'keys')
    accepted=synthetic_rules(f)
    counts={}
    for k,index in accepted.items():
        masks=table(folder,files,k,'opportunity')
        demand(f[fields].equals(masks[fields]) and masks.permission.equals(index),'permission '+k)
        keys=orders(table(folder,files,k,'requests'))
        demand(keys==list(zip(f.date[index],f.ticker[index])),'requests '+k)
        counts[k]=len(keys)
    t=record['timers']
    active=pd.DataFrame(accepted).any(axis=1)
    demand(len(f)==t['dates']==31042 and t['empty']==len(f)-active.sum() and len(counts)==t['tables']==12
           and t['requests']==sum(counts.values()),'timed population')
    demand(all(type(t[k]) is int and t[k]>0 for k in ('dense_ns','direct_ns','sparse_ns','indexed_ns')),
           'nanoseconds')
    return counts


def stopped():
    events=lines(read(BASE/'candidate506_matrix_01/wave.jsonl',STOP_PIN))
    demand(events[-1]['status']=='ERROR' and 'disk budget exhausted' in events[-1]['reason']
           and events[0]['calls_R']==0 and events[0]['mode']=='matrix','matrix stop')
    for role,expected in zip(ROLES,(26,25)):
        calls=[r['start'] for r in events if r['status']=='CALL' and r['role']==role]
        demand([r['name'] for r in calls]==['S5-06:'+k for k in BOOKS[:expected]],'call sequence')
    first,a,b,end=lines(read(SOURCE/'prefix01.jsonl',PREFIX))
    demand([r['event'] for r in (first,a,b,end)]==['START','ROLE','ROLE','VERIFIED']
           and first['wave']==STOP_PIN and end['starts']==51
           and all(r['calls']==0 for r in (first,a,b,end)),'prefix audit')
    for file,pin in first['code'].items():
        read(SOURCE/file,pin)
    for rec,role,total,ok in ((a,'author',26,26),(b,'independent',25,24)):
        demand(rec['role']==role and rec['starts']==total and rec['completed']==ok
               and rec['limit']==248*2**20-rec['oracle']['logical'],'quota')
    demand(a['observed']==a['charged']==events[30]['charged'],'completed role')
    demand(b['slot']['attempt_id']==events[-2]['start']['attempt_id'] and b['slot']['status']=='ERROR'
           and b['observed'] is None,'unobserved charge')
    ceiling=b['limit']-b['remaining']-b['margin']-16384
    demand(ceiling==b['next_max'] and (ceiling//b['unit']+1)*b['unit']==b['observed_if_role']
           and b['free_below_if_volume']==events[0]['reserve']+b['remaining']+b['margin']+16384,
           'conditional stop bounds')
    return {r['start']['attempt_id'] for r in events if r['status']=='CALL'}


def role_files(folder,scope,rows,seen):
    demand(all(x['role']==folder.name for x in rows),'role')
    inv = rows[-1]['files']
    paths = list(folder.rglob('*'))
    demand(not any(x.is_symlink() for x in paths) and len(inv)==348
           and set(inv)=={x.relative_to(folder).as_posix() for x in paths if x.is_file()},'inventory')
    demand(sum(x.endswith('.parquet') for x in inv)==288,'Parquet count')
    for path,pin in inv.items():
        read(folder/path,pin)
    reg = read(folder/'attempts.csv',inv['attempts.csv']).splitlines(keepends=True)
    hist = lines(read(folder/'selected/lifecycle.jsonl',inv['selected/lifecycle.jsonl']))
    demand([x['status'] for x in hist]==['RUN_START']+['START','SUCCESS']*26+['RUN_SUCCESS'],'lifecycle')
    demand([x['name'] for x in hist[1:-1:2]]==['S5-06:'+x for x in BOOKS],'order')
    demand(len(reg)==27 and 0<rows[-1]['charged']<=scope['cap'],'CSV or budget')
    for i,rec in enumerate(rows[3:-1]):
        demand(rec['start']==hist[2*i+1] and digest(b''.join(reg[:i+2]))==rec['csv'],'registry')
        uid = rec['start']['attempt_id']
        demand(uid not in seen and re.fullmatch('[a-f0-9]{32}',uid) and hist[2*i+2]['attempt_id']==uid,'ID')
        seen.add(uid)
    return rows[-1]['charged']


def trials():
    seen = stopped()
    demand(len(seen)==51,'previous synthetic calls')
    for mode,pin in PINS.items():
        demand(mode in MODES,'artificial mode')
        folder = BASE/f'candidate506_{mode}_{MODES[mode]}'
        log = lines(read(folder/'wave.jsonl',pin))
        demand([r['status'] for r in log]==['START']+
               (['SETUP','OPEN','BOOT']+['CALL']*26+['PUBLISHED'])*2+['SUCCESS'],'state')
        s = log[0]
        demand(s['mode']==mode and s['name']==folder.name and s['calls_R']==0
               and s['cap']==2**28 and s['reserve']>=9*GIB+2**28,'scope')
        for file,pin in s['sources']['s506'].items():
            path=(SOURCE/file).resolve(strict=True)
            demand(HERE in path.parents,'pinned code')
            read(path,pin)
        sizes = [role_files(folder/role,s,log[1+30*j:31+30*j],seen) for j,role in enumerate(ROLES)]
        result = log[-1]['result']
        demand(result['maximum']==result['ref']['max_abs_table_delta']==0
               and all(len(result['roles'][r])==17 for r in ROLES),'comparison')
        books = result['books']
        demand(set(books)==set(BOOKS[1:]),'book names')
        counts=[signals(folder/role,log[30*(j+1)]) for j,role in enumerate(ROLES)]
        demand(counts[0]==counts[1],'counts')
        demand(all(counts[0][k]==({'GC':318,'GB':174}.get(k,0) if mode=='positive' else 0)
                   for k in ARMS),'fixture witness')
        report=result['coverage']
        demand((report['primary'],report['extra'],report['count'],report['omissions'])==(25,16,80,1640),
               'coverage')
        demand(report['empty']==80 and report['enough']==report['supported']==0,'no sample')
        timers=[log[30]['timers'],log[60]['timers']]
        print(mode,sizes,counts[0],report['supported'])
        for t in timers:
            print(t['requests'],*[round(t[k+'_ns']/1e9,6) for k in ('dense','sparse','direct','indexed')])
    demand(len(seen)==51+len(PINS)*52,'distinct calls')


if __name__=='__main__':
    trials()
