"""Only signed artificial S5-04 publications. Reconstruct per-bar money before accumulation."""
from hashlib import sha256
from collections import Counter, defaultdict
from fractions import Fraction
from io import BytesIO
import math
import re
import sys

import numpy as np
import pyarrow.parquet as pq

from audit_c131 import HERE, demand, lines, read

BASE = HERE.parents[2]/'data/run/strategy40/S5'
SOURCE = HERE/'S5/s504'
PINS = {
    'cash':'796900bcf4c03674ebf32282b629db893ed3ee409140d39a63ea770bd416c197',
    'positive':'3fa647ac187904553d32e2f65531881a73ec774ae306f11372cc378c2034dae1',
    'matrix':'7e0474e76619072476e2001c7a5823e7146b5be651ed55c999f6ecf35792e382',
}
ROLES = ['author','independent']
ARMS = 'Q T AT A BA BI BN B CH CX CL C'.split()
BOOKS = ['REF118','E_REF',*ARMS,*['E_'+x for x in ARMS]]
GIB = 2**30
FORECAST = '3dc005b07e146fe5221bbda0b2dc43d3a08d09506146e614d3915608916a288c'


def digest(raw):
    return sha256(raw).hexdigest()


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
    demand([x['name'] for x in hist[1:-1:2]]==['S5-04:'+x for x in BOOKS],'order')
    demand(len(reg)==27 and 0<rows[-1]['charged']<=scope['cap'],'CSV or budget')
    for i,rec in enumerate(rows[3:-1]):
        demand(rec['start']==hist[2*i+1] and digest(b''.join(reg[:i+2]))==rec['csv'],'registry')
        uid = rec['start']['attempt_id']
        demand(uid not in seen and re.fullmatch('[a-f0-9]{32}',uid) and hist[2*i+2]['attempt_id']==uid,'ID')
        seen.add(uid)
    return rows[-1]['charged']


def trials():
    seen = set()
    for mode,pin in PINS.items():
        folder = BASE/f'candidate504_{mode}_01'
        log = lines(read(folder/'wave.jsonl',pin))
        demand([r['status'] for r in log]==['START']+
               (['SETUP','OPEN','BOOT']+['CALL']*26+['PUBLISHED'])*2+['SUCCESS'],'state')
        s = log[0]
        demand(s['mode']==mode and s['name']==folder.name and s['calls_R']==0
               and s['cap']==2**28 and s['reserve']>=2*GIB+2**28,'scope')
        for file,pin in s['sources']['s504'].items():
            path=(SOURCE/file).resolve(strict=True)
            demand(HERE in path.parents,'pinned code')
            read(path,pin)
        sizes = [role_files(folder/role,s,log[1+30*j:31+30*j],seen) for j,role in enumerate(ROLES)]
        result = log[-1]['result']
        demand(result['maximum']==result['ref']['max_abs_table_delta']==0
               and all(len(result['roles'][r])==17 for r in ROLES),'comparison')
        books = result['books']
        demand(set(books)==set(BOOKS[1:]),'book names')
        nights = 0 if mode=='cash' else 119
        demand(books['E_REF']['trades']==result['execution']['buys']==nights,'evening')
        # 2 parts, 10 cycles, 5 names. Each 21-day pattern has 18 days passing T.
        for k,mult in zip(ARMS,(21,18,18,9,18,12,12,6,18,12,12,6)):
            count=mult*100 if mode=='matrix' else 0
            demand(books[k]['trades']==count and books['E_'+k]['trades']==count+nights,k)
        print(mode,sizes)
    demand(len(seen)==156,'calls')


def postings(x,opens,closes,div):
    previous=np.r_[0.,x[:-1]]
    jump=previous*np.log(opens/np.r_[opens[0],closes[:-1]])
    payments=previous*.87*div
    body=x*np.log(closes/opens)
    fees=.0005*abs(x-previous)
    return ((jump+payments)+body)-fees


def replay_book(bars,vector,trades):
    demand(np.array_equal(vector.row,np.arange(len(bars))),'row order')
    position=vector.position.to_numpy()
    demand(np.isin(position,[0.,2000/2001]).all(),'weight')
    results={}
    for stock,idx in bars.groupby('ticker',sort=False).indices.items():
        panel=bars.iloc[idx]
        x=position[idx]
        net=postings(x,*(panel[k].to_numpy(float) for k in ('open','close','div')))
        # The published profit subtracts two rolling totals on the same name.
        # Independently preserve the underlying addends and sum each segment from zero.
        total=0.
        start=None
        for i,value in enumerate(net.tolist()):
            if x[i] and start is None:
                start,prior=i,total
            total+=value
            if start is not None and not x[i]:
                key=stock,panel.vremya.iat[start]
                demand(key not in results,'duplicate')
                segment=net[start:i+1]
                results[key]=(total-prior,segment.tobytes(),math.fsum(segment),panel.vremya.iat[i])
                start=None
        demand(start is None,'unexpected synthetic censoring')
    demand(len(results)==len(trades) and not trades.duplicated(['ticker','vhod']).any(),'size')
    for row in trades.itertuples():
        money,_,_,sold=results[row.ticker,row.vhod]
        demand(row.vyhod==sold and money.hex()==float(row.rezultat).hex(),'accumulated amount')
    return results


def compare(first,second):
    demand(first.keys()==second.keys(),'order keys')
    diffs=[]
    for key,(a,terms,v,date) in first.items():
        b,other,w,sold=second[key]
        demand((terms,v,date)==(other,w,sold),'posting mismatch')
        demand(np.sign(a)==np.sign(b)==np.sign(v),'campaign sign')
        if a.hex()!=b.hex():
            diffs.append(abs(a-b))
    return len(first),len(diffs),max(diffs,default=0.)


def gaps(groups):
    results=[]
    for column in (0,1):
        diff=Fraction()
        mass=0
        for left,right in groups:
            w=min(len(left),len(right))
            if w:
                diff+=w*(sum(t[column] for t in left)/len(left)-sum(t[column] for t in right)/len(right))
                mass+=w
        demand(mass>0,'empty matrix')
        results.append(diff/mass)
    return tuple(results)


def conditional(books):
    # This fixture has a single depth, band above T, complete mask, step counts
    # and efficiency for each window. No such collapse is assumed for history.
    cases=dict(T='Q',A='AT',B='BI',B_N='BN',B_acc='BA',C='CX',C_L='CL',C_H='CH',
               A_T='T',B_T='T',C_T='T',A_B='T',A_C='T',B_C='T')
    cases.update({k+'_'+v:cases[k] for k in 'ABC' for v in ('er','atr')},
                 A_mask='AT',A_all='AT',A_grid='AT',B_down='BI',B_up='BN')
    result={}
    for pre in ('','E_'):
        for part in ('R1','R2'):
            for label,control in cases.items():
                groups=defaultdict(lambda:([],[]))
                for key in books[control]:
                    if (key[1].year<2019)!=(part=='R1'):
                        continue
                    yes=key in books[label[0]]
                    if label in ('A_B','A_C','B_C') and yes==(key in books[label[-1]]):
                        continue
                    published,terms,_,_=books[pre+control][key]
                    local=sum(map(Fraction,np.frombuffer(terms,dtype=np.float64).tolist()))
                    groups[key[0],key[1].time()][int(not yes)].append((Fraction(published),local))
                demand(len(groups)==10 and all(a and b for a,b in groups.values()),'fixture strata')
                result[pre+label+'_'+part]=gaps(groups.values())
    demand(len(result)==100,'contrasts')
    def sign(v):
        return (v>0)-(v<0)
    signs=Counter((sign(x),sign(y)) for x,y in result.values())
    demand(signs=={(0,0):42,(-1,0):19,(1,0):19,(-1,-1):12,(1,1):8},'matrix evidence')
    print('signs published vs local',signs)
    print('maximum contrast difference per notional',
          float(max(abs(x-y) for x,y in result.values())/Fraction(2000/2001)))
    return result


def consistency():
    root=BASE/'candidate504_matrix_01'
    log=lines(read(root/'wave.jsonl',PINS['matrix']))
    diagnostic=lines(read(SOURCE/'diagnose01.jsonl',
                     '08ea5b3809206e0a076bfa18ca291aed7451087062581efe9bec94bc627c99ef'))
    first,last=diagnostic
    demand(first['matrix']==PINS['matrix'] and last['event']=='SUCCESS','diagnostic')
    failed=lines(read(SOURCE/'replay01.jsonl',first['failure']))
    demand(failed[-1]['event']=='ERROR' and 'combined route' in failed[-1]['reason'],'original failure')
    proof={}
    for i,role in enumerate(ROLES):
        files=log[30*(i+1)]['files']
        def table(book,kind):
            prefix='selected/id_'+('S5-04:'+book).encode().hex()+'_'
            file,=[f for f in files if f.startswith(prefix) and f.endswith('/primary/'+kind+'.parquet')]
            buf=read(root/role/file,files[file])
            return pq.ParquetFile(BytesIO(buf)).read(use_threads=False).to_pandas(use_threads=False)
        panel=table('REF118','positions')
        books={k:replay_book(panel,table(k,'vector'),table(k,'trades')) for k in BOOKS[1:]}
        for k in ARMS:
            demand(books[k].keys().isdisjoint(books['E_REF']),'two entries')
            actual=compare(books[k]|books['E_REF'],books['E_'+k])
            expected=last['evidence']['unions'][k]
            demand(actual==(expected['common'],expected['changed'],expected['maximum']),'union audit')
            print(role,k,actual)
        pairs=last['evidence']['pairs']
        demand(len(pairs)==31,'cash pair count')
        for label,expected in pairs.items():
            left,right=label.split('-')
            a,b=books[left],books[right]
            keys=a.keys()&b.keys()
            actual=compare({k:a[k] for k in keys},{k:b[k] for k in keys})
            change=sum((Fraction(a[k][0])-Fraction(b[k][0]) for k in keys),Fraction())
            demand(actual==(expected['common'],expected['changed'],expected['maximum']) and
                   change==Fraction(*map(int,expected['sum_delta'])),'cash pair identities')
        if i:
            demand(proof==books,'role proof')
        proof=books
    print('postings verified for campaigns per role',sum(map(len,proof.values())))
    return conditional(proof)


def estimate():
    from audit_s503 import limits
    # Same calendar and multiplicities as S5-03. Expand one day / one combined
    # schema for each new rule, without relying on the generator's own limits.
    templates=limits()
    expected={}
    for book in BOOKS:
        family=book if book in BOOKS[:2] else 'E_Q' if book.startswith('E_') else 'Q'
        expected.update({(book,k):n for (b,k),n in templates.items() if b==family})
    log=lines(read(SOURCE/'estimate01.jsonl',FORECAST))
    demand([r['event'] for r in log]==['START','SCHEMA','MEASURED','SCHEMA','MEASURED','FITS']
           and not any(r['calls'] for r in log),'sequence')
    start=log[0]
    demand(start['source']==PINS['matrix'] and start['limit']==GIB,'scope')
    for file,pin in start['code'].items():
        read(HERE/'S5'/file,pin)
    for i,role in enumerate(ROLES):
        desc,measured=log[1+2*i:3+2*i]
        items=measured['items']
        demand(desc['role']==measured['role']==role and
               len(items)==len(expected)==288 and sum(expected.values())==desc['rows']==201242944,
               'shape')
        demand({(r['name'],r['kind']):r['rows'] for r in items}==expected and
               [[k,b,n] for k,b,n,_ in desc['specs']]==[[r['name'],r['kind'],r['rows']] for r in items],
               'calendar')
        demand(all(t['charge']>=t['size']>0 and t['charge']%desc['block']==0 and
                   re.fullmatch('[a-f0-9]{64}',t['sha']) for t in items),'quota')
        charged=sum(t['charge'] for t in items)+start['safety']+start['service']
        demand(charged==measured['charge']==log[-1]['charges'][i]<=GIB,'reserved space')
        print(role,len(items),desc['rows'],charged,GIB-charged)
    return log


if __name__=='__main__':
    demand(len(sys.argv)==1,'fixed synthetic scope')
    trials()
    consistency()
    estimate()
