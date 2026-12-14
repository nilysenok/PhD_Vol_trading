"""Additional registered reconciliations on sealed diagnostic tables only."""
import json
import os
import numpy as np
from revision_market_verify import (publication,content,read,sha,unique,require,
                                    nested,PAIRS,IDS)
from revision_market_slices import save


def reconcile(tables,trades,signals,ref,pairs):
    key=['i','t','entry']
    for k in ('O','U'):
        require(tables[k][key].equals(trades[key]),'trade keys',k)
    s=signals.loc[signals.entry.notna()].sort_values(key).reset_index(drop=True)
    require(s[key].equals(trades[key]),'order keys')
    require(np.array_equal(trades.w5,tables['U'].top5),'rank list')
    o=tables['O']
    require((abs(s.wait+s.fill-o['shift'])<=2e-12).all(),'timing')
    require(o['last'].isna().equals(trades.exit.isna()),'censoring')
    ok=trades.exit.notna()
    tr=trades.loc[ok]
    q=o.loc[ok]
    require(((q.entry<q['at']) & (q['at']<=tr.exit)).all(),'exit window')
    require((np.sign(q['last'])==np.sign(tr.net)).all() and
            (abs(q['last']-tr.net)<=2e-12).all(),'last')
    allowed=set()
    require(set(pairs)==set(PAIRS),'pair labels')
    for tag in PAIRS:
        a,b=map(int,tag.split('/'))
        available=(a<4 or b>1 or ref[IDS[a][1:4]+':S'+str(5+b)])
        require(pairs[tag]==('available' if available else 'unavailable'),'ref')
        if available:
            allowed.add((a,b))
    for k,expected in [('V',allowed),('W',{(2,0),(3,1)})]:
        d=tables[k]
        require(set(zip(d.a,d.b))==expected,'panel',k)


def slices(target,agreement,pin,a_proof,a_pin,dirs):
    from revision_counter_slices import reduce
    target.mkdir(exist_ok=False)
    def log(status,**details):
        with (target/'journal.jsonl').open('a') as f:
            print(json.dumps(dict(status=status,a=a_pin,b=pin,**details)),file=f)
            f.flush()
            os.fsync(f.fileno())
    log('START')
    try:
        aa=json.loads(read(a_proof,a_pin),object_pairs_hook=unique)
        bb=json.loads(read(agreement,pin),object_pairs_hook=unique)
        outputs=[]
        for i,(role,label) in enumerate([('author','author_sha256'),('independent','check_sha256')]):
            a,b=dirs[i]
            am,ah,aj=publication(a,'A',role)
            bm,bh,bj=publication(b,'B',role)
            for m,p,h,j,stage in [(am,aa,ah,aj,'A'),(bm,bb,bh,bj,'B')]:
                require(p['status']=='PASS' and p['stage']==stage and p[label]==h and
                        p['journals'][i]==j,'proof')
            require(bm['inputs']['market_A_manifest']==ah and
                    bm['inputs']['market_A_compare']==a_pin,'parent')
            tables={k:content(b,bm,k) for k in 'USVWCO'}
            reconcile(tables,content(a,am,'T'),content(a,am,'F'),am['ref'],bm['pairs'])
            tables['V'].attrs['pairs']=bm['pairs']
            out=reduce(tables)
            outputs.append(out)
            log('SAVED',role=role,**save(target/(role+'.json.gz'),out))
        delta=nested(*outputs)
    except BaseException as e:
        log('INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',error=str(e)[:160])
        raise
    log('SUCCESS',max_delta=delta)
