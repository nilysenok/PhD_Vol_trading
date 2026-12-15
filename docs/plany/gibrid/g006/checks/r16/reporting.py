"""Independent stage after own freeze; never imports author calculations."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
import itertools
import json
from math import sqrt
from numeric import Expression as E, binary
from kernel import METHODS, MENUS
from aggregate import block, contrast
from decisions import compare_status, worst, conclude
from storage import read_old, key, KEY, load_rows, dump_rows, digest, bounds


def serial(value):
    if isinstance(value, E):
        a,b=value.bounds(64)
        return {'value':value.number(),'lo':str(a),'hi':str(b),'sign':value.sign()}
    if isinstance(value,Q):
        return str(value)
    if isinstance(value,dict):
        return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [serial(v) for v in value]
    return value


def entry(tags,kind,rule,ticker,values,attempts=0):
    return dict(**tags,kind=kind,rule=rule,ticker=ticker,attempts=attempts,
                full_openings=0,test2019_openings=0,source='frozen R15A',values=serial(values))


def join_labels(out):
    lock=json.loads((out/'LOCK.json').read_text())
    if digest(out/'predictions.jsonl.gz') != lock['predictions_sha256']:
        raise ValueError('own frozen prediction digest mismatch')
    groups,coverage=defaultdict(list),Counter()
    count=0
    for p,y in itertools.zip_longest(load_rows(out/'predictions.jsonl.gz'),read_old('labels',1)):
        if p is None or y is None or tuple(p['k']) != key(y):
            raise ValueError('label keys/order mismatch')
        count+=1
        branch,blockid,h,ticker,day=p['k']
        status=y['status']
        if status not in ('ok','zero','outside','prefix'):
            raise ValueError('unknown label status')
        coverage[branch,blockid,status]+=1
        if status in ('ok','zero'):
            a,b=bounds(branch,blockid)
            if not str(a)<=day<y['tp']<str(b):
                raise ValueError('label chronology mismatch')
            target=binary(y['y'])
            if status=='ok' and target<=0 or status=='zero' and target!=0:
                raise ValueError('target status mismatch')
        if status!='ok':
            if (y['num'],y['den']) != ('0','1'):
                raise ValueError('non-evaluated label has weight')
            continue
        groups[branch,blockid].append(dict(ticker=ticker,date=day,tp=y['tp'],
              y=target,weight=Q(int(y['num']),int(y['den'])),mu=p['mu'],
              active=p['active'],pred=p['pred']))
    if count!=25650:
        raise ValueError('joined volume mismatch')
    return groups,coverage


def assess(out):
    groups,coverage=join_labels(out)
    ledger,dates,decisions,old_losses,source_refs=[],[],[],{},{}
    statuses={}
    blocks=[(b,str(y)+f'Q{q}') for b,stop in [('E2016',2016),('E2018',2018)]
            for y in range(2015,stop) for q in range(1,5)]
    blocks += [('E2016','2016'),('E2018','2018')]
    for branch,blockid in blocks:
        tags=dict(branch=branch,block=blockid,h='22')
        rr=groups.get((branch,blockid),[])
        complete=len({r['ticker'] for r in rr})==17
        if not complete:
            raise ValueError('historical complete source block unexpectedly missing a name')
        levels,contrasts,details,names=block(rr)
        external='Q' not in blockid
        for method in METHODS:
            old_losses[branch,blockid,method]=levels['M0',method]['m17']
        for method in METHODS[1:]:
            ref=contrasts['M0',method]
            source_refs[branch,blockid,method]=ref
            ledger.append(entry(tags,'reference',method+'/W','ALL',
                {k:ref[k] for k in ('m17','P','J','mse_mu')}))
            method_status=[]
            for menu in MENUS[1:]:
                data=contrasts[menu,method]
                status,reasons=compare_status(data,ref,external,complete)
                data.update(status=status,reasons=reasons)
                method_status.append(status)
                ledger.append(entry(tags,'contrast',menu+'_'+method+'/W','ALL',data))
                if external:
                    ni,dt=details[menu,method]
                    for name in sorted(ni):
                        nirows=[r for r in rr if r['ticker']==name]
                        local={}
                        for model in ('W',method):
                            nm=names[menu,model][name]
                            local[menu,model]={**nm,'rmse':sqrt(float(nm['mse'].value))}
                        vals,_,_=contrast(nirows,menu,method,local)
                        ledger.append(entry(tags,'name',menu+'_'+method+'/W',name,vals))
                    for tp,value in sorted(dt.items()):
                        dates.append(dict(**tags,menu=menu,rule=method+'/W',tp=tp,gain=serial(value)))
            for left,right in [('M1','M0'),('M2','M1'),('CI','M2')]:
                values=dict(m17=contrasts[left,method]['m17']-contrasts[right,method]['m17'])
                ledger.append(entry(tags,'transfer',left+'-'+right+'_'+method+'/W','ALL',values))
            joint=worst(method_status)
            statuses[branch,blockid,method]=joint
            decisions.append(dict(**tags,method=method,status=joint,
                                  menus=dict(zip(MENUS[1:],method_status))))
        for menu in MENUS[1:]:
            for method in METHODS:
                ledger.append(entry(tags,'loss',menu+'_'+method,'ALL',levels[menu,method],1))
        print('OWN_BLOCK',branch,blockid,'ready',flush=True)
    if len(ledger)!=1182 or sum(r['attempts'] for r in ledger)!=270:
        raise ValueError('ledger volume mismatch')
    out_files=[('ledger',ledger),('dates',dates),('decision',decisions),
               ('coverage',[dict(branch=k[0],block=k[1],status=k[2],n=n) for k,n in coverage.items()]),
               ('verdict',[dict(branch=b,method=r,status=s) for (b,r),s in conclude(statuses).items()])]
    for name,rows in out_files:
        dump_rows(out/(name+'.jsonl.gz'),rows)
    dump_rows(out/'old_losses.jsonl.gz',[dict(branch=k[0],block=k[1],method=k[2],m17=serial(v))
                                       for k,v in old_losses.items()])
    (out/'SCORED.json').write_text(json.dumps(dict(records=len(ledger),attempts=270,
         ledger_sha256=digest(out/'ledger.jsonl.gz')),sort_keys=True))
    return old_losses,source_refs


def compare_old(out,losses,refs):
    if not (out/'SCORED.json').exists():
        raise PermissionError('own complete scoring required first')
    compared=Counter()
    for row in read_old('R15A_EARLY_LEDGER',2):
        if row['ticker']!='ALL' or row['h']!='22':
            continue
        if row['kind']=='loss' and row['rule'] in METHODS:
            expected={'m17':losses[row['branch'],row['block'],row['rule']]}
        elif row['kind']=='contrast' and row['rule'] in ('L/W','R/W','A/W'):
            values=refs[row['branch'],row['block'],row['rule'][0]]
            expected={k:values[k] for k in ('m17','P','J')}
        else:
            continue
        for field,value in expected.items():
            if row[field]=='':
                raise ValueError('unexpected old NA')
            actual=float(row[field])
            if abs(value.number()-actual)>1e-12+1e-12*abs(value.number()):
                raise ValueError('old metric mismatch '+str((row['branch'],row['block'],row['rule'],field)))
        compared[row['kind']]+=1
    if compared!=Counter(loss=90,contrast=54):
        raise ValueError('old reference count mismatch')
    dump_rows(out/'old_reference_check.jsonl.gz',[dict(kind=k,n=n,passed=True) for k,n in compared.items()])
