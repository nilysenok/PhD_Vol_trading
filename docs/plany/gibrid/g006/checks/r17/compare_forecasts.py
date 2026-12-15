"""All keys, source/learned outputs, codes, exact private quantities and frozen vectors."""
import csv,gzip,json,hashlib,struct
from pathlib import Path
from fractions import Fraction as Q
from source import HERE,G006
from timeline import blocks
from model import log64
from numeric import binary,difference
from evaluate_run import load,restore_fit,restore_query
from compare_util import issues,equal,near,problem,flag,rational
from storage import write

AUTHOR=G006/'reserve/r17/out'
RULES=('S0','S1','SE','C0','C1','CE','mu0','mu1','muE')

def author(name):
    with gzip.open(AUTHOR/(name+'.csv.gz'),'rt')as f:yield from csv.DictReader(f)

def own_value(row,rule):
    return row['answer']['mu'if rule.startswith('mu')else rule[0]][{'0':0,'1':1,'E':2}[rule[-1]]]

def forecasts():
    source=author('forecasts');counts=0;hashes={};code_mismatch=[]
    ownfreeze={(r['branch'],r['block'],r['rule']):r for r in load(HERE/'FROZEN_SUMMARY.jsonl.gz')}
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for block,cut,stop in blocks(y):
            tag=branch+'_'+block
            fits={r['ticker']:restore_fit(r['fit'])for r in load(HERE/'own'/(tag+'_fits.jsonl.gz'))}
            ih=hashlib.sha256();ah={r:hashlib.sha256()for r in RULES};oh={r:hashlib.sha256()for r in RULES};n=0
            for raw in load(HERE/'own'/(tag+'_predictions.jsonl.gz')):
                own=restore_query(raw);r=next(source);key=branch,block,'22',own['ticker'],own['s'];f=fits[own['ticker']]
                equal(tuple(r[k]for k in ('branch','block','h','ticker','s')),key,key,'key')
                assert not({'Y','rv','tp'}&set(r))
                ih.update((json.dumps([branch,block,22,own['ticker'],own['s']],separators=(',',':'))+'\n').encode());n+=1
                for field in ('B','XP','T'):near(own[field],r[field],key,field,True)
                equal(bool(own['ready_T']),flag(r['ready_T']),key,'ready_T')
                equal(f.ready,flag(r['ready_meta']),key,'ready_meta')
                equal(f.varb>0,flag(r['var_b_positive']),key,'var_b_positive')
                active=f.ready and own['ready_T']and f.varb>0
                equal(active,flag(r['active']),key,'active')
                equal(active,flag(r['identity_checked']),key,'identity_checked')
                if f.ready:equal(f.beta1[2]==0,flag(r['beta_b_zero']),key,'beta_b_zero')
                for rule in RULES:
                    a,b=own_value(own,rule),float(r[rule]);near(a,b,key,rule,True)
                    ah[rule].update(struct.pack('<d',b));oh[rule].update(struct.pack('<d',a))
                    if rule.startswith('mu'):equal(a==0,b==0,key,rule+'_zero')
                for i,k in enumerate(('0','1','E')):
                    code=own['answer']['codes'][i];actual=r['codeS'+k]
                    equal(code,actual,key,'codeS'+k)
                    if code!=actual:code_mismatch.append(dict(key=key,method=k,own=code,author=actual))
                    m=binary(float(r['mu'+k]));B,XP=map(lambda z:binary(float(r[z])),('B','XP'))
                    canonical='XP'if difference(m,XP,B).sign()>0 else'B'
                    equal(canonical,actual,key,'author_cost_code_'+k)
                    equal(float(r['S'+k]),float(r[actual]),key,'author_copied_level_'+k)
                    equal(float(r['C'+k]),float(min(max(m,min(B,XP)),max(B,XP))),key,'author_clip_'+k)
                if r['b']!='':near(log64(binary(own['T'])/binary(own['XP'])),r['b'],key,'b')
                if f.ready:
                    ownx=[log64(binary(own['B'])/f.C),log64(binary(own['XP'])/binary(own['B']))]
                    for i in range(2):near(ownx[i],r['x'+str(i)],key,'x'+str(i))
                    for name in ('bhat','eta'):
                        q=rational(r,name);assert q is not None
                        v=own['answer'][name];near(v,q,key,name)
                        equal((v>0)-(v<0),(q>0)-(q<0),key,name+'_sign')
                    eta=rational(r,'eta');equal(eta==0,flag(r['eta_zero']),key,'eta_zero')
                    equal((eta>0)-(eta<0),int(r['eta_sign']),key,'eta_sign')
            for rule in RULES:
                k=branch,block,rule;equal(oh[rule].hexdigest(),ownfreeze[k]['value_sha256'],k,'own_frozen_sha')
                hashes[k]=dict(rows=n,sha256=ah[rule].hexdigest(),index_sha256=ih.hexdigest())
            counts+=n
    assert next(source,None)is None
    frozen=list(author('frozen'));assert len(frozen)==162
    seen=set()
    for r in frozen:
        k=r['branch'],r['block'],r['rule'];assert k not in seen;seen.add(k)
        v=hashes.pop(k)
        for field in ('sha256','index_sha256'):equal(v[field],r[field],k,field)
        equal(v['rows'],int(r['rows']),k,'rows')
    assert not hashes and counts==25670
    write(HERE/'FORECAST_CODE_DIFFERENCES_INITIAL.jsonl.gz',code_mismatch)
    return dict(queries=counts,predictions=counts*6,mu=counts*3,frozen_vectors=len(frozen),code_differences=len(code_mismatch))


def coefficients():
    refs={}
    for b,y in [('E2016',2016),('E2018',2018)]:
        for block,c,stop in blocks(y):
            for r in load(HERE/'own'/f'{b}_{block}_fits.jsonl.gz'):refs[b,block,r['ticker']]=restore_fit(r['fit'])
    n=0
    for r in author('coefficients'):
        k=r['branch'],r['block'],r['ticker'];f=refs.pop(k);n+=1
        for field,val in [('n',f.n),('n_dates',f.dates),('ready',int(f.ready))]:equal(val,int(r[field]),k,field)
        equal(f.last_s,r['last_s'],k,'last_s');equal(f.last_tp,r['last_tp'],k,'last_tp')
        if not f.ready:
            equal('cold_n_lt22',r['reason'],k,'reason');continue
        equal(f'{f.rank0}/{f.rank1}/{f.projection_rank}',r['ranks'],k,'ranks')
        values={'C':f.C,'qbar':f.yc,'bbar':f.avg[2],'var_b':f.varb}
        values.update({'xbar'+str(i):f.avg[i]for i in range(2)})
        for prefix,seq in [('beta0_',f.beta0),('beta1_',f.beta1),('gamma',f.gamma)]:values.update({prefix+str(i):a for i,a in enumerate(seq)})
        for name,value in values.items():
            actual=rational(r,name);assert actual is not None
            near(value,actual,k,name);equal((value>0)-(value<0),(actual>0)-(actual<0),k,name+'_sign')
        for name in ('normal_beta0_error','normal_beta1_error','normal_gamma_error'):equal(Q(0),Q(r[name]),k,name)
    assert not refs and n==306
    return n
