"""All remaining registered tables: coverage, codes, decision counts, dates, manifests."""
from collections import defaultdict
from fractions import Fraction as Q
import hashlib,json
from compare_forecasts import author,AUTHOR
from compare_util import issues,equal,scalar,flag,format_notes
from source import HERE
from evaluate_run import load,restore_query
from timeline import blocks,evaluate_mask,structural,NAMES
from engine import label
from account_r17 import weights,fields
from numeric import Expression as E,binary,difference
from storage import write


def run():
    own=HERE/'own_eval_balanced'
    manifest=list(author('manifest'));assert len(manifest)==12
    allowed={'FORECAST_SEAL.json.gz','PREPARATION.json.gz'}|{x+'.csv.gz'for x in ('R17_EARLY_LEDGER','codes','coefficients','coverage','dates','decision','feature_prediction','forecasts','frozen','verdict')}
    for r in manifest:
        assert r['file']in allowed
        equal(hashlib.sha256((AUTHOR/r['file']).read_bytes()).hexdigest(),r['sha256'],('manifest',r['file']),'sha256')
    assert {r['file']for r in manifest}==allowed
    a=author('forecasts');count=0
    for r in author('codes'):
        f=next(a);key=tuple(r[k]for k in ('branch','block','h','ticker','s'))
        equal(key,tuple(f[k]for k in ('branch','block','h','ticker','s')),key,'code_key')
        for field in ('codeS0','codeS1','codeSE','ready_T','ready_meta','var_b_positive','eta_zero'):equal(f[field],r[field],key,field)
        count+=1
    assert next(a,None)is None and count==25670
    cov={(r['branch'],r['block'],str(r['h']),r['status']):r['n']for r in load(HERE/'COVERAGE_OWN.jsonl.gz')}
    cc=0
    for r in author('coverage'):
        k=r['branch'],r['block'],r['h'],r['status'];v=cov.pop(k,0);equal(v,int(r['n']),k,'n');cc+=1
    assert all(v==0 for v in cov.values())
    long={}
    for r in author('R17_EARLY_LEDGER'):
        if r['kind']=='feature_diag':long[r['branch'],r['block'],r['h']]=r
    features=0
    for r in author('feature_prediction'):
        k=r['branch'],r['block'],r['h'];base=long.pop(k)
        for field,value in r.items():equal(value,base[field],k,'feature_duplicate_'+field)
        features+=1
    assert not long and features==18
    refs={(r['branch'],r['block'],str(r['h']),r['rule'],r['tp']):r for r in load(own/'dates.jsonl.gz')}
    dt=0
    for r in author('dates'):
        k=r['branch'],r['block'],r['h'],r['rule'],r['tp'];v=refs.pop(k)
        scalar(v['gain'],r,'gain',k);dt+=1
    assert not refs
    own_dec={(r['branch'],r['block']):r for r in load(own/'decision.jsonl.gz')}
    primary_dec={(r['branch'],r['block']):r for r in author('decision')}
    assert len(own_dec)==len(primary_dec)==18
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for block,c,stop in blocks(y):
            k=branch,block;r=primary_dec[k];o=own_dec[k]
            equal(o['status'],r['status'],k,'status');equal(block==str(y),flag(r['outer']),k,'outer')
            if r['status']!='pass':assert r['reason']
            if r['novel_names']==''and r['common_winners']=='':
                equal('unavailable',o['status'],k,'NA_unavailable');continue
            queries=[restore_query(z)for z in load(HERE/'own'/f'{branch}_{block}_predictions.jsonl.gz')]
            rows=weights([z for z in label(queries,stop)if evaluate_mask(z,c,stop)])
            novel={z['ticker']for z in rows if structural(z,z['answer'])and z['answer']['eta']!=0}
            if r['novel_names']!='':equal(len(novel),int(r['novel_names']),k,'novel_names')
            winning=[]
            for base in ('S0','SE'):
                scores=defaultdict(list);eligible=set()
                for z in rows:
                    f,m=fields(z,'S1');g,n=fields(z,base)
                    scores[z['ticker']].append(difference(binary(z['Y']),binary(f),binary(g))*z['weight'])
                    if structural(z,z['answer'])and m!=n and f!=g:eligible.add(z['ticker'])
                winning.append({name for name in eligible if(sum(scores[name],E())*17-Q(1,10**10)).sign()>0})
            if r['common_winners']!='':equal(len(winning[0]&winning[1]),int(r['common_winners']),k,'common_winners')
    vv={r['branch']:r['status']for r in load(own/'verdict.jsonl.gz')};vc=0
    for r in author('verdict'):
        b=r['branch'];equal(vv[b],r['status'],(b,),'verdict')
        if b!='ALL':
            y=2016 if b=='E2016'else 2018
            states=[o['status']for(br,k),o in own_dec.items()if br==b and k!=str(y)]
            for field,value in [('supported',sum(s!='unavailable'for s in states)),('passes',states.count('pass')),('required',3 if y==2016 else 9)]:equal(value,int(r[field]),(b,),field)
        else:
            for field in ('supported','passes','required'):equal('',r[field],(b,),field)
        vc+=1
    cuts={(b,block):c for b,y in [('E2016',2016),('E2018',2018)]for block,c,stop in blocks(y)}
    for r in author('coefficients'):equal(cuts[r['branch'],r['block']],r['cut'],(r['branch'],r['block'],r['ticker']),'cut')
    for r in author('frozen'):equal('internal_mean'if r['rule'].startswith('mu')else'policy',r['kind'],(r['branch'],r['block'],r['rule']),'kind')
    result=dict(manifest=12,codes=count,coverage=cc,features=features,dates=dt,decision=18,verdict=vc,issues=len(issues))
    write(HERE/'AUXILIARY_ISSUES_INITIAL.jsonl.gz',issues);write(HERE/'AUXILIARY_RESULT_INITIAL.jsonl.gz',[result])
    print(result,flush=True)
    if issues:raise AssertionError('auxiliary differences '+str(len(issues)))

if __name__=='__main__':run()
