"""Registered output checks only; preserves a failing NA-schema verdict."""
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal as D,localcontext
import csv,gzip,hashlib,json

HERE=Path(__file__).resolve().parent
OUT=HERE/'out'


def table(name):
    with gzip.open(OUT/(name+'.csv.gz'),'rt',newline='') as f:return list(csv.DictReader(f))


def interval(r,k):return D(r[k+'_lo']),D(r[k+'_hi'])


def overlap(a,b):return a[0]<=b[1] and b[0]<=a[1]


def main():
    for name,value in json.loads((HERE/'CODE_SHA.json').read_text())['files'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==value
    manifest=table('manifest')
    assert all(hashlib.sha256((OUT/r['file']).read_bytes()).hexdigest()==r['sha256'] for r in manifest)
    ledger=table('R18_EARLY_LEDGER');decisions=table('decision');verdicts=table('verdict');dates=table('dates')
    expected=dict(loss=144,source_reference=54,contrast=216,name=408,mean_diag=72,feature_diag=18,
                  action_interaction=54,stability=24,fit=306,price_diag=432)
    assert len(ledger)==1728 and Counter(r['kind'] for r in ledger)==expected
    assert len({tuple(r[k] for k in ('branch','block','h','kind','rule','ticker','estimate')) for r in ledger})==1728
    assert sum(int(r['attempts']) for r in ledger)==144 and sum(int(r['repeat']) for r in ledger)==36
    assert all(r['full_openings']==r['test2019_openings']=='0' and r['h']=='22' for r in ledger)
    assert len(decisions)==18 and len(verdicts)==3
    checked=identities=0;schema=[]
    with localcontext() as c:
        c.prec=512
        for row in ledger:
            for k,v in row.items():
                if k.endswith('_status') and v in ('exact','interval'):
                    field=k[:-7];lo,hi=interval(row,field);point=D(row[field])
                    assert lo<=point<=hi
                    if v=='exact':assert lo==point==hi
                    checked+=1
                if k.endswith('_status') and v=='NA':
                    field=k[:-7]
                    assert row[field]==row[field+'_lo']==row[field+'_hi']=='' and row[field+'_reason']
            if row['kind']=='contrast':
                p,j=interval(row,'P'),interval(row,'J_cov')
                assert overlap(interval(row,'D'),(p[0]+j[0],p[1]+j[1]));identities+=1
            if row['kind']=='feature_diag':
                for key in ('mse_pred','mse_constant','gain','residual_mse','zero_fraction','R2'):
                    if row[key]=='' and (row[key+'_status']!='NA' or not row[key+'_reason']):
                        schema.append(dict(branch=row['branch'],block=row['block'],kind='feature_diag',field=key,
                                           issue='missing_explicit_NA_status_reason',row_reason=row['reason']))
                for key in ('n','zero_residual'):
                    if row[key]=='':schema.append(dict(branch=row['branch'],block=row['block'],kind='feature_diag',field=key,
                                                      issue='missing_feature_counter',row_reason=row['reason']))
        for row in ledger:
            if row['kind']!='contrast' or row['block']!=row['branch'][1:]:continue
            names=[a for a in ledger if a['kind']=='name' and all(a[k]==row[k] for k in ('branch','block','rule'))]
            assert len(names)==17
            for key in ('D','P','J_cov','within_gain'):
                summed=(sum(interval(a,key)[0] for a in names),sum(interval(a,key)[1] for a in names))
                assert overlap(interval(row,key),summed);identities+=1
            menu,comparison=row['rule'].split(':')
            stream=[a for a in dates if all(a[k]==row[k] for k in ('branch','block')) and a['menu']==menu and a['comparison']==comparison]
            assert stream
            summed=(sum(interval(a,'D')[0] for a in stream),sum(interval(a,'D')[1] for a in stream))
            assert overlap(interval(row,'D'),summed);identities+=1
            rest=[a for a in stream if a['tp']!=row['max_date']]
            summed=(sum(interval(a,'D')[0] for a in rest),sum(interval(a,'D')[1] for a in rest))
            assert overlap(interval(row,'without_max'),summed);identities+=1
        prices=table('price_diagnostics');assert len(prices)==432
        for row in prices:
            if row['estimate']=='J':assert D(row['meanDhat_lo'])>=0
            elif row['estimate']==row['comparison'].split('/')[1]:assert D(row['meanDhat_hi'])<=0
            assert D(row['MSE_price_lo'])>=0 and D(row['sum_d2_lo'])>=0
        proved=[]
        for d in decisions:
            if d['status']!='fail':continue
            reasons=[]
            for r in ledger:
                if r['kind']!='contrast' or r['rule'] not in ('S:J/R','S:J/E','S:J/L') or any(r[k]!=d[k] for k in ('branch','block')):continue
                for field in ('D','J_cov','eligible_gain','mean_gain_Y','mean_gain_D'):
                    threshold=D('1e-10') if field=='D' else D(0)
                    if D(r[field+'_hi'])<=threshold:reasons.append(r['rule']+':'+field)
                if d['outer']=='1':
                    for field in ('within_gain','without_max'):
                        if D(r[field+'_hi'])<=0:reasons.append(r['rule']+':'+field)
            assert reasons;proved.append(dict(branch=d['branch'],block=d['block'],barriers=reasons))
    assert len(proved)==16 and all(r['status']=='fail' for r in verdicts)
    answer=dict(status='FAIL_EXPLICIT_NA_SCHEMA' if schema else 'PRIMARY_CHECK_PASS_INDEPENDENT_PENDING',
                loss_attempts=144,new_losses=108,repeat_losses=36,ledger_rows=1728,
                full_openings=0,test2019_openings=0,certificate_points_checked=checked,
                registered_identity_checks=identities,scientific_status='fail',proved_fail_blocks=proved,
                schema_issues=schema,primary_manifest_sha256=hashlib.sha256((OUT/'manifest.csv.gz').read_bytes()).hexdigest())
    with (HERE/'EVALUATE_CHECK_INITIAL.json').open('x') as f:json.dump(answer,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in answer.items() if k not in ('schema_issues','proved_fail_blocks')},indent=2))
    print('schema_issues',len(schema),'logical_feature_rows',len({(r['branch'],r['block']) for r in schema}))
    raise SystemExit(1 if schema else 0)


if __name__=='__main__':main()
