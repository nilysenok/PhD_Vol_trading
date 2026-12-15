"""Integrity/counter checks of registered R17 aggregates, no new data or metric."""
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal as D,localcontext
import csv,gzip,hashlib,json

HERE=Path(__file__).resolve().parent
OUT=HERE/'out'


def table(name):
    with gzip.open(OUT/(name+'.csv.gz'),'rt',newline='') as f:return list(csv.DictReader(f))


def interval(r,k):return D(r[k+'_lo']),D(r[k+'_hi'])


def overlaps(a,b):return a[0]<=b[1] and b[0]<=a[1]


def main():
    manifest=table('manifest')
    assert all(hashlib.sha256((OUT/r['file']).read_bytes()).hexdigest()==r['sha256'] for r in manifest)
    ledger=table('R17_EARLY_LEDGER');decision=table('decision');verdict=table('verdict')
    expected=dict(loss=108,source_reference=54,contrast=108,name=204,mean_diag=54,
                  feature_diag=18,action_interaction=36,stability=12,fit=306)
    assert len(ledger)==900 and Counter(r['kind'] for r in ledger)==expected
    assert len({tuple(r[k] for k in ('branch','block','h','kind','rule','ticker')) for r in ledger})==900
    assert sum(int(r['attempts']) for r in ledger)==108
    assert all(r['h']=='22' and r['branch'] in ('E2016','E2018') and r['source'] for r in ledger)
    assert all(r['full_openings']==r['test2019_openings']=='0' for r in ledger)
    assert all(int(r['attempts'])==int(r['kind']=='loss') for r in ledger)
    checked=0;identities=0;outside=0;max_distance=D(0)
    with localcontext() as c:
        c.prec=512
        for r in ledger:
            for k,v in r.items():
                if k.endswith('_lo') and v:
                    field=k[:-3];lo,hi=interval(r,field)
                    assert lo<=hi
                    value=D(r[field]);distance=max(lo-value,value-hi,D(0))
                    assert distance<=D('1e-11')+D('1e-10')*max(abs(lo),abs(hi))
                    outside+=int(distance>0);max_distance=max(max_distance,distance);checked+=1
            if r['kind']=='contrast' and r['D']:
                p,j=interval(r,'P'),interval(r,'J')
                assert overlaps(interval(r,'D'),(p[0]+j[0],p[1]+j[1]));identities+=1
        for r in ledger:
            if r['kind']!='contrast' or r['block']!=r['branch'][1:]:continue
            names=[a for a in ledger if a['kind']=='name' and all(a[k]==r[k] for k in ('branch','block','rule'))]
            assert len(names)==17
            for key in ('D','P','J','within_gain'):
                lo=sum(interval(a,key)[0] for a in names);hi=sum(interval(a,key)[1] for a in names)
                assert overlaps(interval(r,key),(lo,hi));identities+=1
    assert len(decision)==18 and len(verdict)==3
    assert Counter(r['status'] for r in decision)==dict(fail=16,unavailable=2)
    assert all(r['status']=='fail' for r in verdict)
    assert {r['branch'] for r in verdict}=={'E2016','E2018','ALL'}
    answer=dict(status='PRIMARY_CALCULATION_COMPLETE_INDEPENDENT_PENDING',ledger_rows=900,new_attempts=108,
                full_openings=0,test2019_openings=0,interval_exports_checked=checked,
                aggregate_identity_checks=identities,decisions=18,scientific_status='fail',
                exact_printed_point_outside_interval=outside,max_printed_point_distance=str(max_distance),
                export_note='Decimal80 double rounding; original check failure retained; K569 unchanged',
                manifest_files=len(manifest),manifest_sha256=hashlib.sha256((OUT/'manifest.csv.gz').read_bytes()).hexdigest())
    with (HERE/'EVALUATE_CHECK.json').open('x') as f:json.dump(answer,f,indent=2);f.write('\n')
    print(json.dumps(answer,indent=2))


if __name__=='__main__':main()
