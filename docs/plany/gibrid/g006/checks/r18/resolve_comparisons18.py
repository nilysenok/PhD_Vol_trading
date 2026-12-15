"""Resolve preserved primary flags by R18_A plus exact B/C overlays, no scores."""
from collections import Counter
from compare_tools18 import admit,csvrows,HERE,AUTHOR
from read_own18 import load
from storage18 import write,checksum
from check_r18b import read_csv


def keys(r):return r['branch'],r['block'],int(r['h']),r['kind'],r['rule'],r['ticker'],r['estimate']


def run():
    admit();original={keys(r):r for r in csvrows('R18_EARLY_LEDGER')}
    co={(r['branch'],r['block'],int(r['h']),r['ticker']):r for r in csvrows('coefficients')}
    apps={}
    for table,fields in [('feature_prediction',('branch','block','h')),('price_diagnostics',('branch','block','h','menu','comparison','estimate')),('dates',('branch','block','h','menu','comparison','tp'))]:
        for r in csvrows(table):apps[(table,*[int(r[k])if k=='h'else r[k]for k in fields])]=r
    _,fixed=read_csv(AUTHOR.parent/'out_B/R18_EARLY_LEDGER.csv.gz');fixed={keys(r):r for r in fixed}
    _,fixedapp=read_csv(AUTHOR.parent/'out_B/feature_prediction.csv.gz');fixedapp={('feature_prediction',r['branch'],r['block'],int(r['h'])):r for r in fixedapp}
    _,overlay=read_csv(AUTHOR.parent/'out_C/NEXT_EQUAL.csv.gz');overlay={(r['branch'],r['block'],int(r['h']),r['ticker'],r['s']):r for r in overlay}
    results=[];totals=Counter()
    sources=[('COMPARE_FORECAST_COEF_ISSUES_INITIAL.jsonl.gz','forecast'),('COMPARE_LEDGER_ISSUES_INITIAL.jsonl.gz','ledger'),('COMPARE_APPLICATIONS_ISSUES_INITIAL.jsonl.gz','apps'),('COMPARE_LEDGER_ISSUES_R1.jsonl.gz','ledger'),('COMPARE_APPLICATIONS_ISSUES_R2.jsonl.gz','apps')]
    for filename,kind in sources:
        for i,x in enumerate(load(HERE/filename)):
            key=tuple(x['key']);field=x['field'];issue=x['kind'];resolution=None
            if issue=='missing_reason':
                row=co[key]if kind=='forecast'else original[key]if kind=='ledger'else apps[key]
                if row[field+'_status']!='interval'or row[field+'_reason']!='':raise AssertionError('not an interval-reason overreach')
                resolution='checker_overreach: R18_A16/17 require nonempty NA/exact reason, interval column may be blank'
            elif issue=='exact'and field=='price_status':
                if x['own']!='available'or x['author']!='defined':raise AssertionError('unexpected price label')
                resolution='equivalent nondegenerate labels; degenerate_price remains exact'
            elif kind=='forecast'and issue=='exact'and field=='next_equal':
                r=overlay[key]
                if r['next_equal']!=x['own']or r['next_equal_na_reason']!='':raise AssertionError('C not exact expected flag')
                resolution='R18_C exact observed equality; original metadata FAIL preserved'
            else:
                r=fixed[key]if kind=='ledger'else fixedapp[key]
                if issue=='certificate_status':
                    if r[field+'_status']!='NA'or r[field+'_reason']!='missing_feature_name'or any(r[field+s]!=''for s in ('','_lo','_hi')):raise AssertionError('B not explicit NA')
                elif issue=='exact'and field in ('n','zero_residual'):
                    if r[field]!=x['own']or r[field]!='0':raise AssertionError('B not defined zero counter')
                else:raise AssertionError('unresolved substantive discrepancy '+str(x))
                resolution='R18_B exact cold schema; original metadata FAIL preserved'
            totals[resolution.split(';')[0]]+=1
            results.append(dict(source=filename,index=i,key=key,field=field,initial_kind=issue,resolution=resolution))
    write(HERE/'COMPARISON_RESOLUTION_INITIAL.jsonl.gz',results)
    summary=dict(status='ALL_PRIMARY_FLAGS_CLASSIFIED_NO_NUMERICAL_FAILURE',flags=len(results),classes=dict(totals),source_logs_preserved=True,
        no_new_scores=True,private_residual_check=load(HERE/'COMPARE_PRIVATE_RESIDUALS_RESULT_INITIAL.jsonl.gz')[0])
    write(HERE/'COMPARISON_RESOLUTION_SUMMARY_INITIAL.jsonl.gz',[summary]);print(summary,flush=True)

if __name__=='__main__':run()
