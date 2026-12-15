"""Comparison only after both independent freezes and full own scoring."""
import argparse
import csv
import gzip
import hashlib
import json
import struct
from fractions import Fraction as Q
from pathlib import Path
from kernel import METHODS, MENUS
from storage import HERE, G006, KEY, key, load_rows, dump_rows, read_old

AUTHOR = G006/'reserve'/'r16'/'out'


def author_rows(name, directory=None):
    root = AUTHOR if directory is None else directory
    with gzip.open(root/(name+'.csv.gz'),'rt',newline='') as f:
        yield from csv.DictReader(f)


def compare_forecasts(out):
    source=author_rows('forecasts')
    codes=author_rows('codes')
    original_codes=read_old('codes',2)
    n=0
    for own in load_rows(out/'predictions.jsonl.gz'):
        actual,cc,oldcc=next(source),next(codes),next(original_codes)
        expected_forecasts=set(KEY)|{'E5','E22','E63'}|{'mu_'+r for r in METHODS}
        expected_forecasts|={f'R16_{menu}_{r}' for menu in MENUS[1:] for r in METHODS}
        expected_forecasts|={'M0_'+r for r in METHODS}
        assert set(actual)==expected_forecasts,'unapproved forecast schema'
        if tuple(own['k']) != key(actual) or key(actual) != key(cc):
            raise AssertionError('author query keys/order')
        assert key(cc)==key(oldcc)
        for field in ('active','reason','g')+tuple('active'+r for r in METHODS):
            assert cc[field]==oldcc[field],(own['k'],field)
        for field,v in zip(('E5','E22','E63'),own['e']):
            assert struct.pack('<d',float(actual[field]))==struct.pack('<d',v),(own['k'],field)
        for method in METHODS:
            assert struct.pack('<d',float(actual['mu_'+method]))==struct.pack('<d',own['mu'][method])
            assert int(cc['active'+method])==int(own['active'][method])
            assert float(actual['M0_'+method])==own['pred']['M0'][method]
            for menu in MENUS[1:]:
                field=f'R16_{menu}_{method}'
                assert float(actual[field])==own['pred'][menu][method],(own['k'],field)
                code=own['code'][menu][method]
                code='RETURN' if code=='FALLBACK' else code.removeprefix('E') if code.startswith('E') else code
                assert cc['code_'+field]==code,(own['k'],field,code)
                n+=1
    assert next(source,None) is None and next(codes,None) is None and next(original_codes,None) is None
    assert n==384750
    own_hash={(r['branch'],r['block'],r['menu'],r['method']):r
              for r in load_rows(out/'frozen.jsonl.gz')}
    for r in author_rows('frozen'):
        k=r['branch'],r['block'],r['menu'],r['method']
        o=own_hash.pop(k)
        assert r['sha256']==o['sha256'],k
        assert int(r['rows'])==o['rows'],k
        assert r['index_sha256']==o['schema_sha256'],k
    assert not own_hash
    with gzip.open(AUTHOR/'forecasts.csv.gz','rt',newline='') as f:
        header=next(csv.reader(f))
    h=hashlib.sha256(json.dumps(header,separators=(',',':')).encode()).hexdigest()
    assert all(r['schema_sha256']==h for r in author_rows('frozen'))
    return dict(predictions=n,queries=n//15,forecast_equal=True,index_equal=True)


def ledger_key(row):
    rule=row['rule']
    if row['kind']=='loss':
        rule=rule.removeprefix('R16_')
    if row['kind']=='reference':
        rule=rule.removeprefix('M0_')
    return row['branch'],row['block'],row['h'],row['kind'],rule,row['ticker']


def close_value(expected,actual,label):
    if isinstance(expected,dict) and 'value' in expected:
        value=expected['value']
        parsed=Q(actual)
        if (parsed>0)-(parsed<0) != expected['sign']:
            raise AssertionError('strict sign '+label)
    else:
        value=expected
    if value is None:
        if actual not in ('','NA'):
            raise AssertionError('NA '+label)
        return
    actual=float(actual)
    if abs(float(value)-actual)>1e-12+1e-12*abs(float(value)):
        raise AssertionError('number '+label+': '+str((value,actual)))


def compare_ledger(out, filename='R16_EARLY_LEDGER', directory=None):
    own={ledger_key(r):r for r in load_rows(out/'ledger.jsonl.gz')}
    counts={(r['branch'],r['block']):r['n'] for r in load_rows(out/'coverage.jsonl.gz') if r['status']=='ok'}
    count=0
    mapping={'m17':'D','mse_mu':'mse_mu_gain','within':'within_gain',
             'wins':'winning_names','increases':'up','decreases':'down',
             'largest_date':'max_date','without_largest':'without_max',
             'increase_gain':'up_net','decrease_gain':'down_net'}
    relevant = {'m17','P','J','mse_mu','within','eligible_gain','eligible_names',
                'wins','gain','harm','increases','decreases','changed_rows',
                'eligible_rows','largest_date','without_largest','increase_gain','decrease_gain'}
    for row in author_rows(filename,directory):
        k=ledger_key(row)
        o=own.pop(k)
        count+=1
        for field in ('attempts','full_openings','test2019_openings'):
            assert int(row[field])==o[field],(k,field)
        vals=o['values']
        if row['kind']=='loss':
            assert int(row['n'])==counts[row['branch'],row['block']],k
        for field,expected in vals.items():
            if field=='reasons':
                continue
            if field=='status':
                # Ledger exports no status; complete decision/verdict checked separately.
                continue
            if row['kind']=='name' and field in ('largest_date','without_largest'):
                assert row[mapping[field]]==''
                continue
            if row['kind'] in ('contrast','name') and field not in relevant:
                continue
            target=field
            if row['kind']=='loss':
                target='qlike' if field=='m17' else field
            elif row['kind'] in ('contrast','name','reference','transfer'):
                target=mapping.get(field,field)
            if field in ('false_increases','false_decreases'):
                continue
            if field in ('false_increase_gain','false_decrease_gain'):
                continue
            if field=='largest_date':
                assert row[target]==expected,(k,field)
                continue
            if target not in row:
                raise AssertionError('missing registered field '+str((k,target)))
            close_value(expected,row[target],str((k,field)))
            if isinstance(expected,dict) and target+'_lo' in row and row[target+'_lo']!='':
                assert max(Q(expected['lo']),Q(row[target+'_lo']))<=min(Q(expected['hi']),Q(row[target+'_hi'])),(k,target,'interval')
        if row['kind'] in ('contrast','name'):
            for side,prefix in [('increase','up'),('decrease','down')]:
                net=vals[side+'_gain']['value']
                negative=vals['false_'+side+'_gain']['value']
                close_value(net-negative,row[prefix+'_gain'],str((k,prefix,'gain')))
                close_value(-negative,row[prefix+'_harm'],str((k,prefix,'harm')))
    assert not own and count==1182
    return dict(ledger=count,attempts=270,registered_effects_checked=True)


def compare_statuses(out):
    answer={}
    for name in ('decision','verdict'):
        old=list(load_rows(out/(name+'.jsonl.gz')))
        own={(r['branch'],r.get('block',''),r['method']):r for r in old}
        count=0
        for row in author_rows(name):
            assert row.get('h','22')=='22',name
            method=row.get('method',row.get('rule','')).split('/')[0]
            k=row['branch'],row.get('block',''),method
            expected=own.pop(k)
            assert row['status']==expected['status'],(name,k)
            if name=='decision':
                for menu in MENUS[1:]:
                    assert row[menu+'_status']==expected['menus'][menu],(name,k,menu)
            count+=1
        assert not own and count==(72 if name=='decision' else 12)
        answer[name]=count
    return answer


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--approved-author-comparison',action='store_true')
    args=parser.parse_args()
    if not args.approved_author_comparison:
        parser.error('explicit approval after both own freezes required')
    out=HERE/'own_lazy'
    assert (out/'LOCK.json').exists() and (out/'SCORED.json').exists()
    result=compare_forecasts(out)
    dump_rows(HERE/'PREDICTION_COMPARE_INITIAL.jsonl.gz',[result])
    print('AUTHOR_FORECASTS_PASS',json.dumps(result,sort_keys=True),flush=True)
    result.update(compare_ledger(out))
    result.update(compare_statuses(out))
    dump_rows(HERE/'COMPARE_INITIAL.jsonl.gz',[result])
    print(json.dumps(result,sort_keys=True),flush=True)


if __name__=='__main__':
    main()
