"""Independent R16-B audit, after independent prediction and metric seals."""
import csv
import gzip
from collections import defaultdict
from fractions import Fraction as Q
from itertools import zip_longest
from storage import HERE, load_rows, dump_rows, digest
from compare import AUTHOR, author_rows, ledger_key, close_value


def audit(out):
    if not (out/'LOCK.json').exists() or not (out/'SCORED.json').exists():
        raise PermissionError('own complete prediction/metric freeze required')
    primary={'forecasts','codes','frozen','coverage','R16_EARLY_LEDGER','dates','decision','verdict','manifest'}
    corrected=AUTHOR.parent/'out_fast'
    expected={name+'.csv.gz' for name in primary}
    checked,fix_hashes=set(),set()
    for row in author_rows('R16_B_MANIFEST',corrected):
        if row['role']=='primary_immutable':
            assert row['file'] in expected and row['file'] not in checked
            checked.add(row['file'])
            assert digest(AUTHOR/row['file'])==row['sha']
        elif row['role']=='R16-B':
            assert row['file'] in ('R16_NAME_WITHIN_FIX.csv.gz','R16_EARLY_LEDGER_R1.csv.gz')
            assert row['file'] not in fix_hashes
            fix_hashes.add(row['file'])
            assert digest(corrected/row['file'])==row['sha']
        else:
            assert row['role']=='specification_or_code'
    assert checked==expected
    assert len(fix_hashes)==2
    own={ledger_key(r):r['values']['within'] for r in load_rows(out/'ledger.jsonl.gz') if r['kind']=='name'}
    differences=[]
    count=0
    for old,new in zip_longest(author_rows('R16_EARLY_LEDGER'),author_rows('R16_EARLY_LEDGER_R1',corrected)):
        if old is None or new is None or list(old)!=list(new):
            raise AssertionError('corrected ledger schema/count mismatch')
        if ledger_key(old)!=ledger_key(new):
            raise AssertionError('corrected ledger keys/order mismatch')
        allowed={'within_gain','within_gain_lo','within_gain_hi'} if old['kind']=='name' else set()
        for field in old:
            if field not in allowed and old[field]!=new[field]:
                raise AssertionError('unregistered correction: '+str((ledger_key(old),field)))
        if old['kind']!='name':
            continue
        count+=1
        expected=own[ledger_key(old)]
        close_value(expected,new['within_gain'],str(ledger_key(new)))
        assert max(Q(expected['lo']),Q(new['within_gain_lo']))<=min(Q(expected['hi']),Q(new['within_gain_hi']))
        if Q(old['within_gain']) != Q(new['within_gain']):
            differences.append(dict(key=ledger_key(old),old=old['within_gain'],corrected=new['within_gain']))
    if count!=408:
        raise AssertionError('name correction volume mismatch')
    fix_rows=list(author_rows('R16_NAME_WITHIN_FIX',corrected))
    assert len(fix_rows)==408
    fixes={ledger_key(r):r for r in fix_rows}
    if set(fixes)!=set(own):
        raise AssertionError('fix-file key mismatch')
    raw={ledger_key(r):r for r in author_rows('R16_EARLY_LEDGER') if r['kind']=='name'}
    revised={ledger_key(r):r for r in author_rows('R16_EARLY_LEDGER_R1',corrected) if r['kind']=='name'}
    for k,row in fixes.items():
        for a,b in [('old_within_gain','within_gain'),('old_lo','within_gain_lo'),('old_hi','within_gain_hi')]:
            assert Q(row[a])==Q(raw[k][b]),(k,a)
        for field in ('within_gain','within_gain_lo','within_gain_hi'):
            assert Q(row[field])==Q(revised[k][field]),(k,field)
        assert all(int(row[f])==0 for f in ('attempts','full_openings','test2019_openings'))
    sums=defaultdict(lambda:[Q(0),Q(0)])
    for k,row in revised.items():
        group=k[0],k[1],k[2],k[4]
        sums[group][0]+=Q(row['within_gain_lo'])
        sums[group][1]+=Q(row['within_gain_hi'])
    global_rows={(r['branch'],r['block'],r['h'],r['rule']):r
                 for r in author_rows('R16_EARLY_LEDGER') if r['kind']=='contrast'}
    assert len(sums)==24
    for group,(lo,hi) in sums.items():
        row=global_rows[group]
        assert max(lo,Q(row['within_gain_lo']))<=min(hi,Q(row['within_gain_hi'])),group
    dump_rows(HERE/'PRIMARY_WITHIN_DIFFERENCES.jsonl.gz',differences)
    result=dict(primary_status='FAIL: name.within formula',corrected_status='PASS',
                registered_name_fields=408,numerically_changed=len(differences),
                all_other_fields_exactly_unchanged=True,verified_name_sums=24,additional_attempts=0)
    dump_rows(HERE/'CORRECTION_INITIAL.jsonl.gz',[result])
    return result


if __name__=='__main__':
    print(audit(HERE/'own_lazy'))
