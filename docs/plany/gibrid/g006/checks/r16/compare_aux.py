"""Registered dates/coverage and final accounting; after own scoring only."""
from collections import Counter
from fractions import Fraction as Q
from storage import HERE, load_rows, dump_rows
from compare import author_rows, close_value


def compare_aux(out):
    own={(r['branch'],r['block'],r['status']):r['n'] for r in load_rows(out/'coverage.jsonl.gz')}
    blocks={k[:2] for k in own}
    coverage=0
    seen=set()
    for row in author_rows('coverage'):
        k=row['branch'],row['block'],row['status']
        assert k[:2] in blocks and k not in seen and k[2] in ('ok','zero','outside','prefix'),k
        seen.add(k)
        assert row['h']=='22' and int(row['n'])==own.pop(k,0),k
        coverage+=1
    assert not any(own.values())
    own_dates={(r['branch'],r['block'],r['h'],r['menu'],r['rule'],r['tp']):r['gain']
               for r in load_rows(out/'dates.jsonl.gz')}
    dates=0
    for row in author_rows('dates'):
        k=tuple(row[x] for x in ('branch','block','h','menu','rule','tp'))
        value=own_dates.pop(k)
        close_value(value,row['gain'],str(k))
        assert max(Q(value['lo']),Q(row['gain_lo']))<=min(Q(value['hi']),Q(row['gain_hi'])),k
        dates+=1
    assert not own_dates
    decisions=list(load_rows(out/'decision.jsonl.gz'))
    for row in author_rows('verdict'):
        if row['branch']=='ALL':
            assert all(row[field]=='' for field in ('supported','passes','required'))
            continue
        method=row['rule'].split('/')[0]
        internal=[r for r in decisions if r['branch']==row['branch']
                  and r['method']==method and 'Q' in r['block']]
        assert int(row['supported'])==sum(r['status'] in ('fail','pass') for r in internal)
        assert int(row['passes'])==sum(r['status']=='pass' for r in internal)
        assert int(row['required'])==(3 if row['branch']=='E2016' else 9)
    result=dict(coverage_records=coverage,dates_records=dates,verdict_details=True)
    dump_rows(HERE/'COMPARE_AUX_INITIAL.jsonl.gz',[result])
    return result


if __name__=='__main__':
    out=HERE/'own_lazy'
    assert (out/'LOCK.json').exists() and (out/'SCORED.json').exists()
    print(compare_aux(out))
