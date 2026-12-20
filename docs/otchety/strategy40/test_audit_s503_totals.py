import pytest

from audit_s503_study import AXES, DIR, ROLES, WITNESS, lines, read
from audit_s503_totals import bind_relations


def test_s503_signed_export_guards():
    events = lines(read(DIR/'study503_matrix_02.jsonl',WITNESS['matrix']))
    rows = []
    for event in events:
        if event['event']!='RELATIONS':
            continue
        for pair in event['rows']:
            row = dict(a=pair['target'],b=pair['other'],status=pair['status'],
                       unanimous=pair['unanimous'])
            for role in ROLES:
                row[role] = pair[role]['edge']
                for axis,value in zip(AXES,pair[role]['diff']):
                    row[role+'_'+axis] = value
            rows.append(row)
    bind_relations(rows[::-1],events)
    dispute = next(r for r in rows if r['author']!=r['independent'])
    for key,value in [('author_annual','0'),('independent',False),('status','AGREE'),
                      ('unanimous',True),('b',dispute['a'])]:
        old = dispute[key]
        dispute[key] = value
        with pytest.raises(ValueError):
            bind_relations(rows,events)
        dispute[key] = old
    with pytest.raises(ValueError):
        bind_relations(rows[1:],events)
