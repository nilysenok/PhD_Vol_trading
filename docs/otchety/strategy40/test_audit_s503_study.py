import pytest

from audit_s503_study import DIR,WITNESS,lines,read,relations


def matrix():
    return lines(read(DIR/'study503_matrix_02.jsonl',WITNESS['matrix']))


def test_s503_signed_disagreements_are_specific_to_the_artificial_matrix():
    rows = matrix()
    assert relations(rows,'matrix')=='FRONT_DISAGREEMENT'
    for mode in ('cash','positive','R'):
        with pytest.raises(ValueError):
            relations(rows,mode)


def test_s503_signed_pair_faults():
    for field in ('edge','sign','pair','unanimous','payload'):
        rows = matrix()
        r = rows[-17]['rows'][0]
        if field=='edge':
            r['author']['edge'] = not r['author']['edge']
        elif field=='sign':
            r['independent']['sign'][1] = 2
        elif field=='pair':
            r['other'] = r['target']
        elif field=='unanimous':
            r['unanimous'] = not r['unanimous']
        else:
            rows[-1]['graph']['sha256'] = '0'*64
        with pytest.raises(ValueError):
            relations(rows,'matrix')
