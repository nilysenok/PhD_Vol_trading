"""Cross-check block membership by enumeration and reconcile the printed fourth series."""
import json

import numpy as np
import pytest

from audit_stages229 import HERE, draws, occurrences, signed, split_counts


@pytest.mark.parametrize('n', [3, 5, 36, 48])
def test_circular_blocks_cover_each_month(n):
    starts = np.array([[j,(j+1)%n,(j+1)%n] for j in range(n)],dtype=np.uint16)
    for m in range(n):
        listed = [sum(m in {(int(j)+d)%n for d in range(3)} for j in row) for row in starts]
        assert list(occurrences(starts,n,m))==listed


def test_invalid_month_or_block_fails():
    for m,j in [(-1,1),(3,0),(0,3),(0,-1)]:
        with pytest.raises(ValueError):
            occurrences(np.array([[j]]),3,m)


def test_paired_blocks():
    early,late = draws()
    counts=split_counts(np.ones(10000,dtype=bool),occurrences(early,48,21),occurrences(late,36,32))
    assert counts=={k:[n,n] for k,n in [('neither',1269),('early',2290),('late',2315),('both',4126)]}
    with pytest.raises(ValueError):
        split_counts(np.zeros(7,dtype=bool),early[:,0],late[:,0])


def test_signed_receipt():
    start,s2,screen,*rows,end=map(json.loads,signed(HERE/'stages229_01.jsonl',
        '0a65eb2f4249cfacb3133e3fa859a8944d5190423defef227e73789168a7ef87').splitlines())
    assert start['event']=='START' and end['event']=='PASS'
    for k,pin in start['code'].items():
        signed(HERE/k,pin)
    for name,pin in start['sources'].items():
        signed(HERE/(name+'.jsonl'),pin)
    assert (s2['adequate'],len(s2['adequate_target']),s2['losses'])==(697,5,5)
    assert screen['counts']==[114,90,82,51,48,48,45,18,0]
    assert [r['key'] for r in rows]==screen['selected']
    assert [r['key'] for r in rows if min(r['prior_months_removed'])>0]==['197A','197C','226A']
    assert all(r['first']+r['last']-r['both']==r['either']==sum(v[1] for v in r['by_presence'].values())
               for r in rows)
    assert all(r['by_presence']['both'][1]*1269 < r['by_presence']['neither'][1]*4126 for r in rows)
    for group,n,name in [('both',490,'229B'),('neither',572,'197C')]:
        assert min((r['by_presence'][group][1],r['key']) for r in rows)==(n,name)
    lines=[line[1:-1].split('|') for line in (HERE/'S3_MONTHS229.md').read_text().splitlines()
           if line.startswith('| ') and len(line.split('|'))==10]
    assert len(lines)==len(rows)+1
    for fields,r in zip(lines[1:],sorted(rows,key=lambda a:a['either'])):
        expected=[r['key'],str(r['either'])]
        expected += [str(r['by_presence'][k][1]) for k in ('both','early','late','neither')]
        expected += [f'{x:+.2f}'.replace('.',',').replace('-','−') for x in r['prior_months_removed']]
        assert [f.strip() for f in fields]==expected
