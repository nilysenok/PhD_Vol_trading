"""Metadata faults in synthetic S5-04 publications, including a changed CSV prefix."""
from copy import deepcopy

import pytest

from audit_s504_run import BASE, PINS, lines, publication, read, start, walk


def test_s504_count_chain():
    counters,ids = start()
    assert counters==dict(S5=9587,S6=11157) and len(ids)==210
    for pins in ([],['0'*64]*2,['00'],['x'*64],['1'*64,'2'*64,'3'*64]):
        with pytest.raises(ValueError):
            walk(pins)


def test_s504_faults():
    root = BASE/'candidate504_cash_01'
    log = lines(read(root/'wave.jsonl',PINS['cash']))
    proof = log[2]['proof']
    intact = log[3:31]
    def audit(items,seen=None):
        return publication(root/'author','cash',proof,items,set() if seen is None else seen)
    identities = set()
    valid = audit(intact,identities)
    assert len(identities)==27 and valid['files']==348 and len(valid['ids'])==26
    with pytest.raises(ValueError,match='identity'):
        audit(intact,identities)
    for index,key,value,reason in (
            (0,'boot','0'*64,'lifecycle'),
            (1,'csv',intact[2]['csv'],'prefix'),
            (26,'start',intact[25]['start'],'START'),
            (-1,'charged',2**28+1,'budget'),
            (-1,'logical',intact[-1]['logical']+1,'budget'),
            (-1,'proof',{},'identity'),
            (-1,'files',{},'inventory')):
        rows = deepcopy(intact)
        rows[index][key] = value
        with pytest.raises(ValueError,match=reason):
            audit(rows)
