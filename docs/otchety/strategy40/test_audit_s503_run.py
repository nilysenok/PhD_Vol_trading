"""Metadata faults in synthetic S5-03 publications, including a changed CSV prefix."""
from copy import deepcopy

import pytest

from audit_s503_run import BASE, PINS, lines, publication, read, start, walk


def test_s503_count_chain():
    counters,ids = start()
    assert counters==dict(S5=9539,S6=11157) and len(ids)==162
    for pins in ([],['0'*64]*2,['00'],['x'*64],['1'*64,'2'*64,'3'*64]):
        with pytest.raises(ValueError):
            walk(pins)


def test_s503_faults():
    root = BASE/'candidate503_cash_01'
    log = lines(read(root/'wave.jsonl',PINS['cash']))
    proof = log[2]['proof']
    intact = log[3:29]
    def audit(items,seen=None):
        return publication(root/'author','cash',proof,items,set() if seen is None else seen)
    identities = set()
    valid = audit(intact,identities)
    assert len(identities)==25 and valid['files']==323 and len(valid['ids'])==24
    with pytest.raises(ValueError,match='identity'):
        audit(intact,identities)
    for index,key,value,reason in (
            (0,'boot','0'*64,'lifecycle'),
            (1,'csv',intact[2]['csv'],'prefix'),
            (24,'start',intact[23]['start'],'START'),
            (-1,'charged',2**28+1,'budget'),
            (-1,'logical',intact[-1]['logical']+1,'budget'),
            (-1,'proof',{},'identity'),
            (-1,'files',{},'inventory')):
        rows = deepcopy(intact)
        rows[index][key] = value
        with pytest.raises(ValueError,match=reason):
            audit(rows)
