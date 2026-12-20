"""Preserve both preview reservations and the byte identities of the terminated calculation."""
import os
import subprocess
from flow7 import HERE,digest,admit7 as a,s


PINS={
    'views327_01.json':'b347a4794785ea371a4d210b06583b477a400720dff8a683df54cb1df11309dc',
    'views327_02.json':'5e950d23cada29934b80401f47b610a17b2b1a336cdce7769297a334cae4f2da',
    'log327_01_STOP.jsonl':'3faff0d85254bd0e1be005968871e562225649f48f807615403414174e552592'
}
MASK='cb52aedf503959fc936781facba061b1b5cab2a7315394af0804ec638655dfe2'
PREFIX={'balance_masks.npz':MASK,'journal.jsonl':PINS['log327_01_STOP.jsonl'],
        'normal.npz':'06d50213b05b842ff612139cf17c8f6a4ef37add44853075c6b71eae5c715077'}


def check():
    for key,pin in PINS.items():
        assert digest(HERE/key)==pin
    assert a.count(327)==760


def prefix(pins):
    folder=s.ROOT/'327'/'01'
    assert set(p.name for p in folder.iterdir())==set(PREFIX)
    for name,value in PREFIX.items():
        path=folder/name
        assert digest(path)==value
        pins[os.path.relpath(path,HERE)]=value
    return pins


def pin(n,pins):
    assert n>=327
    check()
    names=[*PINS,'ALLOW327.md','ALLOW327B.md']
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*names],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    for name in names:
        pins[name]=digest(HERE/name)
    return prefix(pins)
