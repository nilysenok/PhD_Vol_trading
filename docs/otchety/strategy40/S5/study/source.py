"""Only the CHECK02 generated trees. Author and independent publications are disjoint."""
from pathlib import Path
import hashlib
from candidate.livecheck import compatible,inventory,inspect,saved
from candidate.storage import TEMP,ROLES,HERE,checked_bytes,parse_entry,require,digest
from r05_adapter import SOURCE

HOME = HERE/'study'
PIN = '6afc25f8c84caeb1ae059175bf3b9a1619b085034fdcffa4450ad15ffa4db8ef'
SYNTH = dict(cash='6c4d9010ed7664b126ace1617cc5c4fcdf6ba8ad4a72b23309869023de812725',
             positive='92b1b333bb1f2e65437afd4ca9f724c86d0f94715082d2fd36a03e80788e1963')


def code():
    items = list(HOME.glob('*.py'))+[HOME/'PROTOCOL.md']
    items += [SOURCE/f'revision_market_{k}.py' for k in
              'author author_book author_io check_core check_paths check_labels check_pairs'.split()]
    return {p.name:digest(checked_bytes(p)) for p in items}


def fixture(mode,role):
    require(mode in SYNTH and role in ROLES,'scope')
    root = TEMP/('candidate05_'+mode+'_02')
    raw = checked_bytes(root/'wave.jsonl')
    require(root.resolve()==root and digest(raw)==SYNTH[mode] and
            raw==checked_bytes(HERE/'candidate'/(mode+'02.jsonl')) and
            digest(checked_bytes(HERE/'candidate/check02.jsonl'))==PIN,'CHECK 02 evidence')
    events = list(map(parse_entry,raw.splitlines()))
    first = 1+22*ROLES.index(role)
    entries = events[first:first+22]
    base = root/role
    require(events[0]['mode']==mode and events[-1]['status']=='SUCCESS' and
            entries[-1]['role']==role and entries[-1]['files']==inventory(base),'sealed pair')
    views,meta = inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    require(meta['run_id']==entries[2]['run_id'],'run identity')
    return meta,((compatible(t),v) for t,v in saved(base,role,views))
