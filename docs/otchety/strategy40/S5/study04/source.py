"""Access authenticated artificial S5-04 publications. No trading callbacks."""
from s504.smoke import compatible,inventory,inspect,saved
from s504.storage import TEMP,ROLES,HERE,checked_bytes,parse_entry,require,digest
from s504.replay import PINS as SYNTH
from study.source import code as previous_code

HOME=HERE/'study04'
PIN='9b3347d64912edda1c66a2fa02ec923b8651ad95474fc8f4940b889a6924a089'
CHECK=HERE/'s504/check01.jsonl'


def code():
    result={'prior/'+k:v for k,v in previous_code().items()}
    result.update({p.name:digest(checked_bytes(p)) for p in [*HOME.glob('*.py'),HOME/'PROTOCOL.md']})
    return result


def fixture(mode,role):
    require(mode in SYNTH and role in ROLES,'scope')
    root=TEMP/('candidate504_'+mode+'_01')
    require(root.resolve()==root,'synthetic root')
    raw=checked_bytes(root/'wave.jsonl')
    require(digest(raw)==SYNTH[mode] and digest(checked_bytes(CHECK))==PIN,'CHECK 01 evidence')
    events=list(map(parse_entry,raw.splitlines()))
    first=1+30*ROLES.index(role)
    entries=events[first:first+30]
    base=root/role
    require(events[0]['mode']==mode and events[-1]['status']=='SUCCESS' and
            entries[-1]['role']==role and entries[-1]['files']==inventory(base),'sealed pair')
    views,meta=inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    require(meta['run_id']==entries[2]['run_id'],'run identity')
    return meta,(
        (compatible(t),v) for t,v in saved(base,role,views))
