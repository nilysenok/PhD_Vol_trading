"""Access authenticated artificial S5-02 publications. No trading callbacks."""
from s502.smoke import compatible,inventory,inspect,saved
from s502.storage import TEMP,ROLES,HERE,checked_bytes,parse_entry,require,digest
from s502.replay import PINS as SYNTH
from study.source import code as previous_code

HOME=HERE/'study02'
PIN='d07ad632c4373a70be81eed3310da54023babb6893296e9e4eeacea3dcd8fa6e'
CHECK=HERE/'s502/check01.jsonl'


def code():
    result={'prior/'+k:v for k,v in previous_code().items()}
    result.update({p.name:digest(checked_bytes(p)) for p in [*HOME.glob('*.py'),HOME/'PROTOCOL.md']})
    return result


def fixture(mode,role):
    require(mode in SYNTH and role in ROLES,'scope')
    root=TEMP/('candidate502_'+mode+'_01')
    require(root.resolve()==root,'synthetic root')
    raw=checked_bytes(root/'wave.jsonl')
    require(digest(raw)==SYNTH[mode] and digest(checked_bytes(CHECK))==PIN,'CHECK 01 evidence')
    events=list(map(parse_entry,raw.splitlines()))
    first=1+24*ROLES.index(role)
    entries=events[first:first+24]
    base=root/role
    require(events[0]['mode']==mode and events[-1]['status']=='SUCCESS' and
            entries[-1]['role']==role and entries[-1]['files']==inventory(base),'sealed pair')
    views,meta=inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    require(meta['run_id']==entries[2]['run_id'],'run identity')
    return dict(meta,offclock=views['E_REF']['metadata']['index_off_clock']),(
        (compatible(t),v) for t,v in saved(base,role,views))
