"""Access authenticated artificial S5-05 publications. No trading callbacks."""
from s505.smoke import compatible,inventory,inspect,saved
from s505.storage import TEMP,ROLES,HERE,checked_bytes,parse_entry,require,digest
from s505.smoke import freeze
SYNTH=dict(cash='ae247ada450e8ba73e2d0e4f123cf7d9e6cb33c571a5a01b3bbe0b058f23140f',
           positive='1380b31277f663a6d841288fa38c5456947dd904b21f48b54a7f48d11ba99cbd',
           matrix='92e2bbc8946519aa2ab79e5f90070b840ae17fa256f4521dcf0d921f4cf8de8e')
from study.source import code as previous_code

HOME=HERE/'study05'
PIN='79859d7c97ae568584e37acd9ee5b70e10c6eb58af19beb0c2b3998417743516'
CHECK=HERE/'s505/check01.jsonl'


def code():
    result={'prior/'+k:v for k,v in previous_code().items()}
    result.update({p.name:digest(checked_bytes(p)) for p in [*HOME.glob('*.py'),HOME/'PROTOCOL.md']})
    result['evidence']=freeze()
    return result


def fixture(mode,role):
    require(mode in SYNTH and role in ROLES,'scope')
    root=TEMP/('candidate505_'+mode+'_01')
    require(root.resolve()==root,'synthetic root')
    raw=checked_bytes(root/'wave.jsonl')
    require(digest(raw)==SYNTH[mode] and digest(checked_bytes(CHECK))==PIN,'CHECK 01 evidence')
    events=list(map(parse_entry,raw.splitlines()))
    first=1+30*ROLES.index(role)
    entries=events[first:first+30]
    base=root/role
    require(events[0]['sources']==freeze() and events[0]['mode']==mode and events[-1]['status']=='SUCCESS' and
            entries[-1]['role']==role and entries[-1]['files']==inventory(base),'sealed pair')
    views,meta=inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    require(meta['run_id']==entries[2]['run_id'],'run identity')
    return meta,(
        (compatible(t),v) for t,v in saved(base,role,views))
