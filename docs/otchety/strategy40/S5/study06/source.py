"""Authenticated completed artificial pairs only, no lookup of incomplete books."""
from s506.smoke import compatible,inventory,inspect,saved,freeze
from s506.matrix02 import method, CODE
from s506.budget02 import replay
from s506.storage import TEMP,ROLES,HERE,checked_bytes,parse_entry,require,digest,packed
from study.source import code as previous_code

HOME=HERE/'study06'
SYNTH=dict(cash='a0494e15b743afa1fa0d581a64bbb93bd700616af446cbed78d00c9480b58530',
           positive='6fd15d697c9b133eb3e2bbd130ff4a2b400926fe10efc202efe242bf1b027959',
           matrix='901020a3573d583ae0d24f154897b355d9a3e976f06a35f4762455c74d2e22cc')
VERSION=dict(cash='01',positive='01',matrix='02')
PIN='2d828f34bdb7c46cd29a64668d22ce5a916472627dfe7f3f447d5db261254eed'


def code():
    result={'prior/'+k:v for k,v in previous_code().items()}
    dependencies=[HERE/'study05'/k for k in ('orders.py','money.py','quota.py')]
    sources=[*HOME.glob('*.py'),HOME/'PROTOCOL.md',HOME/'STUDY.md',HERE/'s506/SMOKE.md',*dependencies]
    result.update({str(p.relative_to(HERE)):digest(checked_bytes(p)) for p in sources})
    result['evidence']=freeze()
    result['matrix02']=method()
    require(digest(packed(result['matrix02']))==PIN and digest(packed(result['evidence']))==CODE and
            result['s506/SMOKE.md']=='cfe435a705df7fe23016a998aafbf5be62d985a210fdae80b1bbc034a2baec5a',
            'changed calculation')
    return result


def fixture(mode,role):
    require(mode in SYNTH and role in ROLES,'scope')
    root=TEMP/('candidate506_'+mode+'_'+VERSION[mode])
    require(root.resolve()==root,'synthetic root')
    raw=checked_bytes(root/'wave.jsonl')
    require(digest(raw)==SYNTH[mode],'publication SHA')
    events=list(map(parse_entry,raw.splitlines()))
    first=1+30*ROLES.index(role)
    entries=events[first:first+30]
    base=root/role
    require(len(events)==62 and events[0]['sources']==freeze() and events[0]['mode']==mode and
            events[-1]['status']=='SUCCESS' and entries[-1]['role']==role and
            entries[-1]['files']==inventory(base),'sealed pair')
    if mode=='matrix':
        require(events[0]['matrix02']==method() and
                entries[-1]['meter_summary']==replay(entries[-1]['measure'],True),'meter')
    views,meta=inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    require(meta['run_id']==entries[2]['run_id'],'run identity')
    return meta,((compatible(t),v) for t,v in saved(base,role,views))
