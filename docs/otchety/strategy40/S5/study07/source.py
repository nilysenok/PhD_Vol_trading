"""Authenticated completed artificial pairs only, no lookup of incomplete books."""
from s507.smoke import compatible,inventory,inspect,saved,freeze
from s507.meter import replay
from s507.storage import TEMP,ROLES,HERE,checked_bytes,parse_entry,require,digest,packed
from study.source import code as previous_code

HOME=HERE/'study07'
SYNTH=dict(cash='35e3ba135b469ed530c3384fcfc29e6dd8723f4e214541facba1898f9ffbe5ad',
           positive='edbc9ecee086dfe10b3dd0ced740b1e574834ff956a723f9008bcf69d03a81c1',
           matrix='f00b9cc1c996da4c439403ee0dc9e115c6ce20b17a6d42ce74d03a25a8b12349')
VERSION=dict.fromkeys(SYNTH,'01')
PIN='66cd6e7614460074300972920de99ae693b36c89a9c5a913777a590abec88859'


def code():
    result={'prior/'+k:v for k,v in previous_code().items()}
    dependencies=[HERE/'study05'/k for k in ('orders.py','money.py','quota.py')]
    sources=[*HOME.glob('*.py'),HOME/'PROTOCOL.md',HOME/'GEOMETRY.md',HERE/'s507/SMOKE01.md',HOME/'STUDY.md',HERE/'s507/SMOKE.md',*dependencies]
    result.update({str(p.relative_to(HERE)):digest(checked_bytes(p)) for p in sources})
    result['evidence']=PIN
    require(result['s507/SMOKE01.md']=='2e765ddc735a767510c4c73cd7942dae3fd58eb1abf8aefea98e63091009a6b4' and
            result['study07/PROTOCOL.md']=='3fada855c0c02a3285cfeb381e705bc5d26886a1b67f900cf5c5922eaab58ab4' and
            result['study07/GEOMETRY.md']=='65d0e19d7a1d7112d33ff24d16803241be6a755f616d380f4cc6e766f2cc536b',
            'changed calculation')
    return result


def fixture(mode,role):
    require(mode in SYNTH and role in ROLES,'scope')
    root=TEMP/('candidate507_'+mode+'_'+VERSION[mode])
    require(root.resolve()==root,'synthetic root')
    raw=checked_bytes(root/'wave.jsonl')
    require(digest(raw)==SYNTH[mode],'publication SHA')
    events=list(map(parse_entry,raw.splitlines()))
    first=1+30*ROLES.index(role)
    entries=events[first:first+30]
    base=root/role
    from study07.signs import CHAINS
    method=freeze()
    require(digest(packed(method))==PIN and len(events)==62 and events[0]['sources']==method and events[0]['mode']==mode and
            events[-1]['status']=='SUCCESS' and events[-1]['result']['coverage']['evidence']==CHAINS[mode]
            and all(q['role']==role for q in entries) and
            entries[-1]['files']==inventory(base),'sealed pair')
    require([e['status'] for e in events]==['START']+
            (['SETUP','OPEN','BOOT']+['CALL']*26+['PUBLISHED'])*2+['SUCCESS'] and
            events[0]['name']==root.name and events[0]['calls_R']==0 and
            events[0]['previous']=={k:SYNTH[k] for k in list(SYNTH)[:list(SYNTH).index(mode)]} and
            len({r['start']['attempt_id'] for r in events if r['status']=='CALL'})==52 and
            entries[1]['proof']==entries[-1]['proof'] and entries[1]['proof']['method']==PIN and
            entries[-1]['meter_summary']==replay(entries[-1]['measure'],True),'meter or receipt')
    views,meta=inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    require(meta['run_id']==entries[2]['run_id'],'run identity')
    return meta,((compatible(t),v) for t,v in saved(base,role,views))
