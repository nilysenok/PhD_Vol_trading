"""One18-scope/54-delivery source precontrol, with proved content-prefix reuse."""
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from .keys import schedule,NAMES
from .prefix import build


@dataclass(frozen=True)
class Plan:
    prefixes: dict
    scopes: tuple
    deliveries: tuple
    gates: tuple
    passed: bool
    source_domain_failure: bool


def prepare(sources,natives,config_digest,code_digest):
    expected=schedule()
    if set(natives)!=set(expected) or set(sources)!={'full','T2019'}:raise ValueError('842_EXACT54_METADATA')
    cached={};scopes={};rows=[]
    for key in sorted(expected):
        info=expected[key];meta=natives[key];scope=(info['tag'],info['block'])
        if (meta.key!=key or meta.tag!=info['tag'] or meta.block!=info['block'] or meta.h!=info['h']
            or meta.cut!=info['cut'] or meta.end!=info['end'] or meta.names!=NAMES):raise ValueError('842_METADATA_SCOPE')
        if scope not in scopes:
            prefix=build(sources[info['tag']],info['cut'],config_digest,code_digest)
            reuse=prefix.cache_key in cached
            if reuse and cached[prefix.cache_key].past_digest!=prefix.past_digest:raise ValueError('842_PREFIX_REUSE_PROOF')
            cached.setdefault(prefix.cache_key,prefix)
            scopes[scope]=dict(tag=scope[0],block=scope[1],prefix_key=prefix.cache_key,reused=reuse,status=prefix.status)
        prefix=cached[scopes[scope]['prefix_key']]
        counts=np.where(prefix.active,len(meta.s),0) if prefix.status=='READY' else np.zeros(17,int)
        rows.append(dict(key=key,tag=meta.tag,block=meta.block,h=meta.h,prefix_key=prefix.cache_key,
            status=prefix.status,counts=tuple(map(int,counts)),active_names=int(((counts>=22)&prefix.active).sum()),
            passed=bool(prefix.status=='READY' and ((counts>=22)&prefix.active).sum()>=9),origins=len(meta.s)))
    gates=[]
    for tag in ('full','T2019'):
        year={'full':2016,'T2019':2018}[tag]
        for h in (1,5,22):
            own=[r for r in rows if r['tag']==tag and r['h']==h];quarters=[r for r in own if 'Q' in r['block']]
            outer=next(r for r in own if r['block']==str(year));wins=sum(r['passed'] for r in quarters)
            gates.append(dict(tag=tag,h=h,quarters=wins,total_quarters=len(quarters),outer=outer['passed'],
                passed=bool(wins*4>=3*len(quarters) and outer['passed'])))
    if len(scopes)!=18:raise ValueError('842_EXACT18_SCOPES')
    frozen=lambda entries:tuple(MappingProxyType(dict(r)) for r in entries)
    failure=any(p.status=='SOURCE_DOMAIN_FAILURE' for p in cached.values())
    return Plan(MappingProxyType(cached),frozen(scopes.values()),frozen(rows),frozen(gates),
        bool(not failure and all(g['passed'] for g in gates)),failure)
