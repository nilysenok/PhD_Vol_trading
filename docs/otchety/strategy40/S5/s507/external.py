"""Reproduce the three signed external receipts in memory. Never call their writers."""
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
import sys

from s507.storage import checked_bytes, digest, HERE, packed, parse_entry, require
from s507.publication import BIND, PLAN, PLACEMENT, DECISION

ROOT=HERE.parent
ORDER=('s507_01.jsonl','s507_plan_01.jsonl','s507_disk_01.jsonl')
WAVES=dict(cash='35e3ba135b469ed530c3384fcfc29e6dd8723f4e214541facba1898f9ffbe5ad',
           positive='edbc9ecee086dfe10b3dd0ced740b1e574834ff956a723f9008bcf69d03a81c1',
           matrix='f00b9cc1c996da4c439403ee0dc9e115c6ce20b17a6d42ce74d03a25a8b12349')
PINS={
    'audit_s507.py':'c4b5183ee7371dc7933dcb3eb6eaf766bbd4e30728fc935e110d22fdd2dcdb12',
    's507_01.jsonl':'e6c0b4b5f0acd06a2539aedeb512ede8631c6c63eb8ae0fb39edd66ca81071dc',
    'audit_s507_plan.py':'bb5f5c38d901333ce787e194fd3179df019f90a04d9c70068ba51f2c25c95d03',
    's507_plan_01.jsonl':'96491149f372e48651c8f8c0edcf9ab3130fdcad86ba709dd832ca9639b2aff7',
    'audit_s507_disk.py':'70f4b54555f0123e86e85eb579791d74d209c3a89649df72e0223667e419fdeb',
    's507_disk_01.jsonl':'1a21966b3bb193ec3989224ae216cb8d45d0dc3d572958886d04500e60710d6e',
    'test_audit_s507.py':'421e9b0c096bc1f0c131715bf162326f3adc9156351200777b015a9798a6829b',
    'test_s507_witness.py':'60b3007846b6bc866f10e284556c40cde33202b7a0558f648c87a2feea33400e',
    'S5_BUDGET07.md':'04297c9f6c4d924d23c584bb2f6f7686b680ebfac37bf0bc265974801e597fb5',
    'audit_s506_disk.py':'abe43e4df2f0528b4dc43a2e534bbd3ea190492a14cfb29454b6f6ad297ceda2',
    'audit_s506_matrix.py':'3b5f7ca5a755f08041f55fbde48dbb2819e91eed3d77c16e36dbab76fc9f62f7',
    'audit_s506_prefix.py':'f05c9c08dbfbdd218b9d580ea886c4d4c88e7867c29636d9734d58a15f4849c6',
    'audit_s506_plan.py':'7af18e7a2580799d29114e820473dd997688a429fd31b398c2ce7041327b6d78',
    'audit_s503.py':'412accdc756393e6def612e07e3403a0530b1d7cb2f3ac9192bacc06942f8853',
    'audit_s504.py':'6e3591aeacfab091e52afafa879f0cd326ebe4150f4ea115ada9269adf118560',
    'audit_c131.py':'2e76a4141a84e7fe86af290fb253f10c7f35ec5210ddf7f2404e23f50b99b7ee',
}


def by_name(names):
    return {k:PINS[k] for k in names.split()}


def headers():
    return [
        dict(inputs=WAVES,method=BIND,scope='artificial S5-07 only',
             code=by_name('audit_s507.py test_audit_s507.py test_s507_witness.py audit_c131.py '
                          'audit_s504.py audit_s506_prefix.py audit_s506_matrix.py')),
        dict(inputs=[PLAN,WAVES['matrix'],WAVES['positive']],code=PINS['audit_s507_plan.py']),
        dict(inputs=[PINS[ORDER[1]],PLAN,DECISION,PLACEMENT],
             code=by_name('audit_s507_disk.py audit_s506_disk.py audit_s507_plan.py'))
    ]


def authenticated():
    journals={}
    for name,pin in PINS.items():
        raw=checked_bytes(ROOT/name)
        require(digest(raw)==pin,'external SHA mismatch '+name)
        if name in ORDER:
            journals[name]=raw
    return journals


def methods():
    saved=list(sys.path)
    sys.path.insert(0,str(ROOT))
    try:
        modules=tuple(import_module(name) for name in ('audit_s507','audit_s507_plan','audit_s507_disk'))
        for leaf in PINS:
            if leaf.endswith('.py') and leaf[:-3] in sys.modules:
                require(Path(sys.modules[leaf[:-3]].__file__).resolve()==ROOT/leaf,'foreign audit code')
        return modules
    finally:
        sys.path[:]=saved


def replay(index,method,data):
    name=ORDER[index]
    amount=(6,2,2)[index]
    label,stamp=('status','at') if index==0 else ('event','utc')
    expected=[]
    for line in data.splitlines():
        item=parse_entry(line)
        dt=datetime.fromisoformat(item.pop(stamp))
        require(dt.tzinfo==timezone.utc and type(item['calls']) is int and item['calls']==0,'external event')
        expected.append(item)
    terminal='SUCCESS' if index==0 else 'PASS'
    require([e[label] for e in expected]==['START']+amount*['ROLE']+[terminal],'external order')
    result=[]
    def record(event,**fields):
        result.append(dict({label:event},calls=0,**fields))
    record('START',**headers()[index])
    if index==0:
        outcome=method.audit(record)
        require(outcome==dict(unique_ids=156,files=2088,readings=7998,permissions=6*31042*12),
                'external shape')
        record('SUCCESS',**outcome)
    elif index==1:
        method.estimate(record)
        record('PASS',verified=1152)
    else:
        method.audit(PLACEMENT,record)
        record('PASS',verified=576)
    require(packed(result)==packed(expected),'external reproduction '+name)
    return dict(name=name,sha=PINS[name],roles=amount,terminal=terminal,
                normalized=digest(packed(result)),calls=0)


def verify():
    originals=authenticated()
    modules=methods()
    summaries=[]
    for i,name in enumerate(ORDER):
        require(originals==authenticated(),'before independent review')
        summaries.append(replay(i,modules[i],originals[name]))
        require(originals==authenticated(),'after independent review')
    return summaries
