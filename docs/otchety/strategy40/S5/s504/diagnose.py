"""Identify the source of the failed binary comparison using signed artificial books only."""
from pathlib import Path
import re
import sys
import pandas as pd
from control05_scores import emit
from r05_adapter import HERE,require
from r05_replay import TEMP,ROLES,sha
from s504 import smoke
from s504.coverage import MONEY
from s504.pack import shared, unpack
from s504.prefix import campaigns, compare
from s504.reader import inspect
from s504.replay import PINS
from s504.schema import DAY,NAMES
from s504.storage import checked_bytes,digest,parse_entry,packed
from c104_artifacts import verify_table

HOME=HERE/'s504'
FAIL='5aaf131328a244c6fac122851e3d0d009cebc0c3ef5680590260971040e8ddab'


def isolate(folder,role,views):
    def table(name,k):
        return verify_table(folder/'selected',views[name]['artifacts'][k])
    common=shared(table('REF118','positions'))
    traces={}
    actions={}
    for name in NAMES[1:]:
        data=unpack(common,table(name,'vector'),views[name]['projection'],role,name)
        traces[name]=campaigns(data,table(name,'trades'))
        actions[name]=table(name,'requests')
    unions={}
    for k in DAY:
        both=actions['E_'+k]
        for route,flag in ((k,False),('E_REF',True)):
            def ordered(df):
                return df.sort_values(['ticker','known']).reset_index(drop=True)
            pd.testing.assert_frame_equal(ordered(actions[route]),ordered(both[both.night==flag]),
                                          check_exact=True,check_dtype=False)
        require(not traces[k].keys()&traces['E_REF'].keys(),'overlap')
        unions[k]=compare({**traces[k],**traces['E_REF']},traces['E_'+k],True)
    pairs={x+'-'+y:compare(traces[x],traces[y]) for x,y in MONEY}
    return traces,dict(unions=unions,pairs=pairs)


def audit():
    error=checked_bytes(HOME/'replay01.jsonl')
    require(digest(error)==FAIL and parse_entry(error.splitlines()[-1])['event']=='ERROR','prefix')
    root=TEMP/'candidate504_matrix_01'
    require(root.resolve()==root,'scope')
    data=checked_bytes(root/'wave.jsonl')
    require(digest(data)==PINS['matrix'],'fixture pin')
    source=smoke.freeze()
    events=list(map(parse_entry,data.splitlines()))
    require(len(events)==62 and events[-1]['status']=='SUCCESS' and events[0]['sources']==source,
            'matrix proof')
    prior=None
    for i,role in enumerate(ROLES):
        entries=events[1+30*i:31+30*i]
        folder=root/role
        views,_=inspect(folder,'matrix',role,entries[1]['proof'],entries[3:-1])
        traces,item=isolate(folder,role,views)
        if i:
            require(item==out and traces==prior,'strict role equality')
        else:
            prior,out=traces,item
    return out


def run(num):
    require(re.fullmatch('[0-9]{2}',num),'number')
    log=HOME/('diagnose'+num+'.jsonl')
    pins={name:sha(HOME/name) for name in ('prefix.py','diagnose.py','replay.py')}
    emit(log,'START',code=pins,matrix=PINS['matrix'],failure=FAIL)
    try:
        evidence=audit()
        require(all(sha(HOME/k)==v for k,v in pins.items()),'source drift')
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',evidence=evidence)
    print(sha(log),evidence['unions']['Q'])


if __name__=='__main__':
    run(sys.argv[1])
