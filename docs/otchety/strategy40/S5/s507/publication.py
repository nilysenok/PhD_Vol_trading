"""S5-07 quota and publication. Imports alone do not open market files."""
import uuid

from r05_replay import ROLES, TEMP
from s507.pack import limit
from s507.storage import (Books as SyntheticBooks, HERE, MIB, PLANNED, canonical,
                          checked_bytes, digest, forecast, goals, packed, parse_entry, require)

GIB=1024*MIB
FOLDER=HERE/'s507'
from s507.place import FORECAST as PLAN,DECISION,RESERVED,replay,FIELDS
from s507.forecast import BIND,SOURCES
PLACEMENT='8310fea3d86b0f02accd43740db93ed5c6de66927d24223cec167143cefbd4dc'


def projected(role):
    def events(path,sha):
        data=checked_bytes(FOLDER/path)
        require(digest(data)==sha,'invalid artifact '+path)
        return [parse_entry(b) for b in data.splitlines()]
    before=events('estimate01.jsonl',PLAN)
    after=events('place01.jsonl',PLACEMENT)
    require(before[-1]['event']=='FITS' and before[0]['limit']==GIB
            and before[0]['method']==after[0]['method']==BIND and before[0]['sources']==after[0]['sources']==SOURCES
            and after[0]['act']==DECISION and after[0]['limit']==GIB and
            after[0]['reserve']==RESERVED and after[-1]['event']=='SUCCESS' and
            after[0]['pin']==PLAN and all(q['calls']==0 for q in before+after),'unverified placement')
    require([e['event'] for e in before]==['START','SCHEMA','MEASURED','SCHEMA','MEASURED','FITS']
            and [e['event'] for e in after]==['START','ROLE_START','ROLE_END','ROLE_START','ROLE_END','SUCCESS'],
            'receipt order')
    i=ROLES.index(role)
    trial=before[2+2*i]
    done=after[2+2*i]
    require(trial['role']==done['role']==role and done['count']==len(trial['items'])==288
            and done['charged']==max(done['measured'],done['estimate'])<GIB and trial['charge']<=GIB,'quota status')
    require(done['fields']==FIELDS and done['meter_sha']==digest(packed(done['readings'])) and
            replay(done['readings'],GIB if i==0 else 0,True)==(done['measured'],[]),'budget meter')
    charges={}
    for item in trial['items']:
        key=item['name'],item['kind']
        require(limit(*key)==item['rows'] and key not in charges and
                0<item['size']<=item['charge'],'invalid estimate')
        charges[key]=item['charge']
    require(set(charges)==set(forecast(role)) and sum(charges.values())+
            before[0]['service']+before[0]['safety']==trial['charge'],'unexpected projection')
    return charges


class Books(SyntheticBooks):
    """Same writer, fixed historical quota and bound release. No synthetic flag allowed."""
    def __init__(self,budget,role,proof):
        mode='R'
        go=proof['grant']
        require(role in ROLES and budget.root.name==role and budget.root.parent.parent==TEMP
                and budget.root.resolve()==budget.root and budget.root.parent.name==go['out'].split('/')[-1]
                and go['decision']=='GO' and go['role']==role and go['calls']==26 and go['round']=='S507'
                and budget.limit==GIB and budget.reserve>=10*GIB
                and budget.pending==(GIB if role=='author' else 0),'role budget')
        self.b,self.role,self.mode = budget,role,mode
        self.due = projected(role)
        self.root = budget.root/'selected'
        self.logpath = self.root/'lifecycle.jsonl'
        self.boot = self.b.root/'boot.jsonl'
        self.registry = self.b.root/'attempts.csv'
        self.uid = uuid.uuid4().hex
        self.meta = dict(role=role,mode=mode,ids=list(PLANNED),round='S5-07',proof=proof,
                         target_csv=goals(),synthetic=mode!='R')
        self.h = digest(canonical(self.meta).encode())
        self.prefix,self.starts,self.results = {},[],{}
        self.pending,self.common,self.bound = None,None,None
        self.failed = self.closed = self.sealed = False
        self.fixed = {}
        try:
            self.plan()
            self.log('START',boot=True,attempt_id='BOOT',name='BOOT')
            self.b.mkdir(self.root)
            self.save('provenance.json',packed(dict(provenance=self.meta,provenance_sha256=self.h,
                                                    run_id=self.uid)))
            self.log('RUN_START',name='run')
        except BaseException as exc:
            self.aborted(exc)
            raise

    def plan(self):
        # Same service allowance as estimate01. The budget adds its own emergency margin.
        self.b.plan(16*MIB+sum(self.due.values()))
