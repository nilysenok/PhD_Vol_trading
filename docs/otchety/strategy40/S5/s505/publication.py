"""S5-05 quota and publication. Imports alone do not open market files."""
import uuid

from r05_replay import ROLES, TEMP
from s505.pack import limit
from s505.storage import (Books as SyntheticBooks, HERE, MIB, PLANNED, canonical,
                          checked_bytes, digest, forecast, goals, packed, parse_entry, require)

GIB=1024*MIB
FOLDER=HERE/'s505'
PLAN='65383679ace59a3a4ab9d5641038be6642fbc1526bca01b8f7c03bdd7e57cb74'
PLACEMENT='693d3e8484acac391c16de968cdc52a05c64fc6944a897da2b13efe705425551'


def projected(role):
    def events(path,sha):
        data=checked_bytes(FOLDER/path)
        require(digest(data)==sha,'invalid artifact '+path)
        return [parse_entry(b) for b in data.splitlines()]
    before=events('estimate01.jsonl',PLAN)
    after=events('place01.jsonl',PLACEMENT)
    require(before[-1]['event']=='OVER_LIMIT' and before[0]['limit']==GIB
            and after[0]['act']=='d84dbc86098885901cca35e212252b9880384e3cf1ed6d52c84803a35fc128ef'
            and after[0]['limit']==2*GIB and after[0]['reserve']==4*GIB and after[-1]['event']=='SUCCESS' and
            after[0]['pin']==PLAN,'unverified placement')
    i=ROLES.index(role)
    trial=before[2+2*i]
    done=after[2+2*i]
    require(trial['role']==done['role']==role and done['count']==len(trial['items'])==288
            and done['charged']<2*GIB and trial['charge']<=2*GIB,'quota status')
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
                and go['decision']=='GO' and go['role']==role and go['calls']==26 and go['round']=='S505'
                and budget.limit==2*GIB and budget.reserve>=4*GIB
                and budget.pending==(2*GIB if role=='author' else 0),'role budget')
        self.b,self.role,self.mode = budget,role,mode
        self.due = projected(role)
        self.root = budget.root/'selected'
        self.logpath = self.root/'lifecycle.jsonl'
        self.boot = self.b.root/'boot.jsonl'
        self.registry = self.b.root/'attempts.csv'
        self.uid = uuid.uuid4().hex
        self.meta = dict(role=role,mode=mode,ids=list(PLANNED),round='S5-05',proof=proof,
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
