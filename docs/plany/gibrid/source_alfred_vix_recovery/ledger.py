"""New ledger keeps original accepted bytes once; old rejected budget is inherited."""
from pathlib import Path
import json
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_dense.storage import Ledger,dump
from .snapshot import sha,load_plan,HERE

class RecoveryLedger(Ledger):
    def __init__(self,root,plan=None,seal=None):
        super().__init__(root);self.plan=plan if plan is not None else load_plan()
        if seal is None:
            C.require(sha(HERE/'OLD_SEAL.json')==self.plan['old_seal_sha256'],'V2 ledger old seal')
            seal=json.loads((HERE/'OLD_SEAL.json').read_text())
        self.old_files=seal['files']
        self.inherited=int(self.plan['inherited_rejected_bytes'])
        self.seed_keys=set(self.plan['seed_accepted_keys'])
        self.allowed={x['key'] for x in self.plan['schedule']}
    def total_bytes(self):return self.inherited+super().total_bytes()
    def existing(self,row):
        key=C.key(row)
        C.require(key in self.seed_keys or key in self.allowed,'key outside recovery scope')
        try:record=super().existing(row)
        except FileNotFoundError as e:raise C.IncompleteCollection('Missing persistent artifact: STOP without repeat') from e
        if record is None and key in self.seed_keys:
            raise C.IncompleteCollection('Accepted old seed missing; never re-request it')
        if record is not None and key in self.seed_keys:
            linkage=json.loads((self.root/'SEED_LINKAGE.json').read_text())
            C.require(linkage.get('old_seal_sha256')==self.plan['old_seal_sha256'],'seed old-seal binding')
            C.require(linkage.get('seed_count')==len(self.seed_keys) and {x['key'] for x in linkage['links']}==self.seed_keys,'seed set')
            entry=next((x for x in linkage['links'] if x['key']==key),None)
            C.require(entry is not None,'seed provenance absent')
            expected={f'{d}/{key}.{e}' for d,e in [('results','json'),('intents','json'),('bodies','csv')]}
            C.require(set(entry['files'])==expected,'seed file set')
            for path,r in entry['files'].items():
                original=self.old_files['work/'+path]
                C.require(sha(self.root/path)==r['seed_sha256']==r['original_sha256']==original['sha256'],'seed provenance hash')
        if record is not None and key in self.allowed:
            retry=key==self.plan['controlled_retry_key']
            C.require(type(record.get('attempt_number')) is int and record['attempt_number']==(2 if retry else 1),'attempt number changed')
            expected=self.plan['original_failure_result_sha256'] if retry else None
            C.require(record.get('previous_failure_result_sha256')==expected,'previous failure linkage')
            if retry:
                path=self.root/'resolution/attempt2_outcome.json'
                C.require(path.exists(),'retry resolution incomplete: STOP without repeat')
                x=json.loads(path.read_text())
                C.require(x.get('key')==key and x.get('original_failure_result_sha256')==expected and x.get('attempt')==2,'resolution authority')
                C.require(x.get('new_result_sha256')==sha(self.path('results',row)),'resolution/result SHA')
                C.require(x.get('new_body_sha256')==record['body_sha256'],'resolution/body SHA')
                C.require(type(x.get('resolved')) is bool and x['resolved']==(record['status_kind']=='ACCEPTED'),'resolution status')
                C.require(x.get('source_model_admission') is False and x.get('predictor_admission') is False,'resolution model scope')
        return record
    def begin(self,row):
        C.require(C.key(row) in self.allowed,'network attempt on previously accepted seed forbidden')
        super().begin(row)
    def finish(self,row,response,mode='NETWORK',number=None):
        key=C.key(row);retry=key==self.plan['controlled_retry_key']
        response=dict(response,attempt_number=2 if retry else 1,
            previous_failure_result_sha256=self.plan['original_failure_result_sha256'] if retry else None)
        record=super().finish(row,response,mode=mode,number=number)
        if retry:
            outcome=dict(key=key,attempt=2,original_failure_result_sha256=self.plan['original_failure_result_sha256'],
                new_result_sha256=sha(self.path('results',row)),new_body_sha256=record['body_sha256'],
                resolved=record['status_kind']=='ACCEPTED',source_model_admission=False,predictor_admission=False)
            dump(self.root/'resolution/attempt2_outcome.json',outcome)
        return record
