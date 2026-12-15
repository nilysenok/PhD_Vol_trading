"""Compare only after own all18 freeze. No old rows are ever fit/query inputs."""
from itertools import zip_longest
import json,gzip,struct
from source18 import permit,HERE,G006
from timeline import blocks
from storage18 import write,checksum


def same(a,b):return struct.pack('<d',a)==struct.pack('<d',b)


def run():
    permit();root=HERE/'own'
    if not(root/'LOCK.jsonl.gz').exists():raise PermissionError('own complete18 freeze first')
    lock=json.loads((HERE/'R18_SOURCE_LOCK.json').read_text())
    files={r['path']:r['sha256']for r in lock['R17_compare_only_files']}
    result=[]
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for block,cut,stop in blocks(y):
            tag=branch+'_'+block;name=tag+'_predictions.jsonl.gz'
            # Fixed old whitelist path, metadata never supplies a file route.
            relative='g006/checks/r17/own/'+name;old=G006/'checks/r17/own'/name
            expected=files[relative]
            if checksum(old)!=expected:raise ValueError('STOP_INPUT old R17 frozen file SHA')
            count=cold=not_ready=constant=0
            with gzip.open(root/name,'rt')as a,gzip.open(old,'rt')as b:
                for left,right in zip_longest(a,b):
                    if left is None or right is None:raise AssertionError('R17 replay length')
                    left,right=json.loads(left),json.loads(right)
                    if(left['ticker'],left['s'])!=(right['ticker'],right['s']):raise AssertionError('R17 replay keys')
                    for key in ('B','XP','T'):
                        if not same(left[key],right[key]):raise AssertionError('R17 replay source '+key)
                    aa,bb=left['answer'],right['answer']
                    for key in ('mu','S','C'):
                        if not same(aa[key][0],bb[key][1]):raise AssertionError('R17 replay '+key)
                    if aa['ready_meta']!=bb['ready_meta']or aa['ready_T']!=right['ready_T']:raise AssertionError('R17 replay readiness')
                    count+=1;cold+=not aa['ready_meta'];not_ready+=not aa['ready_T']
            result.append(dict(branch=branch,block=block,h=22,rows=count,cold_meta=cold,not_ready_T=not_ready,
                old_file_sha256=expected,status='PASS_all_hypothetical_mu_R_S_R_C_R'))
    write(HERE/'REPLAY_R17_INITIAL.jsonl.gz',result)
    print('OWN_R18_R17_REPLAY_PASS',len(result),'rows',sum(r['rows']for r in result),flush=True)

if __name__=='__main__':run()
