"""Second-side published neighbors only. No generator imports or positions."""
import math
import os
from revision_joint_verify import check
from revision_pareto_check import D,ROOT,Y,GOAL,Study,sha,need,unique,json

LOCKS = {117:'962cdd73a3696dc840835cc54e5aeae3528cff11bf16215f25c982499c5bc776',
         118:'9bd4d4a2fc6c00bbb9fa05d978643192fd016204fb27fa99bd82afed5c721b32'}


def close(a,b):
    if type(a)==dict:
        need(type(b)==dict and a.keys()==b.keys(),'keys')
        for k in a:
            close(a[k],b[k])
    elif type(a) in (float,int):
        need(type(b) in (float,int) and math.isfinite(a) and abs(a-b)<=2e-12,'number')
    elif type(a)==list:
        need(type(b)==list and len(a)==len(b),'list')
        for x,y in zip(a,b):
            close(x,y)
    else:
        need(a==b,'value')


def changed(centre,ref,variant):
    diffs = []
    for key in sorted(ref):
        close(ref[key],variant[key])
        for other,old in {**centre,**ref}.items():
            for j in range(4):
                first = ref[key][0][j]-old[0][j]
                second = variant[key][0][j]-variant.get(other,old)[0][j]
                a,b = [(v>0)-(v<0) for v in (first,second)]
                if a!=b:
                    diffs.append([key,other,j,a,b])
    return sorted(diffs)


def read_other(log):
    reader = Study(log)
    results = {}
    for n,h in LOCKS.items():
        d = ROOT/f'data/run/diap_c{n}_pair_independent_01'
        started = {}
        for line in reader.raw(d/'lifecycle.jsonl',h).splitlines():
            row = json.loads(line,object_pairs_hook=unique)
            need(row['status'] not in ('ERROR','INTERRUPTED'),'failed')
            if 'attempt_id' not in row:
                continue
            key,uid = row['name'],row['attempt_id']
            if row['status']=='START':
                need(key not in started and key not in results,'duplicate')
                started[key] = row
                continue
            path = f'id_{key.encode().hex()}_{uid}/manifest.json'
            need(row['status']=='SUCCESS' and row['manifest']==path,'manifest')
            start = started.pop(key)
            rec = json.loads(reader.raw(d/path,row['manifest_sha256']),object_pairs_hook=unique)
            for k in 'name strategy run_id attempt_id provenance_sha256'.split():
                need(rec[k]==row[k]==start[k],'crosslink')
            need(set(rec['views'])=={'primary'} and key.startswith(f'C{n}:S5-'),'scope')
            m = rec['views']['primary']['metrics']
            results[key] = [[m[x] for x in Y],m['R1'],m['R2']]
        need(not started,'open')
    return results


def main():
    out = D/'state/revision_neighbors_author_01'
    out.mkdir(exist_ok=False)
    with (out/'journal.jsonl').open('x') as stream:
        def log(status,**details):
            print(json.dumps(dict(status=status,**details)),file=stream,flush=True)
            os.fsync(stream.fileno())
        log('START',plan=sha((D/'kartochki/REVISION_NEIGHBORS.md').read_bytes()))
        try:
            need(sha((D/'state/revision_pareto_author_01/pareto.json').read_bytes())==
                '87945bc730d0af7b069766fc3915146242e0fcba6d562319fbb308adf5bdd589','pareto')
            p,_ = check()
            centre,ref = {'GOAL':[GOAL['S5']]},{}
            for key,(y,_,_,extra) in p['rows'].items():
                if key.startswith('C') and ':S5-' in key and int(key[1:4])>=104 and not key.startswith('C109'):
                    if key.count(':')==2:
                        ref[key] = [y]+extra
                    elif extra[0]['ekspoziciya_pct']>0:
                        centre[key] = [y]
            rows = read_other(log)
            need(len(ref)==4 and ref.keys()==rows.keys() and len(centre)==56,'coverage')
            result = dict(rows=rows,differences=changed(centre,ref,rows))
            target = out/'result.json'
            with target.open('x') as f:
                json.dump(result,f,sort_keys=True,allow_nan=False)
            log('SUCCESS',sha256=sha(target.read_bytes()))
        except BaseException as e:
            log('ERROR',kind=type(e).__name__)
            raise


if __name__=='__main__':
    main()
