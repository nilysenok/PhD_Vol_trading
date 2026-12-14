"""Independent coordinate audit on previously verified projections only."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PLAN = '04940a790f5e8d2246b4010b8a72ca6013a284021d6c95b5018e9e55121c37c8'
FIELDS = ('sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct')
TARGET = {'S5':(1.28,1.8,-1.9,57.8),'S6':(2.06,3.7,-4.7,61.4)}


def need(test,label):
    if not test:
        raise ValueError(label)


def finite(v):
    need(type(v) in (float,int) and math.isfinite(v),'numeric domain')
    return float(v)


def validate(family,m):
    published = finite(m['mera'])
    need(published>=0,'negative measure')
    if 'prosadka_pct' in m:
        need(finite(m['prosadka_pct'])<=0,'positive DD')
    if all(k in m and m[k] is not None for k in FIELDS):
        ys = [finite(m[k]) for k in FIELDS]
        components = [max(0.,(goal-y)/abs(goal)) for goal,y in zip(TARGET[family],ys)]
        need(abs(published-max(components))<=2e-12,'measure value')
        return published,ys,components
    return published,None,None


def examine(family,row):
    metrics,ctrl,margins,passed = row[3][:4]
    c,_,_ = validate(family,ctrl)
    value,y,g = validate(family,metrics)
    need(y is not None and [finite(v) for v in row[0]]==y,'coordinates')
    ok = passed['measure']
    need(type(ok) is bool and type(passed['without_best5']) is bool,'predicate')
    margin = finite(margins['measure'])
    need(abs(margin-(c-value))<=2e-12,'margin')
    need(all(ok is result for result in (
        value<=c,max(g)<=c,all(a<=c for a in g),margin>=0)),'decision')
    active = ''.join('1' if x==max(g) and x>0 else '0' for x in g)
    over = ''.join('1' if x>c else '0' for x in g)
    excess = [max(0.,x-c) for x in g]
    return [g,c,active,over,excess],not ok and not passed['without_best5']


def statistics(items):
    def frequency(field):
        return [sum(item[field][j]=='1' for item in items) for j in range(4)]
    return dict(n=len(items),active=frequency(2),over=frequency(3),
                masks=dict(Counter(item[3] for item in items)))


def evaluate(p,hypotheses):
    result,groups = {},{}
    for family,count in [('S5',55),('S6',54)]:
        members,joint = [],[]
        for key in sorted(hypotheses['centres']):
            name = re.fullmatch(r'C([0-9]{3}):(S[56])-[123]',key)
            need(name is not None,'ID')
            if name[2]!=family or int(name[1])<104 or name[1]=='109':
                continue
            need(int(name[1])<=128,'period')
            row = p['rows'][key]
            exp = finite(row[3][0]['ekspoziciya_pct'])
            need(exp>=0,'exposure')
            if exp==0:
                continue
            try:
                item,both = examine(family,row)
            except ValueError as e:
                raise ValueError(key+' '+str(e)) from None
            result[key] = item
            members.append(item)
            if both:
                joint.append(item)
        need(len(members)==count,'coverage '+family)
        groups[family+'/all'] = statistics(members)
        groups[family+'/both'] = statistics(joint)
    return dict(rows=result,groups=groups)


def digest(path):
    need(path.is_file() and not path.is_symlink(),'file')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync(path):
    fd = os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(stream,obj):
    data = json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()+b'\n'
    stream.write(data)
    stream.flush()
    os.fsync(stream.fileno())
    return hashlib.sha256(data).hexdigest()


def run(output,loader,hashes):
    need(output.parent.resolve(strict=True)==output.parent,'path')
    output.mkdir(exist_ok=False)
    sync(output.parent)
    with (output/'journal.jsonl').open('xb') as log:
        write(log,dict(status='START',**hashes))
        sync(output)
        try:
            p,h = loader()
            refs = {}
            for scope in ('map','pareto'):
                for side in ('author','check'):
                    name = f'revision_{scope}_{side}_01'
                    journal = output.parent/name/'journal.jsonl'
                    need(not journal.is_symlink() and not journal.parent.is_symlink(),'journal path')
                    record = json.loads(journal.read_text().splitlines()[-1])
                    need(record['status']=='SUCCESS' and re.fullmatch('[a-f0-9]{64}',record['sha256']),'input')
                    refs[name] = record['sha256']
            obj = evaluate(p,h)
            dest = output/'result.json'
            with dest.open('xb') as f:
                sha = write(f,obj)
            sync(output)
            need(sha==digest(dest),'output digest')
        except BaseException as e:
            status = 'INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR'
            write(log,dict(status=status,error=type(e).__name__,**hashes))
            raise
        write(log,dict(status='SUCCESS',sha256=sha,inputs=refs,**hashes))
        return sha


def main():
    need(len(sys.argv)==1,'no arguments')
    plan = digest(ROOT/'kartochki/REVISION_MEASURE.md')
    need(plan==PLAN,'contract hash')
    from revision_joint_verify import check
    sha = run(ROOT/'state/revision_measure_check_01',check,
              dict(code_sha256=digest(Path(__file__)),protocol_sha256=plan))
    print('SUCCESS',sha)


if __name__=='__main__':
    main()
