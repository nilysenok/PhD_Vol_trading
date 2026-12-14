"""Only compare two independently published opportunity lists."""
import json
from retro_books import HERE,check,sha,read


def source(role):
    path = HERE.parent/f'state/support129_{role}.json'
    journal = path.with_suffix('.jsonl')
    if role=='check':
        folders = [p for p in path.parent.glob('support129_check*') if p.is_dir()]
        check(len(folders)==1,'unique publication')
        path = folders[0]/'result.json'
        journal = folders[0]/'journal.jsonl'
    log = list(map(json.loads,journal.read_text().splitlines()))
    check([x['status'] for x in log]==['START','SUCCESS'],'journal')
    check(log[-1]['result_sha256' if role=='check' else 'sha256']==sha(path),'hash')
    return read(path)['groups']


def report(a,b):
    check(a==b and set(a)==set('A_PLUS A_MINUS B_YES B_NO B_EDGE C_YES C_NO'.split()),'support identity')
    result = {}
    for k,values in a.items():
        check(values==sorted(values) and len(values)==len(set(map(tuple,values))),'unique cases')
        result[k] = []
        for part in (True,False):
            rows = [(t,d) for t,d in values if (d<'2019-01-01')==part]
            result[k].append([len(rows),len({d for _,d in rows}),len({t for t,_ in rows})])
    return result


if __name__=='__main__':
    print(report(source('author'),source('check')))
