"""Static passport check: text/AST/authorization only, no project imports."""
from pathlib import Path
from hashlib import sha256
import ast
import json
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]


def main():
    lock=json.loads((HERE/'SOURCE_LOCK.json').read_text())
    for item in lock:
        path=REPO/item['path']
        assert path.suffix in ('.md','.py','.json')
        assert item['path'].startswith(('docs/plany/gibrid/','models_v2/gl3v/gibrid/'))
        assert sha256(path.read_bytes()).hexdigest()==item['sha256'],item['path']
    route=json.loads((HERE/'ROUTE.json').read_text())
    assert route['candidate'] is None
    assert route['model_metrics_opened']==0 and route['closed_panels_read']==[]
    assert route['hybrid_compatibility']['status']=='PENDING'
    assert route['hybrid_compatibility']['final_read_allowed'] is False
    assert route['locks']['R22_NUM_S_E']=='R22_ONLY_NOT_GLOBAL'
    assert route['locks']['final_full_T2019']=='CONDITIONAL_G006_QUALIFIED_PROCEDURE'
    auth=json.loads((REPO/'docs/plany/gibrid/g006/reserve/R22_NUM_HISTORY_AUTH.json').read_text())
    assert auth['scope']=='R22_NUM_S' and auth['history_allowed'] and not auth['E_allowed']
    def parsed(name):
        return ast.parse((REPO/f'models_v2/gl3v/gibrid/{name}.py').read_text())
    compact=parsed('compact588')
    keys=next(ast.literal_eval(a.value) for a in compact.body if isinstance(a,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='KEYS' for t in a.targets))
    assert set(keys)=={'P5','P22','P63'}
    for name,needed in [('g005_outputs',{'run'}),('round_batch',{'guard','batch'}),
                        ('znach',{'lag_nw','dm','holm','s_holm'}),
                        ('g006_dm',{'starts','bootstrap','daily','analyze'}),
                        ('paket_g005',{'build','adjusted'}),('paket_h37_core',{'metrics','pairwise'})]:
        functions={f.name for f in parsed(name).body if isinstance(f,ast.FunctionDef)}
        assert needed<=functions,(name,needed-functions)
    boot=next(f for f in parsed('g006_dm').body if isinstance(f,ast.FunctionDef) and f.name=='bootstrap')
    assert [ast.literal_eval(d) for d in boot.args.defaults]==[22,9999]
    result=dict(passed=True,scope='STATIC_PASSPORT_ONLY',sources=len(lock),
                project_modules_executed=False,panels_read=0,metrics_computed=0,
                candidate='NONE_QUALIFIED',new_absolute='HYBRID_COMPATIBILITY_PENDING',
                native_H152='EARLY_TARGET_ANCHOR_BLOCKER',R22_E='ONLY_R22_LOCK')
    data=json.dumps(result,indent=2,sort_keys=True)+'\n'
    path=HERE/'validation.json'
    if '--check' in sys.argv:assert path.read_text()==data
    else:path.write_text(data)
    print('PASS static passport; no model qualification or final panel opening')


if __name__=='__main__':main()
