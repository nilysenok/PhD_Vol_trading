"""Pure stdlib text/value proof; no renderer/model/market imports or calls."""
import ast,hashlib,json
from pathlib import Path
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
OLD=Path('/tmp/trend43_run/docs/plany/trend/CEL_KRUG43.md')
EXPECTED=Path('/tmp/trend43_render_diag/expected.md')
OUT=Path('/tmp/trend43_render_review')
PREFIX='Reference43 provenance: '
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prove(left,right):
    a,b=left.splitlines(keepends=True),right.splitlines(keepends=True)
    if len(a)!=len(b):raise ValueError('Document shape changed')
    changes=[]
    for i,(before,after) in enumerate(zip(a,b)):
        if before==after:continue
        if not (before.startswith(PREFIX) and after.startswith(PREFIX)):raise ValueError('Non-provenance text changed')
        x,y=ast.literal_eval(before[len(PREFIX):]),ast.literal_eval(after[len(PREFIX):])
        if not isinstance(x,dict) or x!=y:raise ValueError('Provenance values changed')
        changes.append({'line':i+1,'old_order':list(x),'new_order':list(y)})
    if len(changes)!=8:raise ValueError('Expected exactly8 provenance-only lines')
    rebuilt=a.copy()
    for c in changes:rebuilt[c['line']-1]=b[c['line']-1]
    if ''.join(rebuilt)!=right:raise ValueError('Other bytes differ')
    return changes


def main():
    protected=list((ROOT/'scripts/trend').glob('*.py'))+[ROOT/'docs/plany/trend/cel'/n for n in ('reestr.csv','vol_krug43.json','selection43.csv','control43.json')]
    before={str(p):sha(p) for p in protected}
    old,new=OLD.read_text(),EXPECTED.read_text()
    assert sha(OLD)=='83a24633fa2b4c73db57b9c8ed433e18d04a4e9f675bd8a7592bd024daae29e7'
    assert sha(EXPECTED)=='1ca1ecc1e011651f3541d287c9289887a67d6723f082fb312c4ca4f3437502df'
    changes=prove(old,new);negative=[]
    mutated=new.splitlines(keepends=True);i=changes[0]['line']-1
    value=ast.literal_eval(mutated[i][len(PREFIX):]);value['cash_policy']='FORGED_CHANGED_VALUE'
    mutated[i]=PREFIX+str(value)+'\n'
    for label,bad in [('provenance_value',''.join(mutated)),('nonprovenance',new.replace('# CEL_KRUG43','# FORGED_KRUG43',1))]:
        try:prove(old,bad)
        except ValueError as exc:negative.append({'mutation':label,'caught':True,'reason':str(exc)})
        else:raise AssertionError('Mutation escaped: '+label)
    assert all(sha(p)==digest for p,digest in before.items())
    cmd=(ROOT/'scripts/trend/cel_cmd43.py').read_text();doc=(ROOT/'scripts/trend/cel_doc43.py').read_text()
    assert 'DOC43.DOC43.write_text(DOC43.build(df)' in cmd
    assert 'stats=json.loads(VOL43.read_text()) if stats is None else stats' in doc
    result={'verdict':'REPORT_ONLY_CORRECTION_SUFFICIENT','changed_lines':len(changes),'changes':changes,'dict_values_exact':True,'all_other_bytes_exact':True,
            'negative_mutations':negative,'old_report_sha256':sha(OLD),'correct_saved_rebuild_sha256':sha(EXPECTED),
            'root_source_and_numerical_inputs_unchanged':True,'protected_count':len(before),'models_executed':0,'raw_market_reads':0,'gate_reads':0,
            'cause':'isolated runtime passes native stats with insertion-order dict; saved vol sorts keys; official cmd_run43/check both build from saved inputs'}
    (OUT/'semantic_proof.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
