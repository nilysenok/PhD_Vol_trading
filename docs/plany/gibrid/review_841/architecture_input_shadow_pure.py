"""No-IO regression for imported allowlist shadowing in the actual caller."""
import ast
import symtable
from pathlib import Path


def check():
    path=Path(__file__).with_name('architecture_input_verify.py')
    source=path.read_text();tree=ast.parse(source)
    symbols=next(x for x in symtable.symtable(source,str(path),'exec').get_children() if x.get_name()=='run')
    assert symbols.lookup('fields').is_global() and not symbols.lookup('fields').is_local()
    run=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run')
    # Execute the actual header assertion and actual flattening statements on invented arrays only.
    assertion=next(x for x in ast.walk(run) if isinstance(x,ast.Assert) and 'archive.files' in ast.unparse(x.test))
    flatten=next(x for x in ast.walk(run) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='spec_fields' for t in x.targets))
    from .architecture_input_guard import fields
    class Archive:
        files=['h','geometry_D']
    env={'archive':Archive(),'fields':fields,'name':'geometry','value':{'D':4}}
    code=ast.Module(body=[assertion,flatten],type_ignores=[])
    exec(compile(ast.fix_missing_locations(code),str(path),'exec'),env)
    assert env['spec_fields']=={'geometry_D':4} and env['fields'] is fields
    env['archive'].files=['Y']
    try:exec(compile(ast.fix_missing_locations(ast.Module(body=[assertion],type_ignores=[])),str(path),'exec'),env)
    except AssertionError:pass
    else:raise AssertionError('Response payload accepted')
    print('PASS imported allowlist global / actual header+flatten AST / forbidden response STOP; IO0')


if __name__=='__main__':check()
