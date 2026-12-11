"""Isolated actual harness fragments only; never import strategy/data loaders."""
import ast,copy,hashlib,json,sys,os
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest
SOURCE=Path(os.environ.get('HARNESS44_SOURCE','/tmp/trend44_admit/proverka44.py'))


def tree():return ast.parse(SOURCE.read_text())
def fn(name):return next(n for n in tree().body if isinstance(n,ast.FunctionDef) and n.name==name)
def compile_nodes(nodes,env):
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(SOURCE),'exec'),env)
    return env


def writer(env):
    found=[n for n in tree().body if isinstance(n,ast.FunctionDef) and n.name=='_write_result']
    if found:return compile_nodes(found,env)['_write_result']
    # Exact old final-write expression; no surrounding model execution/import.
    n=next(n for n in fn('run').body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
           and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='write_text')
    def old(output,result):compile_nodes([n],dict(env,output=output,result=result))
    return old


def test_output_ROOT_rejected_before_any_write():
    calls=[]
    class FakePath(type(Path())):
        def write_text(self,*a,**kw):calls.append(str(self))
        def open(self,*a,**kw):calls.append(str(self));raise AssertionError('unsafe output open')
    write=writer({'Path':FakePath,'json':json})
    try:write('/Users/guard-probe/should-not-write.json',{'fake':True})
    except ValueError:pass
    assert calls==[], 'unsafe output reached writer: '+str(calls)


def test_output_existing_TMP_never_overwritten(tmp_path):
    p=tmp_path/'result.json';p.write_text('known-marker\n')
    with pytest.raises(FileExistsError):writer({'Path':Path,'json':json})(str(p),{'fake':True})
    assert p.read_text()=='known-marker\n'


def test_bytecode_disabled_before_ROOT_import():
    prefix=[]
    for n in fn('load_data').body:
        if isinstance(n,(ast.Import,ast.ImportFrom)):break
        prefix.append(n)
    fake=SimpleNamespace(path=[],dont_write_bytecode=False)
    compile_nodes(prefix,{'sys':fake,'ROOT':Path('/tmp/fake-root')})
    assert fake.dont_write_bytecode is True


def test_NaT_upper_rejected_before_reader():
    nested=next(n for n in ast.walk(fn('load_data')) if isinstance(n,ast.FunctionDef) and n.name=='bounded')
    calls=[]
    def reader(*a,**kw):calls.append(True);raise ValueError('fake reader was reached')
    p=Path('/tmp/fake-bounded.parquet').resolve()
    env={'Path':Path,'pd':pd,'allowed':{str(p)},'reader':reader,'expected':{},'READS':[],'hashlib':hashlib}
    bounded=compile_nodes([nested],env)['bounded']
    with pytest.raises(ValueError):bounded(p,filters=[('date','<',pd.NaT)])
    assert calls==[], 'NaT upper reached reader before validation'


def book_target(env):
    found=[n for n in tree().body if isinstance(n,ast.FunctionDef) and n.name=='_book_provenance']
    if found:return compile_nodes(found,env)['_book_provenance']
    old=[n for n in ast.walk(fn('load_data')) if isinstance(n,ast.Assign)
         and any(isinstance(t,ast.Name) and t.id in ('svod','events') for t in n.targets)]
    def fragment(DIV,raw,accepted):
        scope=compile_nodes(old,dict(env,DIV=DIV,raw=raw,accepted=accepted))
        return scope['svod'],scope['events'],{}
    return fragment


@pytest.mark.parametrize('bad',['acceptedstat','duringread','cashdigest'])
def test_cashbook_provenance_refuses_changed_inputs(bad):
    root=Path('/tmp/fake-root');book=Path('/tmp/fake-book.csv');corp=root/'data/corporate_actions.csv'
    state={'changed':False};same={'size':1,'mtime_ns':1,'ctime_ns':1,'inode':1,'device':1}
    rows=[{'known':1}];want=pd.DataFrame({'record':pd.to_datetime(['2015-01-05']),'dps':[1.]})
    accepted={'input_stat_before':{str(book):same.copy(),str(corp):same.copy()},
              'bounded_dividend_book_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()}
    if bad=='cashdigest':accepted['bounded_dividend_book_sha256']='0'*64
    if bad=='acceptedstat':accepted['input_stat_before'][str(book)]['size']=2
    def stat(path):return dict(same,size=2 if state['changed'] else 1)
    def read(mode):
        if bad=='duringread':state['changed']=True
        return want.copy()
    div=SimpleNamespace(SVOD=book,read_svod=read,events_by_ticker=lambda *a:{})
    env={'Path':Path,'ROOT':root,'pd':pd,'hashlib':hashlib,'json':json,
         'source_stat':stat,'bounded_book_rows':lambda DIV:(want.copy(),rows)}
    with pytest.raises((ValueError,RuntimeError)):
        book_target(env)(div,SimpleNamespace(cal={'D':[]}),accepted)
