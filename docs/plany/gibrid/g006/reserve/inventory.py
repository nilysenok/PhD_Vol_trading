"""R0. No imports from forecasting modules, no forecast panel reads."""
import argparse
import ast
import csv
import hashlib
import io
import subprocess
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1]
ROOT = DOC.parents[2]
SRC = ROOT / 'models_v2/gl3v/gibrid'
AUD = DOC / 'proverka'
FIX = {407:'K410R_krug407',421:'K424R_krug421',439:'K442R_krug439',
       453:'K456R_krug453',499:'K502R_503R',500:'K502R_503R'}


@lru_cache(None)
def fingerprint(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(None)
def metadata(name):
    file = SRC / (name+'.py')
    tree = ast.parse(file.read_text())
    imports = sorted({n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)
                      and n.level==1 and n.module and (SRC/(n.module+'.py')).exists()})
    return file,imports


@lru_cache(None)
def source_route(module,symbol='source'):
    tree = ast.parse(metadata(module)[0].read_text())
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name==symbol:
            if 'H152_P22_' not in ast.get_source_segment(metadata(module)[0].read_text(),node):
                raise ValueError(module)
            return module+'.'+symbol
        if isinstance(node,ast.ImportFrom) and node.level==1:
            for alias in node.names:
                if (alias.asname or alias.name)==symbol:
                    return module+'>'+source_route(node.module,alias.name)
    raise ValueError((module,symbol))


def route(g,name):
    if g==150:
        return 'krug150_152.inputs'
    if g==153:
        return 'krug153_155>krug150_152.inputs+estimates152'
    if g==177:
        return name+'>'+source_route('krug174_176')
    if g==465:
        return name+'>'+source_route('krug462_464')
    return source_route(name)


def verdict(n,g):
    suffix = {439:'439_K442R',453:'453_K456R',438:'438_440_INITIAL',440:'438_440_INITIAL'}
    for stem in (suffix.get(n,str(n)),f'{g}_{g+2}'):
        v = AUD/f'VERDIKT_{stem}.md'
        if v.exists():
            return v
    raise FileNotFoundError(n)


def documents():
    rows = pd.read_csv(DOC/'review_500/arch/long.csv',usecols=['n','pravilo'])
    rows = rows.drop_duplicates().sort_values(['n','pravilo'])
    if rows.groupby('n').size().to_dict()!={n:3 for n in range(150,501)} or not rows.pravilo.is_unique:
        raise ValueError('roster')
    for n,key in rows.itertuples(index=False,name=None):
        g = n-n%3
        name = f'krug{g}_{g+2}'
        file,imports = metadata(name)
        card = DOC/f'kartochki/K{g+3}_{g+5}_krugi{g}_{g+2}.md'
        v = verdict(n,g)
        amended = DOC/f'kartochki/{FIX[n]}.md' if n in FIX else None
        row = dict(n=n,pravilo=key,family=name,imports='|'.join(imports),
                   loader_path=route(g,name),entry='inputs150' if n<156 else 'panel152',
                   status='research_replay',early_oos='unverified',ensemble='closed')
        for field,path in [('module',file),('card',card),('amendment',amended),('verdict_link',v)]:
            row[field] = path.relative_to(ROOT).as_posix() if path else ''
            row[field+'_sha256'] = fingerprint(path) if path else ''
        yield row


def build(check):
    if ROOT.name!='PhD_Vol_trading_gl3v_gibrid':
        raise ValueError(ROOT)
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT).strip()
    if git('branch','--show-current')!=b'gl3-v-gibrid':
        raise ValueError('branch')
    if git('show','6c3c76212:docs/plany/gibrid/g006/reserve/R0.md')!=(HERE/'R0.md').read_bytes().strip():
        raise ValueError('R0')
    records = list(documents())
    out = io.StringIO()
    w = csv.DictWriter(out,fieldnames=records[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    f = HERE/'inventory.csv'
    if check:
        if f.read_text()!=out.getvalue():
            raise ValueError('R0 mismatch')
    else:
        with f.open('x') as stream:
            stream.write(out.getvalue())
    print('R0',len(records),'metadata only')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    build(parser.parse_args().check)
