"""Расчёт и повторная проверка трёх независимых кругов с общим кэшем."""
import argparse
import importlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from .round_card import card_path
from .g005_outputs import ROOT,DATA


def guard(n,check):
    repo = ROOT.parents[2]
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=repo).strip()
    if repo.name!='PhD_Vol_trading_gl3v_gibrid' or git('branch','--show-current')!=b'gl3-v-gibrid':
        raise ValueError('Неверная копия или ветка')
    card = card_path(n)
    if git('show','HEAD:'+str(card.relative_to(repo)))!=card.read_bytes().strip():
        raise ValueError('Карточка не зафиксирована')
    if not check:
        for i in range(n,n+3):
            if (ROOT/f'krug_{i}/REZ.csv').exists() or any((DATA/f'krug_{i}').glob('*.parquet')):
                raise FileExistsError(i)


def batch(n,check):
    guard(n,check)
    module = importlib.import_module(f'.krug{n}_{n+2}',__package__)
    start = monotonic()
    module.warmup()
    print('cache',round(monotonic()-start,2),flush=True)

    def task(i):
        module.execute(i,check)
        for name in ('krug36_38_bench','krug45_50_comparison'):
            cmd = [sys.executable,'-m',__package__+'.'+name,str(i)]
            subprocess.run(cmd+(['--check'] if check else []),check=True)
        subprocess.run([sys.executable,str(ROOT/'proverka/krug36_38_bench_audit.py'),str(i)],check=True)
        print(i,round(monotonic()-start,2),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(task,range(n,n+3)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first',type=int)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    batch(args.first,args.check)
