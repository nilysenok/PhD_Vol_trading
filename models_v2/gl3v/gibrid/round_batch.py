"""Расчёт и повторная проверка трёх независимых кругов с общим кэшем."""
import argparse
import importlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from .round_card import card_path
from .g005_outputs import ROOT,DATA


def guard(n,check,only=None):
    repo = ROOT.parents[2]
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=repo).strip()
    if repo.name!='PhD_Vol_trading_gl3v_gibrid' or git('branch','--show-current')!=b'gl3-v-gibrid':
        raise ValueError('Неверная копия или ветка')
    card = card_path(n)
    if git('show','HEAD:'+str(card.relative_to(repo)))!=card.read_bytes().strip():
        raise ValueError('Карточка не зафиксирована')
    if only is not None and only not in range(n,n+3):
        raise ValueError('Круг вне карточки')
    if n>=501:
        if only is None:
            raise ValueError('Один круг')
        rule = ROOT/f'kartochki/K{only+3}_krug{only}.md'
        if not rule.read_bytes().strip() or git('show','HEAD:'+str(rule.relative_to(repo)))!=rule.read_bytes().strip():
            raise ValueError('Индивидуальная карточка')
    if only is not None and only>=511:
        from .g006_guard import verify
        verify(rule,only)
    if n>=312 and not check:
        if only is None:
            raise ValueError('Нужен последовательный запуск')
        f = ROOT/f'deep_{only-1}/ANALIZ.md'
        if not f.is_file() or not f.read_bytes().strip() or git('show','HEAD:'+str(f.relative_to(repo)))!=f.read_bytes().strip():
            raise ValueError('Закрепить анализ предыдущего круга')
    if not check and only is not None and only>=588:
        from . import compact588
        compact588.guard(only,False)
    elif not check:
        for i in ([only] if only is not None else range(n,n+3)):
            if i>=519 and any((DATA/f'krug_{i}').glob('*')):
                raise FileExistsError(i)
            if (ROOT/f'krug_{i}/REZ.csv').exists() or any((DATA/f'krug_{i}').glob('*.parquet')):
                raise FileExistsError(i)


def batch(n,check,only=None):
    guard(n,check,only)
    # Early validation also uses guard(..., True) before any evaluated panels exist.
    if check and only is not None and only>=588:
        from . import compact588
        compact588.guard(only,True)
    module = importlib.import_module(f'.krug{n}_{n+2}',__package__)
    start = monotonic()
    if n>=366:
        # Любой ненулевой код прекращает запуск до чтения оценочных прогнозов.
        module.preflight()
    if only is not None and only>=519:
        files = ['tests/gl3v_gibrid/test_compact519.py']
        if only>=588:
            files.append('tests/gl3v_gibrid/test_compact588.py')
        subprocess.run([sys.executable,'-m','pytest','-q',*files],check=True)
    module.warmup()
    print('cache',round(monotonic()-start,2),flush=True)

    def task(i):
        module.execute(i,check)
        for name in ('krug36_38_bench','krug45_50_comparison'):
            cmd = [sys.executable,'-m',__package__+'.'+name,str(i)]
            subprocess.run(cmd+(['--check'] if check else []),check=True)
        subprocess.run([sys.executable,str(ROOT/'proverka/krug36_38_bench_audit.py'),str(i)],check=True)
        print(i,round(monotonic()-start,2),flush=True)
    if only is not None:
        return task(only)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(task,range(n,n+3)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first',type=int)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--only',type=int)
    args = parser.parse_args()
    batch(args.first,args.check,args.only)
