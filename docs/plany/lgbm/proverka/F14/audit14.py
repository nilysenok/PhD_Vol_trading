"""Запуск скрипта проверки под аудит-хуком: каждый open() файла вне библиотек пишется в READS_F14.jsonl (скрипт, путь).
Использование: PYTHONPATH=. python3 docs/plany/lgbm/proverka/F14/audit14.py <скрипт.py> [аргументы]. Запретные подстроки пути — отказ до открытия."""
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "READS_F14.jsonl"
FORBIDDEN = ("fwd", "OTL", "PROTOKOL_OTLOZH", ".env")
script = Path(sys.argv[1]).resolve()
sys.argv = [str(script)] + sys.argv[2:]
sys.path.insert(0, str(HERE))
seen = set()


def hook(ev, args):
    if ev != "open" or not isinstance(args[0], (str, Path)):
        return
    p = str(args[0])
    if p == str(LOG) or not p.startswith("/Users/nilysenok/Developer/") or "/site-packages/" in p or p.endswith((".py", ".pyc", ".so")) or "/.git/" in p:
        return
    if any(k in Path(p).name or k in p for k in FORBIDDEN):
        raise PermissionError(f"запретный путь {p}")
    if (script.name, p) not in seen:
        seen.add((script.name, p))
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"script": script.name, "path": p}, ensure_ascii=False) + "\n")


sys.addaudithook(hook)
runpy.run_path(str(script), run_name="__main__")
