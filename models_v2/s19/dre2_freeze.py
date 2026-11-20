"""Заморозка раунда DRe (`SPEC_E2_E4.md` разд. 2.5 п. 3, `VYPUSK_KARTA.md` разд. 4, `VERIFY_E.md` п. 4). CLI: `--plan` (только чтение), `--write PATH`.
Статус: DEVELOPMENT. Пишет формат, который читает `dre2_run.load_freeze`: {"v": "dre-freeze-r3", "files", "artifacts", "packages", "sha_code"}.
`files` = AST-замыкание импортов (в т. ч. внутри функций, `import_module`, литералы путей `*.py`) от всех `models_v2/s19/*.py` и `scripts/fwd/otkrytie_raschet.py`
+ все `.py` проекта, открытые/загруженные при `python3 -m models_v2.s19.dre2_run --check-arx` (дочерний процесс, `sys.addaudithook` + `sys.modules`).
`artifacts` = не-`.py` файлы проекта, открытые на чтение при том же прогоне, + перечень карты разд. 4 (второй блок). Пути — от корня проекта.
Не входят: `data/fwd2/` (цены новых дней, растут), `data/dre_fwd/`, сам `FREEZE_r3.json`, всё, что прогон открыл на запись. Версии: python, numpy, pandas, scipy, torch, xgboost, lightgbm
как в `FREEZE_v2.json` (их сверяют `load_freeze` и `dre2_nodes`); pyarrow и sklearn — справочно в `packages_extra` (в `packages` их нельзя: `load_freeze` отказывает по ключу, которого нет в `PACKAGES`).
Запуск: python3 -W ignore -m models_v2.s19.dre2_freeze --plan | --write PATH   (`--write` не перезаписывает; боевой путь — `DRE/FREEZE_r3.json`, пишет координатор).
"""
from __future__ import annotations

import argparse
import ast
import glob
import importlib.metadata as im
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from models_v2.s19 import dre2_io as IO

ROOT = IO.ROOT
DRE_DIR = ROOT / "docs/otchety/harj_struct/DRE"
KARTA = DRE_DIR / "VYPUSK_KARTA.md"
OTK = "scripts/fwd/otkrytie_raschet.py"
REF_DEFAULT = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ver/closure_mine.txt"
PKGS = ("numpy", "pandas", "scipy", "torch", "xgboost", "lightgbm")
EXTRA = {"pyarrow": "pyarrow", "sklearn": "scikit-learn"}
SKIP_DIRS = {"__pycache__", ".git", "env", ".venv", "venv", "site-packages"}
EXCL = ("data/fwd2/", "data/dre_fwd/", "docs/otchety/harj_struct/DRE/FREEZE_r3.json")
NEED_ART = ["data/regen/harj_hybrid_v7/stageA/tcn_w5_%d_s%d.npz" % (y, s) for y in range(2018, 2026) for s in range(5)] + [
    "data/regen/v2_sber_h1_deep_v1/b2/accepted.json", "data/regen/xgb_lgbm_full_v1/lightgbm/B/feat_registry.json", "docs/otchety/xgb_lgbm_full_v1/xgboost/X2_DECISION.json"]


def _rel(p) -> str:
    """Путь от корня проекта или None (вне проекта, кэш, окружение)."""
    try:
        r = Path(os.path.abspath(os.fsdecode(p))).relative_to(ROOT)
    except (ValueError, TypeError):
        return None
    if SKIP_DIRS & set(r.parts) or r.suffix in (".pyc", ".so", ".dylib"):
        return None
    return r.as_posix()


def _mod_files(name: str) -> list:
    parts, out = name.split("."), []
    for i in range(1, len(parts) + 1):
        b = ROOT.joinpath(*parts[:i])
        if (b / "__init__.py").is_file():
            out.append(b / "__init__.py")
        if i == len(parts) and b.with_suffix(".py").is_file():
            out.append(b.with_suffix(".py"))
    return out


def _imports(path: Path) -> tuple:
    """-> (имена модулей, файлы-литералы). Все import (в т. ч. в функциях), относительные, `import_module('lit')`, строки-пути `*.py` внутри проекта."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    pkg, mods, files = path.parent.relative_to(ROOT).parts, set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            base = ".".join(list(pkg[:len(pkg) - (n.level - 1)] if n.level else ()) + ([n.module] if n.module else []))
            if base:
                mods.add(base)
                mods.update(base + "." + a.name for a in n.names)
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == "import_module" and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
            mods.add(n.args[0].value)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.endswith(".py") and (ROOT / n.value).is_file():
            files.add(ROOT / n.value)
    return mods, files


def static_closure(roots) -> set:
    seen, todo = set(), [Path(r) for r in roots]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        mods, lit = _imports(f)
        todo += [m for name in mods for m in _mod_files(name)] + list(lit)
    return {_rel(f) for f in seen}


def trace_child(out: str) -> int:
    """Дочерний процесс: audit hook на open/import, затем `dre2_run --check-arx` (журнал времени — во временный каталог)."""
    ev = []
    sys.addaudithook(lambda e, a: ev.append((e, a[0], a[1], a[2])) if e == "open" else None)    # модули, загруженные из .pyc без открытия .py, — ниже через sys.modules
    from models_v2.s19 import dre2_run as R
    rc = R.main(["--check-arx", "--runlog", str(Path(tempfile.mkdtemp()) / "run_log.jsonl")])
    read, wrote = set(), set()
    for e, p, mode, flags in ev:
        if not isinstance(p, (str, bytes, os.PathLike)):
            continue
        w = any(c in mode for c in "wax+") if isinstance(mode, str) else bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
        (wrote if w else read).add(os.path.abspath(os.fsdecode(p)))
    read |= {m.__file__ for m in list(sys.modules.values()) if str(getattr(m, "__file__", None) or "").endswith(".py") and os.path.isabs(m.__file__)}    # у torch.{_classes,_ops} __file__ относительный — не файл проекта
    Path(out).write_text(json.dumps({"rc": rc, "read": sorted(read), "write": sorted(wrote)}), encoding="utf-8")
    return 0


def run_trace() -> dict:
    t0, tmp = time.time(), Path(tempfile.mkdtemp()) / "trace.json"
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s19.dre2_freeze", "--_trace", str(tmp)], cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    if r.returncode or not tmp.exists():
        raise IO.Refusal("прогон --check-arx под audit hook не завершился: rc %s\n%s" % (r.returncode, (r.stdout + r.stderr)[-1500:]))
    tr = json.loads(tmp.read_text(encoding="utf-8"))
    if tr["rc"]:
        raise IO.Refusal("--check-arx вернул rc %s (FAIL) — состав неполон, заморозка отказана\n%s" % (tr["rc"], r.stdout[-1500:]))
    tr["seconds"], tr["stdout"] = round(time.time() - t0, 1), r.stdout
    return tr


def karta() -> tuple:
    """-> (замыкание карты разд. 4, артефакты карты): первый и второй блоки ``` со строками «sha путь»."""
    lines = KARTA.read_text(encoding="utf-8").split("\n")
    s = next(i for i, l in enumerate(lines) if l.startswith("## 4."))
    e = next(i for i, l in enumerate(lines) if l.startswith("## 5."))
    blocks, inb = [], False
    for l in lines[s:e]:
        if l.startswith("```"):
            inb = not inb
            blocks += [[]] if inb else []
        elif inb and (m := re.match(r"^[0-9a-f]{64} (\S+)$", l)):
            blocks[-1].append(m.group(1))
    if len(blocks) < 2 or not blocks[0] or not blocks[1]:
        raise IO.Refusal("карта разд. 4: не найдены блоки замыкания и артефактов")
    return set(blocks[0]), set(blocks[1])


def packages() -> dict:
    return {"python": platform.python_version(), **{n: im.version(n) for n in PKGS}}


def packages_extra() -> dict:
    out = {}
    for n, dist in EXTRA.items():
        try:
            out[n] = im.version(dist)
        except im.PackageNotFoundError:
            out[n] = None
    return out


def selfcheck(files: set, arts: set, kc: set, ka: set, ref=None, need=NEED_ART) -> list:
    """Расхождения: files ⊇ замыкание карты и closure_mine; artifacts ⊇ артефакты карты и недостающие из VERIFY_E; всё перечисленное лежит на диске."""
    bad = []
    for name, want, have in (("замыкание карты", kc, files), ("closure_mine проверяющего", ref, files), ("артефакты карты", ka, arts), ("артефакты VERIFY_E", set(need), arts)):
        if want is not None and want - have:
            bad.append("%s ⊄ заморозки: %d, например %s" % (name, len(want - have), sorted(want - have)[:5]))
    gone = sorted(p for p in files | arts if not (ROOT / p).is_file())
    return bad + (["нет на диске: %s" % gone[:5]] if gone else [])


def build(trace=None, ref_path=REF_DEFAULT) -> dict:
    """Состав заморозки; отказ (Refusal) при расхождении самопроверки. Ничего не пишет."""
    s19 = {_rel(p) for p in glob.glob(str(ROOT / "models_v2/s19/*.py"))}
    tr = trace or run_trace()
    reads = {r for r in map(_rel, tr["read"]) if r}
    written = {r for r in map(_rel, tr["write"]) if r}
    excl = sorted(r for r in reads if r.startswith(EXCL))
    ok = lambda r: r not in written and not r.startswith(EXCL)
    kc, ka = karta()
    files = static_closure([ROOT / p for p in s19 | {OTK}]) | s19 | {OTK} | {r for r in reads if r.endswith(".py") and ok(r)}
    arts = {r for r in reads if not r.endswith(".py") and ok(r)}
    ref = {l.split()[-1] for l in Path(ref_path).read_text(encoding="utf-8").splitlines() if l.strip()} if ref_path and Path(ref_path).is_file() else None
    bad = selfcheck(files, arts | ka, kc, ka, ref)
    if bad:
        raise IO.Refusal("самопроверка состава: " + "; ".join(bad))
    arts |= ka
    return {"files": sorted(files), "artifacts": sorted(arts), "excluded": excl, "seconds": tr.get("seconds"), "karta": (len(kc), len(ka)), "ref": None if ref is None else len(ref)}


def document(b: dict) -> dict:
    from models_v2.s19.dre2_run import closure_sha
    files = {p: IO.sha_file(ROOT / p) for p in b["files"]}
    return {"v": "dre-freeze-r3", "files": files, "artifacts": {p: IO.sha_file(ROOT / p) for p in b["artifacts"]},
            "packages": packages(), "packages_extra": packages_extra(), "sha_code": closure_sha(files)}


def write_once(path, doc: dict) -> str:
    """Атомарно; существующий файл не перезаписывается (жёсткая ссылка падает, если путь занят)."""
    p = Path(path)
    if p.exists():
        raise IO.Refusal("заморозка уже записана, перезапись запрещена: %s" % p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(".%s.%d.tmp" % (p.name, os.getpid()))
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.link(tmp, p)
    except FileExistsError:
        raise IO.Refusal("заморозка уже записана, перезапись запрещена: %s" % p) from None
    finally:
        tmp.unlink()
    return IO.sha_file(p)


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="dre2_freeze", description=__doc__.splitlines()[0])
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--write", metavar="PATH")
    ap.add_argument("--ref", default=REF_DEFAULT, help="closure_mine.txt проверяющего (пропуск, если файла нет)")
    ap.add_argument("--_trace", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a._trace:
        return trace_child(a._trace)
    if not (a.plan or a.write):
        print(__doc__)
        return 2
    if a.write and Path(a.write).exists():
        raise IO.Refusal("заморозка уже записана, перезапись запрещена: %s" % a.write)
    b = build(ref_path=a.ref)
    doc = document(b)
    print("files: %d, artifacts: %d, sha_code: %s; карта: замыкание %d, артефакты %d; closure_mine: %s; прогон --check-arx: %s с; исключено (растёт/выходы): %s" % (
        len(b["files"]), len(b["artifacts"]), doc["sha_code"], b["karta"][0], b["karta"][1], b["ref"], b["seconds"], b["excluded"]))
    print("packages:", doc["packages"], "extra:", doc["packages_extra"])
    if a.plan:
        for grp in ("files", "artifacts"):
            print("[%s]" % grp)
            print("\n".join("%s  %s" % (s, p) for p, s in doc[grp].items()))
        print("самопроверка: ok")
    else:
        print("записано:", a.write, "sha", write_once(a.write, doc))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
