"""W1-GUARD (Ж-274 п. 5; роль I): изоляция волны.
`--snapshot [--file F]` — sha256 охраняемых общих файлов (архивные ряды K1–K3, X1, W5-G, `harj_struct/{R,RD,AC,RR,CM,AM}/**`, `harj_x1/**`, CHECKPOINT, ALL_TRIALS, модули r_*, cm_*, rd_*, a_eval_*, ac_*, rr_*) в json;
`--compare [--file F]` — перечитать и сравнить: изменённые / исчезнувшие / новые файлы, rc 1 при любом различии (новые в охраняемых каталогах тоже нарушение).
`--team X [--root DIR]` — статический скан `models_v2/s18/w<x>_*.py` (ast): запись только в свои пути (`W1/<X>`, scratchpad `w1/<x>`): to_parquet/to_csv/write_text/write_bytes/open(w, a, x)/np.save/pickle.dump/shutil/replace;
нет импорта модулей чужих команд (w[a-f]_ ≠ своей), нет `.roll(` (np.roll, № 173/181), нет `python3 -c`, нет литералов CHECKPOINT / ALL_TRIALS / STATUS / resheniya (единственный писатель — координатор). Печать нарушений, rc 1.
Путь записи, пришедший параметром функции, не проверяется статикой — его ловит `--compare` после счёта. Кэши: numba `cache=True` в models_v2 нет; walk-кэш `_part` пишется только при `work=` (`r_walk.walk_variant`) и в `out / "_part"` (`r_walk` run) — команда обязана передать свой каталог.
Запуск: python3 -W ignore -m models_v2.s18.w1_guard --snapshot | --compare | --team X"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "data/regen"
SNAP = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/infra/guard_snapshot.json")
DIRS = [H / "harj_struct" / d for d in ("R", "RD", "AC", "RR", "CM", "AM")] + [H / "harj_x1", H / "harj_deep/E1", ROOT / "data/fwd/models"]
FILES = [ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
MODS = ("r_", "cm_", "rd_", "a_eval_", "ac_", "rr_")
WRITES = {"to_parquet", "to_csv", "write_text", "write_bytes", "save", "savez", "copy", "copy2", "copyfile", "copytree", "replace", "rename", "to_json", "to_pickle"}
BANNED = re.compile(r"CHECKPOINT|ALL_TRIALS|STATUS\.md|resheniya|python3? -c")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def guarded() -> list:
    ps = [p for d in DIRS if d.exists() for p in d.rglob("*") if p.is_file() and p.name != ".DS_Store"] + [p for p in FILES if p.exists()]
    ps += [p for p in (ROOT / "models_v2/s18").glob("*.py") if p.name.startswith(MODS)]
    return sorted(set(ps))


def snapshot() -> dict:
    return {str(p.relative_to(ROOT)): _sha(p) for p in guarded()}


def compare(old: dict, new: dict) -> list:
    bad = ["изменён: %s" % k for k in old if k in new and old[k] != new[k]] + ["исчез: %s" % k for k in old if k not in new]
    return bad + ["новый в охраняемом каталоге: %s" % k for k in new if k not in old]


def _own(x: str, text: str) -> bool:
    return ("W1/" + x) in text or ("w1/" + x.lower()) in text


def _names(n: ast.AST) -> set:
    return {a.id for a in ast.walk(n) if isinstance(a, ast.Name)}


def _own_names(tree: ast.AST, x: str) -> set:
    own, ch = set(), True
    while ch:
        ch = False
        for a in ast.walk(tree):
            if isinstance(a, (ast.Assign, ast.AnnAssign)) and a.value is not None:
                tg = a.targets if isinstance(a, ast.Assign) else [a.target]
                if (_own(x, ast.unparse(a.value)) or _names(a.value) & own) and not {t.id for t in tg if isinstance(t, ast.Name)} <= own:
                    own |= {t.id for t in tg if isinstance(t, ast.Name)}
                    ch = True
    return own


def _target(c: ast.Call) -> ast.AST | None:
    f = c.func
    if isinstance(f, ast.Name) and f.id == "open":
        mode = c.args[1] if len(c.args) > 1 else next((k.value for k in c.keywords if k.arg == "mode"), None)
        return c.args[0] if c.args and isinstance(mode, ast.Constant) and any(m in str(mode.value) for m in "wax") else None
    if not (isinstance(f, ast.Attribute) and f.attr in WRITES):
        return None
    lib = isinstance(f.value, ast.Name) and f.value.id in ("os", "shutil", "np", "numpy")
    if f.attr in ("write_text", "write_bytes"):
        return f.value
    if f.attr in ("replace", "rename"):      # Path.replace(t) — один аргумент; str.replace — два
        return c.args[0] if lib and c.args else (f.value if len(c.args) == 1 else None)
    return c.args[0] if c.args and (lib or f.attr.startswith("to_")) else None


def scan(path: Path, x: str) -> list:
    src = path.read_text(encoding="utf-8")
    tree, bad = ast.parse(src), []
    own, params = _own_names(tree, x), {a.arg for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for a in f.args.args + f.args.kwonlyargs}
    for n in ast.walk(tree):
        loc = "%s:%d" % (path.name, getattr(n, "lineno", 0))
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] + ([n.module or ""] if isinstance(n, ast.ImportFrom) else [])
            bad += ["%s: импорт модуля другой команды %s" % (loc, m) for m in mods for m in [m.split(".")[-1]] if re.fullmatch(r"w[a-f]_.*", m) and m[1] != x.lower()]
        if isinstance(n, ast.Attribute) and n.attr == "roll":
            bad.append("%s: roll (np.roll запрещён, № 173/181)" % loc)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and BANNED.search(n.value):
            bad.append("%s: запрещённый литерал %r" % (loc, n.value[:60]))
        if isinstance(n, ast.Call) and (t := _target(n)) is not None:
            u = ast.unparse(t)
            if not (_own(x, u) or _names(t) & own or (_names(t) & params and not re.search(r"[\"']/?(data|docs)/", u))):
                bad.append("%s: запись вне своих путей: %s" % (loc, u[:80]))
    return bad


def team_scan(x: str, root: Path = ROOT) -> list:
    fs = sorted((root / "models_v2/s18").glob("w%s_*.py" % x.lower()))
    return [b for p in fs for b in scan(p, x)] + ([] if fs else ["нет модулей w%s_*.py (скан пуст)" % x.lower()])


def main(argv) -> int:
    f = Path(argv[argv.index("--file") + 1]) if "--file" in argv else SNAP
    if "--snapshot" in argv:
        f.parent.mkdir(parents=True, exist_ok=True)
        s = snapshot()
        f.write_text(json.dumps(s, indent=1, sort_keys=True), encoding="utf-8")
        print("снимок: %d файлов -> %s" % (len(s), f))
        return 0
    if "--compare" in argv:
        bad = compare(json.loads(f.read_text(encoding="utf-8")), snapshot())
        print("compare: %s" % ("ok, охраняемые файлы не изменены" if not bad else "FAIL\n" + "\n".join(bad[:50])))
        return 1 if bad else 0
    if "--team" in argv:
        x = argv[argv.index("--team") + 1].upper()
        bad = team_scan(x) if x in tuple("ABCDEF") else ["команда %r ∉ A…F" % x]
        print("team %s: %s" % (x, "ok" if not bad else "нарушений %d\n" % len(bad) + "\n".join(bad)))
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
