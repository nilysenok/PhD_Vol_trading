"""AMD-T2, тестировщик: общее для тестов сводки (`amd_tab`) и отчёта (`amd_doc`) — AMD_PLAN разд. 3–5, 8 (М3, М4, М5, М7, М8, М10, М11, М12).
- `load(short, tree, repl)` — модуль `amd_<short>` из исходника боевого файла (или копии из AMD_MUT_DIR) с подменами строк `repl` (мутант в памяти, каждая подмена обязана найтись);
  `__file__` модуля указывает в `tree`, поэтому все пути (ROOT, выходы, CHECKPOINT) — во временном дереве, боевое дерево мутант не может испортить;
- `make_tree(tmp, reps)` — временное дерево: reps.parquet, S_AM_SYN.csv (копия), CHECKPOINT.json и ALL_TRIALS.csv (заглушки со старым временем);
- `sig(paths)` — (sha256, mtime_ns) файлов: перезапись тем же содержимым тоже видна (класс № 123);
- `synth(...)` — синтетический reps.parquet с известным ответом: доли ступеней = заданная база + общий по ступеням шум повтора, поэтому парные разности постоянны (se = 0).
Ничего не пишет в data/, docs/, реестр, CHECKPOINT (класс № 145): всё — в tmp_path pytest."""
import hashlib
import json
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MUT = os.environ.get("AMD_MUT_DIR")
H = ROOT / "docs/otchety/harj_struct"
REPS = ROOT / "data/regen/harj_struct/AMD/reps.parquet"
SYN = H / "S_AM_SYN.csv"
CP, TR = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"
ORDER = ("L0", "L1", "L2", "L3", "P1", "D-l1", "D-l2", "D-m", "D-tie")
GS = 0.0027506422160194213            # A.g_s.0 (S_AM_SYN.csv)
NOISE = np.array([0.31, -0.12, 0.05, -0.40, 0.22, 0.18, -0.27, 0.03])     # общий шум повтора r = 0…7 (Z одни и те же)
# база долей «память» (уровень F_fr): ответы разд. 6 плана; F у L3 — 0,14
BASE = {"L0": 0.90, "L1": 0.95, "L2": 0.20, "L3": 0.60, "P1": 0.22}
F_L3 = 0.14


def src_path(short: str) -> Path:
    p = Path(MUT) / ("amd_%s.py" % short) if MUT else None
    return p if p is not None and p.exists() else ROOT / ("models_v2/s18/amd_%s.py" % short)


def load(short: str, tree: Path, repl=None):
    """Модуль amd_<short> из исходника с подменами `repl` [(старое, новое)]; `__file__` — внутри `tree`."""
    import torch  # noqa: F401  (первым, класс № 152)
    src = src_path(short).read_text(encoding="utf-8")
    for a, b in repl or []:
        assert a in src, "мутация не нашла строку: %r" % a
        src = src.replace(a, b, 1)
    name = "models_v2.s18.amd_%s_t2_%d" % (short, len(sys.modules))
    f = tree / ("models_v2/s18/amd_%s.py" % short)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(src, encoding="utf-8")        # исходник (мутанта) — в дереве tmp: `source_ok` читает собственный файл
    mod = types.ModuleType(name)
    mod.__file__ = str(f)
    sys.modules[name] = mod
    exec(compile(src, str(f), "exec"), mod.__dict__)
    return mod


def sig(paths) -> dict:
    out = {}
    for p in paths:
        p = Path(p)
        out[p.name] = (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) if p.exists() else None
    return out


def old(p: Path) -> None:
    os.utime(p, ns=(10**18, 10**18))      # давнее время: любая перезапись меняет mtime


def make_tree(tmp: Path, reps=None, with_syn: bool = True, ladder: bool = False) -> Path:
    for d in ("data/regen/harj_struct/AMD", "docs/otchety/harj_struct", "docs/otchety/harj_x1", "models_v2/s18"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    if reps is None:
        shutil.copyfile(REPS, tmp / "data/regen/harj_struct/AMD/reps.parquet")
    else:
        reps.to_parquet(tmp / "data/regen/harj_struct/AMD/reps.parquet")
    if with_syn:
        shutil.copyfile(SYN, tmp / "docs/otchety/harj_struct/S_AM_SYN.csv")
    if ladder:
        shutil.copyfile(H / "AMD_LADDER.csv", tmp / "docs/otchety/harj_struct/AMD_LADDER.csv")
    (tmp / "docs/otchety/harj_x1/CHECKPOINT.json").write_text("{}", encoding="utf-8")
    (tmp / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("a,b\n", encoding="utf-8")
    for p in tmp.rglob("*.*"):
        old(p)
    return tmp


def share_of(step: str, lv: str, sc: str, r: int) -> float:
    """Доля ступени на уровне lv (fr / x1 / F) сценария sc в повторе r: база + общий шум."""
    si = ORDER.index(step)
    if sc == "null":
        return 0.01 * (si + 1) + 0.5 * NOISE[r]
    fr = BASE.get(step, 0.05 * (si + 1) + 0.3)
    f = F_L3 if step == "L3" else fr - 0.05
    return {"fr": fr, "F": f, "x1": (fr + f) / 2}[lv] + NOISE[r]


def synth(lam_star=None) -> pd.DataFrame:
    rows = []
    for si, s in enumerate(ORDER):
        for sc in ("mem", "null"):
            for kd in ("AM", "AMT"):
                for r in range(8):
                    q = {"fr": 0.240 + 0.001 * si, "x1": 0.241 + 0.001 * si, "F": 0.242 + 0.001 * si}
                    if kd == "AMT":
                        q = {lv: q[lv] + GS * share_of(s, lv, sc, r) for lv in q}
                    ls = lam_star if (s, sc, kd) == ("L3", "mem", "AM") and lam_star else [0.1] * 40 + [0.01] * 20 + [0.0] * 10 + [0.001] * 5
                    rows.append(dict(step=s, scen=sc, kind=kd, r=r, mode="R", lam=0.1, rule="fixed", Q_fr=q["fr"], Q_x1=q["x1"], Q_F=q["F"], Q_f0=0.245, Q_or=0.230,
                                     gam_c_med=0.02 * (si + 1) + 0.01 * NOISE[r], gam_p_med=0.01 * (si + 1) - 0.01 * NOISE[r],
                                     theta_last=json.dumps(dict(gam_c=0.5 + 0.3 * NOISE[r], gam_p=0.4 - 0.2 * NOISE[r], th_c0=0.1, th_p0=-0.1)),
                                     lam_star=json.dumps(ls), adm=0.8, sec=1.0 + r, lam_fix=0.1, code_key="synth", note=""))
    return pd.DataFrame(rows)


def cleanup() -> None:
    """Изоляция процесса (классы № 43/52): снять сторож и выкинуть модули amd_* (и мутанты-копии) из sys.modules и из пакета, чтобы соседний файл
    (AMD-T1) заново импортировал `amd_guard` и сам поставил сторож — иначе при уже импортированном модуле `install()` не вызывается и чтение идёт без явных колонок."""
    g = sys.modules.get("models_v2.s18.amd_guard")
    if g is not None:
        g.uninstall()
    pkg = sys.modules.get("models_v2.s18")
    for n in [n for n in sys.modules if n.startswith("models_v2.s18.amd_")]:
        sys.modules.pop(n)
        if pkg is not None and n.count(".") == 2 and hasattr(pkg, n.rsplit(".", 1)[1]):
            delattr(pkg, n.rsplit(".", 1)[1])


def kv(rows) -> dict:
    return {k: v for k, v, _ in rows}
