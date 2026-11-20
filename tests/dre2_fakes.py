"""E5T / лист E4b: подставные листы E2/E3/E4a для `dre2_run.issue(..., deps=...)` на сохранённых рядах (cut 2026-11-10; строка выпуска d = 2026-11-10, t⁺_ожид = 2026-11-11, rv = заглушка), дерево заморозки, часы.
`dre2_nodes` (E3) не нужен и не тестируется. Всё пишется в tmp; боевые `data/dre_fwd`, замок r3, FREEZE_r3 не трогаются. Тестов здесь нет."""
import datetime as dt
import functools
import hashlib
import json
import platform
from importlib import metadata as im
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import dre2_helpers  # noqa: F401  (torch первым)
from dre2_top_helpers import H, saved
from models_v2.s16 import x1_w3_core as XC
from models_v2.s17.fwd_src import Src
from models_v2.s19 import dre2_run as RUN
from models_v2.s19 import dre2_vypusk as VY
from models_v2.s19.dre2_src import Src2

CUT, T_EXP = pd.Timestamp("2026-11-10"), pd.Timestamp("2026-11-11")
MSK = VY.MSK
NOW = dt.datetime(2026, 11, 10, 22, 0, tzinfo=MSK)      # после закрытия d, до 06:50 t⁺ → prospective
LATE = dt.datetime(2026, 11, 11, 10, 0, tzinfo=MSK)     # после начала сессии t⁺ → retro
DA = "да 20.11.2026 22:00"


@functools.lru_cache(None)
def base():
    sv = saved()
    return dict(x=XC.load(), w5=pd.read_parquet(H.parent / "harj_x1/W5/w5g.parquet"), **sv)


def ext(df, stub=None):
    r = df.iloc[-1:].copy()
    r["d"], r["t_plus"] = CUT, T_EXP
    if stub is not None and "rv" in r.columns:
        r["rv"] = stub
    return pd.concat([df, r], ignore_index=True)


class FakeSrc:
    """begins — синтетика (10:00…18:50 дня cut); files_used — файлы дней d и d + 1 (sha входов обязан отбросить d + 1)."""
    calls = []

    def begins(self, inst, cut):
        return pd.DataFrame({"begin": pd.date_range("%s 10:00" % pd.Timestamp(cut).date(), "%s 18:50" % pd.Timestamp(cut).date(), freq="10min").astype("datetime64[ms]")})

    def files_used(self, cut):
        return {"data/fwd2/SBER/SBER_2026-11-10_main.parquet": "aa", "data/fwd2/SBER/SBER_2026-11-11_main.parquet": "bb", "data/iss_check/arch.parquet": "cc"}


class RealSrc(Src2):
    def files_used(self, cut):
        return FakeSrc().files_used(cut)


def fake_top_stage(cut, src, k1_target, rck, wa1, T=None):
    b = base()
    return dict(stk=None, stw=None, **{k: ext(b[k]) for k in ("w8", "w9", "dre", "drr")})


seen_nodes_dir = []      # каталоги узлов, с которыми бегун вызвал nodes_at (E4b: nodes_dir=paths.nodes)


def make_deps(fail=None, src=FakeSrc, calls=None, real_k1=False):
    b = base()
    log = calls if calls is not None else []

    def wrap(fn, name):
        def g(*a, **k):
            log.append(name)
            if fail == name:
                raise RuntimeError("подложенный отказ звена " + name)
            return fn(*a, **k)
        return g

    def nodes_at(cut, src_, pit, nodes_dir=None, **kw):
        seen_nodes_dir.append(nodes_dir)
        k1 = pd.DataFrame({"d": [CUT], "target_date": [T_EXP], "sigma2": [1.0]})
        if real_k1:       # σ̂² K1 по дню цели — для реального склада K (шаг 11)
            from models_v2.s18 import wk_data as WKD
            s = WKD.k1_by_target()
            k1 = pd.DataFrame({"d": s.index, "target_date": s.index, "sigma2": s.to_numpy()})
        k23 = pd.DataFrame({"date": [CUT], "t_plus": [T_EXP], "sigma2_k2": [1.0], "rv": [np.nan]})
        cfg8 = pd.DataFrame({"d": [CUT], "t_plus": [T_EXP], "F": [1.0], "rv": [np.nan]})
        return SimpleNamespace(k1=k1, k23=k23, cfg8=cfg8)

    def rck_at(x, gap, feat, w5, w5_file):
        assert Path(w5_file).is_file() and not str(w5_file).startswith(str(dre2_helpers.ROOT)), "временный W5-G должен лежать вне проекта"
        return ext(b["rck"], 1.0), None

    return SimpleNamespace(Src2=src, load_pit_r3=wrap(lambda: None, "pit"), issue_pair=wrap(lambda cut, s, p: (pd.Timestamp(cut), T_EXP), "pair"), canon_at=lambda c, s: None, cal_at=None,
                           nodes_at=wrap(nodes_at, "nodes"), frame_m=wrap(lambda nodes, stub=1.0: (ext(b["x"], stub), len(b["x"])), "frame"), w5_at=wrap(lambda x, p, c: (ext(b["w5"], 1.0), np.zeros(len(x))), "w5"),
                           cm_at=wrap(lambda c, s, t, st: (None, None), "cm"), rck_at=wrap(rck_at, "rck"), wa_state_at=wrap(lambda c, s: None, "state"),
                           wa1_at=wrap(lambda ctx, st, rck, f: ext(b["wa1"], 1.0), "wa1")), log


def make_tree(tmp, add_module=None, packages=True, files=None):
    """Временное дерево кода + FREEZE_r3 + пути бегуна. -> (RunPaths, freeze dict)."""
    tmp = Path(tmp)
    names = ("models_v2/s19/a.py", "models_v2/s19/b.py", "scripts/fwd/otkrytie_raschet.py")
    for rel in names:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp / rel).write_text("# " + rel + "\n", encoding="utf-8")
    fr = {"files": {rel: hashlib.sha256((tmp / rel).read_bytes()).hexdigest() for rel in names}}
    if packages:
        fr["packages"] = {"python": platform.python_version(), **{n: im.version(n) for n in ("numpy", "pandas", "scipy")}}
    if files is not None:
        fr["files"] = files(fr["files"])
    (tmp / "FREEZE_r3.json").write_text(json.dumps(fr, sort_keys=True), encoding="utf-8")
    if add_module:
        (tmp / "models_v2/s19" / add_module).write_text("# extra\n", encoding="utf-8")
    return paths_of(tmp, RUN), fr


def paths_of(tmp, mod):
    tmp = Path(tmp)
    return mod.RunPaths(freeze=tmp / "FREEZE_r3.json", lock=tmp / "dre_fwd/OPENED_DRE_r3.json", vypusk=tmp / "dre_fwd/vypusk/dre_fwd.jsonl", runlog=tmp / "dre_fwd/vypusk/run_log.jsonl",
                        nodes=tmp / "dre_fwd/nodes", code_root=tmp)


def fresh(tmp, mod=RUN):
    """Дерево + замок r3 + строка check-arx (ok) для sha замыкания: готово к `issue`."""
    p, _ = make_tree(tmp)
    p = paths_of(tmp, mod)
    mod.open_lock(DA, p, now=NOW)
    code = mod.load_freeze(p)[0]
    VY.append_runlog({"v": VY.RUNLOG_VERSION, "mode": "check-arx", "d": "2026-11-10", "start": None, "end": NOW.isoformat(), "seconds": {}, "sha_code": code, "status": "ok", "kinds": {}}, p.runlog)
    return p


def patch_top(monkeypatch, mod=RUN, fn=fake_top_stage):
    monkeypatch.setattr(mod, "top_stage", fn)


def real_src_class():
    return RealSrc
