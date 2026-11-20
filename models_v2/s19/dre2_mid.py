"""DRe, лист E4a, контракт К6: звенья Z8–Z12 (W5-G, C/CM, S-RCK, склад W1-A, W1-A1) на кадре «сохранённые строки + продление». Статус: DEVELOPMENT.
Замороженные процедуры вызываются импортом без правки; подмена модульного имени одна — `r_loss.W5G` (контекст `w5_path`, восстановление в `finally`).
Все выходы — в памяти; запись делает только бегун после всех проверок (№ 174). Временный файл W5-G — только во временном каталоге вне `data/`.
- `w5_at(x, pit, canon) -> (w5, gap)`: gap = `pit_table(...)["gap_pit"]`; w5 = `x1_w5_gap.walk(x.d, x.t_plus, x.rv, x.F, gap)`.
- `cm_at(cut, src, t_plus_exp=None, stub=1.0) -> (csess, feat)`: `c_run.compute(c_data.build_inputs(cut, src))["C_sessions.parquet"]` и `cm_feat.build(cut, src, tab=k_factors = 1)`;
  при t_plus_exp в `feat` добавлена строка сессии t⁺_ожид: c = p = stub/2, seg как у последней строки (↺ dtype), остальные NaN — метка пары выпуска (Д4).
- `w5_path(path)`, `w5_tmpfile(w5)`: контексты подмены `r_loss.W5G`.
- `rck_at(x, gap, feat, w5, w5_file=None) -> (rck, ctx)`: `cm_model.build_data` → `r_loss.level_arrays("CK", D, x, w5)` → `Ctx` → `walk_variant("rck")` → `assemble` под `w5_path`.
- `theta_meta(path=wa_data.OUT) -> dict`; `wa_state_at(cut, src, years=WD.YEARS) -> DataFrame`: `wa_data.prepare` и цикл `wa_data.build` без `fit`, θ^Y из метаданных (отказ до расчёта: нет θ^Y, версия / sha кода другие, s_end ≠ числу сессий < 01.01.Y).
- `wa1_at(ctx, state, rck, w5_file=None) -> DataFrame`: `wa_walk.feats`, `walk(ctx, F, "dyn", rck["C"])`, `assemble` под `w5_path`.
Запуск: `python3 -W ignore -m models_v2.s19.dre2_mid --check-arx [--only w5,cm,rck,wa_state,wa1]` — цепочка на срезе 2026-11-10 против сохранённых рядов; ничего не пишет (снимок sha входов до и после)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w3_core as C
from models_v2.s16 import x1_w5_gap as W5
from models_v2.s16 import x1_w5_gap_cal as CAL
from models_v2.s17.fwd_src import Src
from models_v2.s18 import c_data, c_run, cm_feat as CF, cm_model as CM, r_loss as RL, r_walk as RW, r_walk_ctx as RC
from models_v2.s18 import wa_data as WD, wa_filt as WF, wa_walk as WW

ARX_CUT = pd.Timestamp("2026-11-10")     # граница архива r2 (срез приёмки), не граница выпуска
ROOT = C.ROOT
REF = dict(w5=ROOT / "data/regen/harj_x1/W5/w5g.parquet", gap=ROOT / "docs/otchety/harj_x1/W5_GAP_PIT.csv", csess=c_run.OUT / "C_sessions.parquet", feat=CF.FEAT_PATH,
           rck=RW.R_DIR / "rck.parquet", state=WD.OUT, wa1=WW.OUT_DIR / "W1-A1.parquet")


@contextlib.contextmanager
def w5_path(path):
    """`r_loss.W5G := path` на время вызова; прежнее значение восстанавливается всегда."""
    old = RL.W5G
    RL.W5G = Path(path)
    try:
        yield
    finally:
        RL.W5G = old


@contextlib.contextmanager
def w5_tmpfile(w5: pd.DataFrame):
    """Кадр W5-G дня во временном каталоге (вне `data/`); файл и каталог удаляются при выходе."""
    with tempfile.TemporaryDirectory(prefix="dre2_w5_") as d:
        p = Path(d) / "w5g.parquet"
        w5.to_parquet(p, index=False)
        yield p


def w5_at(x: pd.DataFrame, pit: pd.DataFrame, canon: set) -> tuple:
    gap = CAL.pit_table(x, pit, canon)["gap_pit"].to_numpy(int)
    return W5.walk(x["d"], x["t_plus"], x["rv"], x["F"], gap), gap


def cm_at(cut, src, t_plus_exp=None, stub: float = 1.0) -> tuple:
    cs = c_run.compute(c_data.build_inputs(cut, src))["C_sessions.parquet"]
    tab = cs[cs["k_factors"] == 1].sort_values("d").set_index("d")      # как `cm_feat.load_c`, без чтения файла
    feat = CF.build(cut, src, tab=tab)
    return cs, (feat if t_plus_exp is None else with_stub(feat, t_plus_exp, stub))


def with_stub(feat: pd.DataFrame, t_plus_exp, stub: float = 1.0) -> pd.DataFrame:
    """Строка сессии t⁺_ожид: c = p = stub/2, seg как у последней строки, остальное NaN (метка пары выпуска, Д4)."""
    t = pd.Timestamp(t_plus_exp)
    if t <= feat.index.max():
        raise SystemExit("with_stub: t⁺_ожид %s не позже последней сессии %s" % (t.date(), feat.index.max().date()))
    row = pd.DataFrame(np.nan, index=pd.DatetimeIndex([t], name=feat.index.name), columns=feat.columns)
    row["seg"] = feat["seg"].iloc[-1]
    row["c"], row["p"] = stub / 2.0, stub / 2.0
    return pd.concat([feat, row])


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def rck_at(x: pd.DataFrame, gap, feat: pd.DataFrame, w5: pd.DataFrame, w5_file=None, positions=None) -> tuple:
    """`positions` — только месяцы с этими стартовыми позициями (для проверок; боевой выпуск — None, все месяцы)."""
    D = CM.build_data(x, feat)
    ctx = RC.Ctx("CK", D, RL.level_arrays("CK", D, x, w5), x, gap)
    parts = _quiet(RW.walk_variant, "rck", ctx, positions)
    with contextlib.ExitStack() as st:
        f = w5_file if w5_file is not None else st.enter_context(w5_tmpfile(w5))
        with w5_path(f):
            return RW.assemble("rck", ctx, parts), ctx


def theta_meta(path=WD.OUT) -> dict:
    md = WD.read_meta(Path(path))
    if md.get("v") != WD.VERSION or md.get("code_sha256") != WD.code_sha():
        raise SystemExit("wa_state: версия %s / код %s ≠ %s / текущий — θ^Y не принимается" % (md.get("v"), md.get("code_sha256", "")[:12], WD.VERSION))
    return json.loads(md["theta"])


def state_from(prep: dict, theta: dict, years=WD.YEARS) -> pd.DataFrame:
    """Цикл `wa_data.build` без `fit`: θ^Y (dyn, perm) заданы; PIT-проверка s_end."""
    p, days = prep, prep["days"]
    df = pd.DataFrame({"date": days.to_numpy("datetime64[ns]"), "seg": p["seg"], "n_bars": p["K"], "rv": p["rv"], "LG": np.log(p["rv"] / p["K"]), "n_flat": p["n_flat"], "s_ya": p["s_ya"]})
    for Y in years:
        if str(Y) not in theta:
            raise SystemExit("нет θ^%d в метаданных склада — отказ до расчёта (лист E-2027, не подстановка θ другого года)" % Y)
        s_end = int((days < pd.Timestamp(Y, 1, 1)).sum())
        if theta[str(Y)]["s_end"] != s_end:
            raise SystemExit("θ^%d: s_end %d ≠ числу сессий < 01.01.%d (%d) — история склада изменилась" % (Y, theta[str(Y)]["s_end"], Y, s_end))
        td, tp = np.asarray(theta[str(Y)]["dyn"], float), np.asarray(theta[str(Y)]["perm"], float)
        df["dyn_%d" % Y] = WF.filt(td, p["a"], p["lm"], p["start"], p["reset"])[1]
        df["perm_%d" % Y] = WF.filt(tp, p["pa"], p["plm"], p["start"], p["reset"])[1]
        df["stat_%d" % Y] = WF.static_root(p["a"], p["start"], td[3])
    return df


def wa_state_at(cut, src, years=WD.YEARS, theta: dict | None = None) -> pd.DataFrame:
    theta = theta_meta() if theta is None else theta
    return state_from(WD.prepare(src.bars("SBER", cut), src.index_days(cut)), theta, years)


def wa1_at(ctx, state: pd.DataFrame, rck: pd.DataFrame, w5_file=None, w5: pd.DataFrame | None = None, positions=None) -> pd.DataFrame:
    parts = _quiet(WW.walk, ctx, WW.feats(state, ctx.x), "dyn", rck["C"].to_numpy(float), positions, quiet=True)
    if w5_file is None and w5 is None:
        raise SystemExit("wa1_at: нужен кадр W5-G дня (w5) или временный файл (w5_file); архивный файл не подставляется")
    with contextlib.ExitStack() as st:
        f = w5_file if w5_file is not None else st.enter_context(w5_tmpfile(w5))
        with w5_path(f):
            return WW.assemble(ctx, parts)


# ---------------- приёмка на архивном срезе ----------------

def _same(a: pd.DataFrame, b: pd.DataFrame, what: str) -> list:
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True) if a.index.name is None else a, b.reset_index(drop=True) if b.index.name is None else b, check_exact=True)
        return []
    except AssertionError as e:
        return ["%s: %s" % (what, str(e).splitlines()[0])]


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snapshot() -> dict:
    ps = list(REF.values()) + sorted(c_run.OUT.glob("*")) + sorted((ROOT / "data/dre_fwd").rglob("*") if (ROOT / "data/dre_fwd").exists() else [])
    return {str(p): _sha(p) for p in ps if Path(p).is_file()}


def check_arx(only=None, log=print) -> list:
    """Цепочка на срезе ARX_CUT против сохранённых рядов (побитно). Возвращает список отказов; пишет только в stdout."""
    steps, bad, T = (only or ["w5", "cm", "rck", "wa_state", "wa1"]), [], {}
    src, st = Src(), {}
    tic = lambda k: T.__setitem__(k, time.time())
    from models_v2.s19 import dre2_frame as FR
    x = C.load()
    bad += _same(FR.frame_m(FR.arch_nodes())[0], x, "ARX1 frame_m")
    pit, canon = CAL.load_calendar(), CAL.canonical_saturdays()
    tic("w5")
    w5, gap = w5_at(x, pit, canon)
    T["w5"] = time.time() - T["w5"]
    if "w5" in steps:
        bad += _same(w5, pd.read_parquet(REF["w5"]), "ARX2 w5")
        ref_gap = CAL.read_commented(REF["gap"])["gap_pit"].to_numpy(int)
        bad += [] if np.array_equal(ref_gap[:len(gap)], gap[:len(ref_gap)]) else ["ARX2 gap ≠ W5_GAP_PIT.csv"]
    if {"cm", "rck", "wa1"} & set(steps):
        tic("cm")
        cs, feat = cm_at(ARX_CUT, src)
        T["cm"] = time.time() - T["cm"]
        if "cm" in steps:
            bad += _same(cs, pd.read_parquet(REF["csess"]), "ARX3 C_sessions") + _same(feat, pd.read_parquet(REF["feat"]), "ARX3 feat")
    if {"rck", "wa1"} & set(steps):
        tic("rck")
        rck, ctx = rck_at(x, gap, feat, w5)
        T["rck"] = time.time() - T["rck"]
        bad += _same(rck, pd.read_parquet(REF["rck"]), "ARX4 rck") if "rck" in steps else []
    if {"wa_state", "wa1"} & set(steps):
        tic("wa_state")
        state = wa_state_at(ARX_CUT, src)
        T["wa_state"] = time.time() - T["wa_state"]
        if "wa_state" in steps:
            bad += _same(state, pd.read_parquet(REF["state"]), "ARX5 wa_state")
            tic("wa_build")
            df, meta = _quiet(WD.build, WD.prepare(src.bars("SBER", ARX_CUT), src.index_days(ARX_CUT)))
            T["wa_build"] = time.time() - T["wa_build"]
            th = theta_meta()
            bad += [] if all(meta["theta"][Y][k] == th[str(Y)][k] for Y in WD.YEARS for k in ("dyn", "perm", "s_end")) else ["ARX5 θ build ≠ метаданным"]
            bad += _same(df, state, "ARX5 build ≡ state_from")
    if "wa1" in steps:
        tic("wa1")
        bad += _same(wa1_at(ctx, state, rck, w5=w5), pd.read_parquet(REF["wa1"]), "ARX6 wa1")
        T["wa1"] = time.time() - T["wa1"]
    for k, v in T.items():
        log("время %-9s %8.1f с" % (k, v))
    return bad


def main(argv: list) -> int:
    if "--check-arx" not in argv:
        sys.exit("укажите --check-arx [--only w5,cm,rck,wa_state,wa1]")
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    before = snapshot()
    bad = check_arx(only)
    bad += [] if snapshot() == before else ["--check-arx изменил входы или data/dre_fwd"]
    print("dre2_mid --check-arx: %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
