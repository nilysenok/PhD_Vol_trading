"""W12-ME (роль B, Ж-291 разд. 8): входы обучаемой многомасштабной памяти внутреннего HAR-J (K1) гибрида S-RCK. Карточка — `docs/otchety/harj_struct/W12/ME/CARD.md`.
Статус: DEVELOPMENT. Только чтение сохранённых PIT-рядов; ничего не пишет.
Место в графе (CARD разд. 1): ln cfg8 = (1 − w)·ln K1 + w·ln B_mix + m (`S_A_SPEC.md` разд. 3.2); K1 заменяется памятью H(θ) ⇒ ln cfg8' = ln cfg8 + (1 − w)·Δh, Δh = ln H − ln K1;
C' = cfg8'·𝓜_K(θ_R; cfg8') с замороженными помесячными θ_R ряда S-RCK; итог ln F = ln F_RCK + π·(ln C' − ln C_RCK) — выпущенные π, β·g ряда S-RCK заморожены (CARD разд. 2.4).
Входы пары (d, t⁺) окна D_M (2198): лаги RV и J сессий ≤ d (`a_feat.build_sber`: бары ≤ 18:40, `daily.build_daily`), K1 строки d (ln σ², b_w, b_m, b_J — PIT-МНК по парам t + 1 ≤ d),
cfg8 (w), признаки C-K (`cm_feat`), сохранённые S-RCK (cfg8, C, F, π, θ_R). **Колонка rv (цель t⁺) этим модулем не читается**: K1, cfg8, rck — явными списками колонок; цель — только `target()` (боевой прогон после регистрации).
Публичное API:
- `OUT` (выходы рядов), `SCR` (scratchpad), `WEEK = 5`, `MONTH = 22`, `TAPS = 3`, `LAGS = 66`, `JL = 5`, `TH_R` — имена θ_R.
- `Inp` — массивы на 2198 парах: d, tp, rl (RV лагов 0…65, 0 там, где лага нет), ok (n, 3) — наличие квартального отвода m (лаги 22m…22m+21 внутри сегмента), jl (J лагов 0…4), lnrv, ln1pj, lnk1, bw, bm, bj,
  w, lnc8, lnhc, lnhp, sc, sp, zc, zp, thr (n, 6), lnc_rck, lnf_rck, pi, F0 (= F S-RCK), act_rck; `sess_row` — строка сессии d в дневном ряду; `dates` сессий.
- `build(F, k1, cfg, rck, feat) -> Inp` (F — `a_feat.Feat`; таблицы — без колонки rv); `load(F=None) -> Inp` — боевые входы (sha rck, feat, дат пакета); `target() -> ndarray` — RV t⁺ из rck (только после регистрации).
- `corrupt_after(F, day, rng) -> Feat` — копия дневного ряда, где RV, J сессий > day заменены шумом (PIT-проверки боевого пути).
Запуск: python3 -W ignore -m models_v2.s18.wme_data (печать сводки входов, только чтение)."""
from __future__ import annotations

import copy
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import a_feat as AF  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402

ROOT = WFD.ROOT
OUT = ROOT / "data/regen/harj_struct/W12/ME"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w12/me")
WEEK, MONTH, TAPS, JL = 5, 22, 3, 5
LAGS = MONTH * TAPS
TH_R = ("gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1")
K1_COLS = ["d", "target_date", "sigma2", "s2", "b_d", "b_w", "b_m", "b_J", "cross_seg"]
CFG_COLS = ["d", "H", "w", "G", "ell", "F"]
RCK_COLS = ["d", "t_plus", "cfg8", "C", "F", "pi", "beta_gap", "refit_date", "active"] + list(TH_R)
FEAT_COLS = ["Hc", "Hp", "sc", "sp", "c", "c_m", "p", "p_m"]


class Inp:
    pass


def _k1() -> pd.DataFrame:
    k = pd.concat([pd.read_parquet(ROOT / p, columns=K1_COLS) for p in ("data/fwd/models/k1.parquet", "data/fwd/models/new/k1.parquet")], ignore_index=True)
    if k["d"].duplicated().any():
        raise SystemExit("K1: дубль d")
    return k.sort_values("d").reset_index(drop=True)


def _cfg() -> pd.DataFrame:
    return pd.concat([pd.read_parquet(ROOT / p, columns=CFG_COLS) for p in ("data/fwd/models/cfg8.parquet", "data/fwd/models/new/cfg8.parquet")], ignore_index=True)


def _rck() -> pd.DataFrame:
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA:
        raise SystemExit("sha256 rck.parquet ≠ зафиксированному — отказ")
    x = pd.read_parquet(WFD.RCK, columns=RCK_COLS)
    if len(x) != WFD.N_D or WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        raise SystemExit("rck: не 2198 пар или sha дат ≠ пакету — отказ")
    return x


def _feat() -> pd.DataFrame:
    if WFD.sha_file(WFD.FEAT) != WFD.FEAT_SHA:
        raise SystemExit("sha256 CM/feat.parquet ≠ зафиксированному — отказ")
    return pd.read_parquet(WFD.FEAT, columns=FEAT_COLS)


def build(F, k1: pd.DataFrame, cfg: pd.DataFrame, rck: pd.DataFrame, feat: pd.DataFrame) -> Inp:
    I = Inp()
    I.d, I.tp = rck["d"].to_numpy("datetime64[ns]"), rck["t_plus"].to_numpy("datetime64[ns]")
    n, dd = len(rck), pd.DatetimeIndex(rck["d"])
    r = F.dates.get_indexer(dd)
    if (r < 0).any():
        raise SystemExit("дата d пары не в дневном ряду")
    I.dates, I.sess_row = F.dates, r
    pos = F.pos[r]
    lg = np.arange(LAGS)
    okl = lg[None, :] <= pos[:, None]                 # лаг внутри сегмента (окна через остановку 2022 не склеиваются, как K1)
    ix = np.where(okl, r[:, None] - lg[None, :], 0)
    I.rl = np.where(okl, F.rv[ix], 0.0)
    I.ok = np.stack([pos >= MONTH * m + MONTH - 1 for m in range(TAPS)], axis=1)
    if not I.ok[:, 0].all() or not (pos >= WEEK - 1).all():
        raise SystemExit("месячное окно K1 неполно на дате D_M")
    I.jl = np.where(okl[:, :JL], F.j[ix[:, :JL]], 0.0)
    I.lnrv, I.ln1pj = np.log(F.rv[r]), np.log1p(F.j[r])
    k = k1.set_index("d").reindex(dd)
    if k["sigma2"].isna().any() or not (k["target_date"].to_numpy("datetime64[ns]") == I.tp).all() or k["cross_seg"].astype(bool).any():
        raise SystemExit("K1: нет строки d, target_date ≠ t⁺ или пара через разрыв на D_M")
    I.lnk1 = np.log(k["sigma2"].to_numpy(float))
    I.bw, I.bm, I.bj = (k[c].to_numpy(float) for c in ("b_w", "b_m", "b_J"))
    c = cfg.set_index("d").reindex(dd)
    if c["F"].isna().any() or np.max(np.abs(c["F"].to_numpy(float) / rck["cfg8"].to_numpy(float) - 1.0)) > 1e-12 or np.max(np.abs(c["H"].to_numpy(float) / k["sigma2"].to_numpy(float) - 1.0)) > 1e-12:
        raise SystemExit("cfg8: нет строки, F ≠ rck.cfg8 или H ≠ K1")
    I.w, I.lnc8 = c["w"].to_numpy(float), np.log(rck["cfg8"].to_numpy(float))
    f = feat.reindex(dd)
    if f.isna().any().any():
        raise SystemExit("признаки C-K: нет строки d")
    I.lnhc, I.lnhp = np.log(f["Hc"].to_numpy(float)), np.log(f["Hp"].to_numpy(float))
    I.sc, I.sp = f["sc"].to_numpy(float), f["sp"].to_numpy(float)
    I.zc, I.zp = np.log(f["c"].to_numpy(float) / f["c_m"].to_numpy(float)), np.log(f["p"].to_numpy(float) / f["p_m"].to_numpy(float))
    I.thr = rck[list(TH_R)].to_numpy(float)
    I.lnc_rck, I.lnf_rck, I.pi = np.log(rck["C"].to_numpy(float)), np.log(rck["F"].to_numpy(float)), rck["pi"].to_numpy(float)
    I.F0, I.act_rck = rck["F"].to_numpy(float), rck["active"].to_numpy(bool)
    for a in ("rl", "jl", "lnrv", "ln1pj", "lnk1", "bw", "bm", "bj", "w", "lnc8", "lnhc", "lnhp", "sc", "sp", "zc", "zp", "thr", "lnc_rck", "lnf_rck", "pi"):
        if not np.isfinite(getattr(I, a)).all():
            raise SystemExit("нефинитный вход %s" % a)
    return I


def load(F=None) -> Inp:
    return build(F if F is not None else AF.build_sber(), _k1(), _cfg(), _rck(), _feat())


def tables() -> tuple:
    """(k1, cfg, rck, feat) — сохранённые таблицы без колонки rv (для PIT-проверок с подменённым дневным рядом)."""
    return _k1(), _cfg(), _rck(), _feat()


def target() -> np.ndarray:
    """RV t⁺ пар D_M из rck (боевой прогон и `--check` записанных рядов — только после регистрации)."""
    _rck()
    return pd.read_parquet(WFD.RCK, columns=["rv"])["rv"].to_numpy(float)


def corrupt_after(F, day, rng) -> object:
    """Копия дневного ряда: RV, J сессий с датой > day — случайные положительные значения (сессии ≤ day не меняются)."""
    G = copy.copy(F)
    late = np.asarray(F.dates > pd.Timestamp(day))
    G.rv, G.j = F.rv.copy(), F.j.copy()
    G.rv[late] = F.rv[late] * np.exp(rng.normal(0.0, 1.0, late.sum()))
    G.j[late] = F.j[late] * np.exp(rng.normal(0.0, 1.0, late.sum()))
    return G


if __name__ == "__main__":
    I = load()
    print("пар %d; сессий дневного ряда %d; квартальные отводы 1, 2 есть у %d, %d пар; доля J = 0: %.3f; w: [%.3f; %.3f]; π: [%.3f; %.3f]; активных S-RCK %d"
          % (len(I.d), len(I.dates), int(I.ok[:, 1].sum()), int(I.ok[:, 2].sum()), float(np.mean(I.jl[:, 0] == 0)), I.w.min(), I.w.max(), I.pi.min(), I.pi.max(), int(I.act_rck.sum())))
    sys.exit(0)
