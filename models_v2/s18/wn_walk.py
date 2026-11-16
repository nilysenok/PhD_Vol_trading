"""W3-N: годовой проход корректора над сохранённым S-RCK (карточка, разд. «Обучение», «Ряды»). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Код `r_*`, `cm_*`, `z_*`, V7 не правится.
Переоценка — первый торговый день D_Y года Y; пул P = закрытые пары t⁺ ≤ D_Y (`r_loss.pool_of`), с годными окном и признаками; |P| ≥ 630 (`r_walk.MIN_POOL`), иначе g ≡ 0.
Допуск года: блоки V₃, V₂, V₁ по 126 (`r_walk.blocks`), подгонка на T_b (3 seeds), G_b = QLIKE(F0·e^ḡ) − QLIKE(F0) на V_b; допуск при G_b < 0 в ≥ 2 из 3 (`r_walk.MIN_W`), иначе g ≡ 0 на год.
Финал: подгонка на P (3 seeds), прогноз дней года Y энкодером года Y (артефакт Stage A года Y — старт); ḡ = среднее g_s (объединение `geo`: F = exp(среднее ln F_s)).
Ряды `RIDS` (id → (train_enc, ortho, shift)); `OFF` — W3-N1b: параметры, допуск и проекция W3-N1 без переобучения, окна дня прогноза — сессии pos − 252.
Цель передаётся аргументом `rv`: проверки — только синтетика (`wn_chk`); реальная RV — только в `run` после регистрации (`w1_reg.require`).
API: `env(st=None) -> Env`; `year_bounds(E)`; `pool(E, a, shift)`; `fit_year(E, rid, a, b, rv)`; `off_year(E, r1, a, b)`; `walk(E, rid, rv, positions=None, work=None, parts1=None)`; `assemble(E, rid, rv, parts)`; `run(rid, part=None)`.
Запуск (после «зарегистрировано»): python3 -W ignore -m models_v2.s18.wn_walk --run ID [--part K/N]"""
from __future__ import annotations

import torch

import hashlib
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import wn_data as WD
from models_v2.s18 import wn_model as WM

torch.set_num_threads(1)
RIDS = {"W3-N1": (True, True, 0), "W3-N1a": (False, True, 0), "W3-N1c": (True, True, WD.SHIFT), "W3-N1d": (True, False, 0)}
OFF = {"W3-N1b": WD.SHIFT}
IDS = tuple(RIDS) + tuple(OFF)
OUT_DIR = WD.ROOT / "data/regen/harj_struct/W3/N"
PART = OUT_DIR / "_part"


class Env:
    def __init__(self, st: dict):
        self.st = st
        self.x = pd.DataFrame(dict(d=pd.DatetimeIndex(st["d"]), t_plus=pd.DatetimeIndex(st["t_plus"])))
        self.F0, self.K = np.asarray(st["F0"], float), np.asarray(st["K"], float)
        self.lnF0 = np.log(self.F0)
        self.okK = np.isfinite(self.K).all(axis=1)
        self.n = len(self.F0)


def env(st=None) -> Env:
    return Env(WD.load() if st is None else st)


def year_bounds(E: Env) -> list:
    d = pd.DatetimeIndex(E.x["d"])
    s = [int(i) for i in np.flatnonzero(~pd.Series(d.year).duplicated().to_numpy())]
    return list(zip(s, s[1:] + [E.n]))


def ok_rows(E: Env, rows, shift: int) -> np.ndarray:
    rows = np.asarray(rows)
    return E.okK[rows] & WD.windows(E.st, rows, shift)[2]


def pool(E: Env, a: int, shift: int) -> np.ndarray:
    """Закрытые к дню d[a] пары (t⁺ ≤ d[a]) с годными окном и признаками, по возрастанию t⁺."""
    P = RL.pool_of("CK", None, E.x, a)
    return P[ok_rows(E, P, shift)]


def _fits(E: Env, rid: str, year: int, T, rv) -> list:
    train_enc, on, shift = RIDS[rid]
    T = np.asarray(T)
    wT, mT, _ = WD.windows(E.st, T, shift)
    uT = np.log(np.asarray(rv, float)[T]) - E.lnF0[T]
    kappa = RL.clip_stats(np.asarray(rv, float) / E.F0, T)[0]
    return [WM.fit(WM.artifact(year, s), wT, mT, E.K[T], uT, kappa, train_enc, on) for s in WM.SEEDS]


def _g(E: Env, rid: str, nets: list, T, days, shift_f: int | None = None) -> np.ndarray:
    """g_s (seeds × дни): проекция по T, окна дней прогноза со сдвигом shift_f (по умолчанию — сдвиг ряда); негодный день — 0."""
    _, on, shift = RIDS[rid]
    sf = shift if shift_f is None else shift_f
    T, days = np.asarray(T), np.asarray(days)
    wT, mT, _ = WD.windows(E.st, T, shift)
    wF, mF, okw = WD.windows(E.st, days, sf)
    ok = okw & E.okK[days]
    out = np.zeros((len(nets), len(days)))
    if ok.any():
        for i, net in enumerate(nets):
            out[i, ok] = WM.predict(net, wT, mT, E.K[T], wF[ok], mF[ok], E.K[days][ok], on)
    return out


def _empty(n_days: int, n_train: int) -> dict:
    nan = float("nan")
    return dict(active=False, admit=False, G=np.full(RW.NB, nan), n_train=n_train, g_s=np.zeros((len(WM.SEEDS), n_days)), nets=None, T=None)


def fit_year(E: Env, rid: str, a: int, b: int, rv) -> dict:
    year, shift = int(pd.Timestamp(E.x["d"].iloc[a]).year), RIDS[rid][2]
    P, days = pool(E, a, shift), np.arange(a, b)
    out = _empty(len(days), len(P))
    if len(P) < RW.MIN_POOL:
        return out
    G, rv = [], np.asarray(rv, float)
    for T, Vb in RW.blocks(P):
        gm = _g(E, rid, _fits(E, rid, year, T, rv), T, Vb).mean(0)
        G.append(float(RL.ell(rv[Vb], E.lnF0[Vb] + gm).mean() - RL.ell(rv[Vb], E.lnF0[Vb]).mean()))
    admit = sum(g < 0 for g in G) >= RW.MIN_W
    out.update(active=True, admit=admit, G=np.asarray(G))
    if admit:
        nets = _fits(E, rid, year, P, rv)
        out.update(nets=[n.state_dict() for n in nets], T=P, g_s=_g(E, rid, nets, P, days))
    return out


def _nets(year: int, states: list) -> list:
    out = []
    for s, sd in zip(WM.SEEDS, states):
        n = WM.Net(WM.artifact(year, s))
        n.load_state_dict(sd)
        out.append(n.requires_grad_(False))
    return out


def off_year(E: Env, r1: dict, a: int, b: int, shift_f: int = WD.SHIFT) -> dict:
    """W3-N1b: допуск, подгонки и проекция W3-N1 года; окна дней прогноза — сессии pos − shift_f."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r1.items()}
    if r1["admit"]:
        year = int(pd.Timestamp(E.x["d"].iloc[a]).year)
        out["g_s"] = _g(E, "W3-N1", _nets(year, r1["nets"]), r1["T"], np.arange(a, b), shift_f)
    return out


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("r_loss", "r_walk", "wn_data", "wn_model", "wn_walk"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()[:12]


def _save(path: Path, res: dict) -> None:
    """Кэш года — только в каталог `work`, переданный вызывающим (`run`: `W3/N/_part/<id>_<код>`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(res))


def walk(E: Env, rid: str, rv, positions=None, work=None, parts1=None, quiet: bool = False) -> list:
    out, p1 = [], None if parts1 is None else {a: r for a, _, r in parts1}
    for a, b in year_bounds(E):
        if positions is not None and a not in positions:
            continue
        f = None if work is None else Path(work) / ("y%04d.pkl" % a)
        if f is not None and f.exists():
            out.append((a, b, pickle.loads(f.read_bytes())))
            continue
        t0 = time.time()
        res = off_year(E, p1[a], a, b, OFF[rid]) if rid in OFF else fit_year(E, rid, a, b, rv)
        if f is not None:
            _save(f, res)
        if not quiet:
            print("%s %s: пар %d, допуск %s, %.0f с" % (rid, pd.Timestamp(E.x["d"].iloc[a]).date(), res["n_train"], res["admit"], time.time() - t0), flush=True)
        out.append((a, b, res))
    return out


def assemble(E: Env, rid: str, rv, parts: list) -> pd.DataFrame:
    n, k = E.n, len(WM.SEEDS)
    gs, act, adm, ntr = np.zeros((k, n)), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, int)
    G, rr = np.full((n, RW.NB), np.nan), np.full(n, np.datetime64("NaT"), "datetime64[ns]")
    for a, b, r in parts:
        gs[:, a:b], act[a:b], adm[a:b], ntr[a:b], G[a:b] = r["g_s"], r["active"], r["admit"], r["n_train"], r["G"]
        rr[a:b] = np.datetime64(E.x["d"].iloc[a])
    g = gs.mean(0)
    F = np.where(g != 0.0, E.F0 * np.exp(g), E.F0)
    df = pd.DataFrame(dict(d=E.x["d"].to_numpy(), t_plus=E.x["t_plus"].to_numpy(), rv=np.asarray(rv, float), F=F, F_base=E.F0, g=g,
                           refit_date=rr, active=act, admit=adm, n_train=ntr))
    for i, s in enumerate(WM.SEEDS):
        df["F_s%d" % s] = np.where(gs[i] != 0.0, E.F0 * np.exp(gs[i]), E.F0)
        df["g_s%d" % s] = gs[i]
    for j in range(RW.NB):
        df["G_b%d" % (j + 1)] = G[:, j]
    df["ok_day"] = ok_rows(E, np.arange(n), OFF.get(rid, RIDS.get(rid, (0, 0, 0))[2])).astype(int)
    return df


def run(rid: str, part: tuple | None = None) -> pd.DataFrame | None:
    from models_v2.s18 import w1_reg
    w1_reg.require("N", rid)
    E, rv = env(), WD.rv_real()
    starts = [a for a, _ in year_bounds(E)]
    pos = None if part is None else [a for i, a in enumerate(starts) if i % part[1] == part[0]]
    parts1 = None
    if rid in OFF:
        w1 = PART / ("W3-N1_%s" % code_key())
        if not all((w1 / ("y%04d.pkl" % a)).exists() for a in starts):
            raise SystemExit("%s: нет всех лет W3-N1 (%s) — сначала W3-N1" % (rid, w1))
        parts1 = walk(E, "W3-N1", rv, work=w1, quiet=True)
    parts = walk(E, rid, rv, positions=pos, work=PART / ("%s_%s" % (rid, code_key())), parts1=parts1)
    if part is not None:
        return None
    df = assemble(E, rid, rv, parts)
    p = OUT_DIR / (rid + ".parquet")
    if p.exists():
        raise SystemExit("%s существует — перезапись отказана" % p)
    tmp = OUT_DIR / (rid + ".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)
    return df


if __name__ == "__main__":
    if "--run" in sys.argv:
        v, t0 = sys.argv[sys.argv.index("--run") + 1], time.time()
        if v not in IDS:
            raise SystemExit("--run: id ∈ %s" % list(IDS))
        pt = None
        if "--part" in sys.argv:
            k, m = sys.argv[sys.argv.index("--part") + 1].split("/")
            pt = (int(k), int(m))
        r = run(v, part=pt)
        print("%s: %s, %.0f с" % (v, "часть %d/%d посчитана" % pt if r is None else "записано %d строк" % len(r), time.time() - t0))
    else:
        raise SystemExit("укажите --run ID [--part K/N]; проверки — models_v2.s18.wn_chk --all")
