"""W15-TW, помесячный проход: одна поправка на двух окнах (карточка `docs/otchety/harj_struct/W15/TW/CARD.md`, разд. 2–7; отличие — `W15/TW/DIFF.md`; Ж-300 п. 09).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Опора F⁰ := W9-U1n (`W9_PATH`, sha `W9_SHA`; d, t_plus, F — без rv), не пересчитывается. Вход x = D/RV сессии d — массив `dr` сохранённого склада DR `wdr-1` (`STORE_PATH`, sha файла
`STORE_FILE_SHA`, sha массивов `STORE_SHA`; только чтение; импорт модулей соседней команды запрещён `w1_guard`, функция sha массивов — копия `wdr_data.store_sha`).
Процедура — копия общего корректора W15-DRr (`W15/DR/CARD.md` разд. 4, 6; побитная сверка с `wdr_walk.walk` — гейт G5, с сохранённым W15-DRr — `long_eq_drr`), на окне w:
  z̃ = clip((x − mean_T x)/sd_T x, ±4) (`wk_model.std`, ddof 1); X = [1, z̃]; θ̂ = argmin mean_T[U·e^{−Xθ} + Xθ] + λ_L θ₁², U = RV/W9, λ_L = 0,25 (`wq_model.fit_point`);
  ln A = clip(h; min_T h, max_T h) − m_T, m_T = ln mean_T e^{h_T} (`ws_model.final`) — одна строка применения для R и T; показатели уровня `lev` — из неё (D1, № 205).
Окна: P — пары D_M с t⁺ ≤ D по возрастанию t⁺ (`r_loss.pool_of("CK")`); длинное "l" — весь P (= DRr), короткое "s" — последние `K_SHORT` = 250 элементов P (№ 156); T — окно без маски.
Включение обоих окон одно: |P| ≥ 630 (`r_walk.MIN_POOL`); до включения и в строках маски F = W9 копией. Выпуск W15-TW1: F = ½·F_s + ½·F_l; W15-TWs: F = F_s.
Синтетика (только проверки): RV_syn = W9·exp(g − σ₀²/2 + σ₀ξ); миры `g_eff(D, kind)`: "shift" — β = 0 до τ = 2020-08-03, 0,10 после; "stat" — 0,10 везде; "flip" — +0,10 до τ₂ = 2023-09-01,
−0,10 после; нормировка mean e^{g} = 1 в каждом режиме по строкам вне маски; оракул `oracle(D, kind)` = W9·e^{g}.
API: `VARS`, `WINS`, `LABEL`, `K_SHORT`, `OUT`, `W9_PATH`, `W9_SHA`, `DRR_PATH`, `DRR_SHA`, `STORE_PATH`, `STORE_FILE_SHA`, `STORE_SHA`, `PRE_NULL`, `PRE_EFF`, `BETA`, `LAM_L`, `TAU`, `TAU2`;
`store_sha(st)`; `load_store()`; `frame(st, check)`; `load()`; `syn_frame()`; `month(D, a, b, P)`; `walk(D, win, pool=None, th_of=None, k=None)`; `both(D, pool, th_of, k_s)`;
`one(D, parts)`; `outputs(D, ps, pl)`; `assemble(D, var, ps, pl)`; `long_eq_drr(D, pl)`; `mix_levels(D, ps, pl)`; `g_eff(D, kind)`; `eff(D, seed, kind)`; `oracle(D, kind)`;
`run(var)` — только после регистрации; `check()` — только чтение.
Запуск: python3 -W ignore -m models_v2.s18.wtw_walk --run tw1|tws | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402

OUT = WFD.ROOT / "data/regen/harj_struct/W15/TW"
W9_PATH = WFD.ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet"
W9_SHA = "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"
DRR_PATH = WFD.ROOT / "data/regen/harj_struct/W15/DR/W15-DRr.parquet"      # сохранённый корректор (только d, t_plus, F — сверка длинного окна)
DRR_SHA = "6d2120c062b6f051ad27f7d5327d4de71e88de290766cae39b9c211c3d0b9f00"
STORE_PATH = WFD.ROOT / "data/regen/harj_struct/W15/DR/store/wdr_store.npz"
STORE_FILE_SHA = "808ed3874bf299585824b4cf155909dea44346f5c21c59421c0b0d1be04dc734"
STORE_SHA = "7da7cd8273062a0814a923406028c86aa1d4b3650023222ac890a4369ed26c96"      # sha256 массивов склада wdr-1 (= `wdr_walk.STORE_SHA`)
STORE_META = dict(v="wdr-1", tag=84199, R=1000)
ARR = ("dates", "rv", "K", "D", "E", "se", "u", "dr", "er")
MASK_KEYS = ("u", "dr", "er")      # общая маска корректора DR: строка без любого из трёх признаков
PRE_NULL, PRE_EFF = 84900, 84901          # seeds разработки (`W15/TW/SEEDS.md`) — `--check` до записи рядов
LAM_L, BETA, S0, NP, K_SHORT = 0.25, 0.10, KS.S0, 2, 250
TAU, TAU2 = pd.Timestamp("2020-08-03"), pd.Timestamp("2023-09-01")
WINS = {"s": K_SHORT, "l": None}
LABEL = {"s": "короткое окно (W15-TWs)", "l": "длинное окно (= W15-DRr, не регистрируется)"}
VARS = {"tw1": dict(id="W15-TW1"), "tws": dict(id="W15-TWs")}


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def store_sha(st: dict) -> str:
    h = hashlib.sha256()
    for k in ARR:
        h.update(np.ascontiguousarray(np.asarray(st[k])).tobytes())
    return h.hexdigest()


def load_store(path=STORE_PATH) -> dict:
    """Склад DR `wdr-1` из записанного файла: meta v / tag / R и sha массивов = зафиксированным, иначе отказ (пересборки нет)."""
    if not path.exists():
        raise SystemExit("нет склада DR %s — отказ" % path)
    z = np.load(path, allow_pickle=False)
    md = json.loads(str(z["meta"]))
    if any(md.get(k) != v for k, v in STORE_META.items()):
        raise SystemExit("склад DR %s: meta %s ≠ %s — отказ" % (path.name, {k: md.get(k) for k in STORE_META}, STORE_META))
    st = {k: z[k] for k in ARR}
    if store_sha(st) != STORE_SHA or md.get("store_sha256") != STORE_SHA:
        raise SystemExit("склад DR: sha массивов %s… ≠ зафиксированному %s… — отказ" % (store_sha(st)[:12], STORE_SHA[:12]))
    st["dates"], st["meta"], st["path"] = pd.DatetimeIndex(st["dates"]), md, str(path)
    return st


def frame(st: dict, check: bool = True) -> dict:
    """Кадр: даты и цель — rck (sha, T_SHA / P_SHA); F0 := W9-U1n (sha); FR — S-RCK (справочно); Z["dr"] — D/RV сессии d; маска — общая маска DR (u, dr, er)."""
    if check and (WFD.sha_file(WFD.RCK) != WFD.RCK_SHA or WFD.sha_file(W9_PATH) != W9_SHA):
        raise SystemExit("sha256 rck или W9-U1n ≠ зафиксированному — отказ")
    if check and store_sha(st) != STORE_SHA:
        raise SystemExit("склад DR: sha массивов ≠ зафиксированному — отказ")
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    if check and WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        raise SystemExit("sha256 списка t⁺ или пар (d, t⁺) ≠ пакету — отказ")
    w9 = pd.read_parquet(W9_PATH, columns=["d", "t_plus", "F"])
    d, tp = x["d"].to_numpy("datetime64[ns]"), x["t_plus"].to_numpy("datetime64[ns]")
    if len(w9) != len(x) or not (np.array_equal(w9["d"].to_numpy("datetime64[ns]"), d) and np.array_equal(w9["t_plus"].to_numpy("datetime64[ns]"), tp)):
        raise SystemExit("W9-U1n: d, t_plus ≠ rck побитно — отказ")
    F0 = w9["F"].to_numpy(float)
    if not (np.isfinite(F0).all() and (F0 > 0).all()):
        raise SystemExit("W9 не конечен или ≤ 0 — отказ (подстановок нет, Д4)")
    pos = pd.DatetimeIndex(st["dates"]).get_indexer(pd.DatetimeIndex(x["d"]))
    if (pos < 0).any():
        raise SystemExit("склад DR: нет сессии для %d дат d — отказ" % int((pos < 0).sum()))
    Zall = {k: np.asarray(st[k], float)[pos][:, None] for k in MASK_KEYS}
    mask = ~np.isfinite(np.column_stack([Zall[k] for k in MASK_KEYS])).all(1)
    return dict(x=x, d=d, tp=tp, rv=x["rv"].to_numpy(float), F0=F0, FR=x["F"].to_numpy(float), Z={"dr": Zall["dr"]}, mask=mask, pos=pos)


def load() -> dict:
    return frame(load_store())


def syn_frame() -> dict:
    """Реальные календарь, W9, S-RCK и признак; поле rv — NaN (реальная RV t⁺ не участвует)."""
    D = load()
    return KS.with_rv(D, np.full(len(D["F0"]), np.nan))


def month(D: dict, a: int, b: int, P: np.ndarray) -> tuple:
    z, mask = D["Z"]["dr"], D["mask"]
    R = np.arange(a, b)
    okR = ~mask[R]
    T = P[~mask[P]]
    XT, XR = M.std(z[T], z[R[okR]])
    return T, okR, XT, XR


def fit(XT: np.ndarray, UT: np.ndarray) -> np.ndarray:
    return QM.fit_point(XT, UT, np.array([0.0, LAM_L]))


def walk(D: dict, win: str, pool=None, th_of=None, k=None) -> list:
    """[(a, b, res)] по месяцам окна win ("s" — последние K_SHORT пар, "l" — весь пул). pool(a) -> пары пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ.
    k — подмена длины окна (только проверки тождества окон); th_of(XT, UT, a) — подмена θ̂ (только проверки вложения). Включение — по длине всего пула (одно для обоих окон)."""
    if win not in WINS:
        raise SystemExit("окно %r ∉ %s" % (win, sorted(WINS)))
    kw = WINS[win] if k is None else int(k)
    x = D["x"]
    U = D["rv"] / D["F0"]
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        Pw = P if kw is None else P[len(P) - min(kw, len(P)):]
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nw=len(Pw), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="", lev=None, T=None)
        if res["active"]:
            T, okR, XT, XR = month(D, a, b, Pw)
            th = fit(XT, U[T]) if th_of is None else np.asarray(th_of(XT, U[T], a), float)
            if not np.isfinite(th).all():
                raise SystemExit("%s: b̂ не конечны — отказ" % pd.Timestamp(D["d"][a]).date())
            hT, hR = XT @ th, XR @ th
            nR = b - a
            okR, hR = np.r_[okR, np.ones(len(T), bool)], np.r_[hR, hT]      # D1 (№ 205): строки R месяца и пары T — одно применение множителя, показатели уровня — из него
            lnA = np.zeros(nR + len(T))
            lnA[okR], m, nclip = SM.final(hT, hR)
            lnA, lnT, okR = lnA[:nR], lnA[nR:], okR[:nR]
            ncT = int(np.sum(lnT != hT - m))      # пары T, где применённый ln A ≠ h − m (обрезка на T)
            res.update(nT=len(T), k=-m, p=th, nclip=nclip - ncT, nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA, sha=WK._sha(T, XT, XR), T=T,
                       lev=dict(m=m, dA_T=float(np.mean(np.exp(lnT)) - 1.0), nclip_T=ncT, mlnA_T=float(np.mean(lnT)), mlnA_R=float(np.mean(lnA[okR])) if okR.any() else np.nan,
                                mA_R=float(np.mean(np.exp(lnA[okR]))) if okR.any() else np.nan))
        out.append((a, b, res))
    return out


def both(D: dict, pool=None, th_of=None, k_s=None) -> tuple:
    """(ps, pl): проходы короткого и длинного окон на одних входах; k_s — подмена длины короткого окна (только проверки)."""
    return walk(D, "s", pool, th_of, k_s), walk(D, "l", pool, th_of)


def one(D: dict, parts: list) -> pd.DataFrame:
    """Ряд одного окна (= `wdr_walk.assemble` для x = D/RV): F = W9·exp(ln A) на обученных строках вне маски, иначе W9 копией; p0, p1 — b̂, k = −m_T."""
    x, n, mk = D["x"], parts[-1][1], D["mask"]
    lnA, done = np.zeros(n), np.zeros(n, bool)
    cols = {k: np.full(n, np.nan) for k in ["n_pool", "n_train", "k", "nclip", "nzclip"] + ["p%d" % i for i in range(NP)]}
    act, ref = np.zeros(n, bool), np.empty(n, "datetime64[ns]")
    for a, b, r in parts:
        act[a:b], ref[a:b] = r["active"], D["d"][a]
        for c, v in (("n_pool", r["n"]), ("n_train", r["nT"]), ("k", r["k"]), ("nclip", r["nclip"]), ("nzclip", r["nzclip"])):
            cols[c][a:b] = v
        for i in range(NP):
            cols["p%d" % i][a:b] = r["p"][i]
        if r["lnA"] is not None:
            lnA[a:b], done[a:b] = r["lnA"], ~mk[a:b]
    F0 = D["F0"][:n]
    F = np.where(done, F0 * np.exp(lnA), F0)
    df = pd.DataFrame({"d": x["d"].iloc[:n].to_numpy(), "t_plus": x["t_plus"].iloc[:n].to_numpy(), "rv": x["rv"].iloc[:n].to_numpy(), "F": F, "W9": F0,
                       "lnA": np.where(done, lnA, 0.0), "active": act, "masked": mk[:n], "refit": ref, "x": D["Z"]["dr"][:n, 0]})
    for k, v in cols.items():
        df[k] = v
    return df


def outputs(D: dict, ps: list, pl: list) -> dict:
    """F рядов: TW1 = ½·F_s + ½·F_l, TWs = F_s, long = F_l (= DRr); act — активные строки вне маски."""
    s, l = one(D, ps), one(D, pl)
    Fs, Fl = s["F"].to_numpy(), l["F"].to_numpy()
    return dict(TW1=0.5 * Fs + 0.5 * Fl, TWs=Fs, long=Fl, act=(s["active"] & ~s["masked"]).to_numpy(), s=s, l=l)


def assemble(D: dict, var: str, ps: list, pl: list) -> pd.DataFrame:
    spec(var)
    o = outputs(D, ps, pl)
    if var == "tws":
        return o["s"]
    s, l = o["s"], o["l"]
    df = s[["d", "t_plus", "rv"]].copy()
    df["F"], df["W9"] = o["TW1"], s["W9"].to_numpy()
    df["lnA"] = np.log(df["F"].to_numpy() / df["W9"].to_numpy())
    df["F_s"], df["F_l"], df["lnA_s"], df["lnA_l"] = s["F"].to_numpy(), l["F"].to_numpy(), s["lnA"].to_numpy(), l["lnA"].to_numpy()
    for c in ("active", "masked", "refit", "x", "n_pool"):
        df[c] = s[c].to_numpy()
    for c in ("n_train", "k", "nclip", "nzclip", "p0", "p1"):
        df[c + "_s"], df[c + "_l"] = s[c].to_numpy(), l[c].to_numpy()
    return df


def long_eq_drr(D: dict, pl: list) -> tuple:
    """Длинное окно против сохранённого W15-DRr: sha файла, d / t_plus и F побитно (колонка rv ряда DRr не читается). -> (строк равно, строк всего, ok)."""
    if WFD.sha_file(DRR_PATH) != DRR_SHA:
        raise SystemExit("W15-DRr: sha256 ≠ зафиксированному — отказ")
    r = pd.read_parquet(DRR_PATH, columns=["d", "t_plus", "F"])
    Fl = one(D, pl)["F"].to_numpy()
    same_dt = len(r) == len(Fl) and np.array_equal(r["d"].to_numpy("datetime64[ns]"), D["d"]) and np.array_equal(r["t_plus"].to_numpy("datetime64[ns]"), D["tp"])
    if not same_dt:
        return 0, len(Fl), False
    Fr = r["F"].to_numpy(float)
    eq = int(np.sum(Fr.view(np.uint64) == Fl.view(np.uint64)))
    return eq, len(Fl), eq == len(Fl) and Fr.tobytes() == Fl.tobytes()


def mix_levels(D: dict, ps: list, pl: list) -> pd.DataFrame:
    """Диагностика итога (ограничение не заявлено): mean_{T_l} A_TW1 − 1 и mean_{T_s} A_TW1 − 1 по активным месяцам; A_s на T_l и A_l на T_s — та же функция `final` своего окна."""
    rows = []
    for (a, _, rs), (_, _, rl) in zip(ps, pl):
        if not rs["active"]:
            continue
        z = D["Z"]["dr"]
        Ts, Tl = rs["T"], rl["T"]
        Xs_s, Xs_l = M.std(z[Ts], z[Tl])
        Xl_l, Xl_s = M.std(z[Tl], z[Ts])
        As_l = np.exp(SM.final(Xs_s @ rs["p"], Xs_l @ rs["p"])[0])
        Al_s = np.exp(SM.final(Xl_l @ rl["p"], Xl_s @ rl["p"])[0])
        As_s = np.exp(SM.final(Xs_s @ rs["p"], Xs_s @ rs["p"])[0])
        Al_l = np.exp(SM.final(Xl_l @ rl["p"], Xl_l @ rl["p"])[0])
        rows.append(dict(refit=pd.Timestamp(D["d"][a]).date(), dmix_Tl=float(np.mean(0.5 * As_l + 0.5 * Al_l)) - 1.0, dmix_Ts=float(np.mean(0.5 * As_s + 0.5 * Al_s)) - 1.0,
                         p1_s=float(rs["p"][1]), p1_l=float(rl["p"][1])))
    return pd.DataFrame(rows)


def g_eff(D: dict, kind: str, beta: float = BETA) -> np.ndarray:
    """ln E[U | x] мира kind ("shift", "stat", "flip"): β_t·x̃_gen, x̃_gen — стандартизация D/RV по всем строкам вне маски, обрезка ±4; mean e^{g} = 1 в каждом режиме (вне маски; в маске g := 0)."""
    z, ok = D["Z"]["dr"][:, 0], ~D["mask"]
    mu, sd = z[ok].mean(), z[ok].std(ddof=1)
    zt = np.clip((np.nan_to_num(z) - mu) / sd, -4.0, 4.0)
    d = pd.DatetimeIndex(D["d"])
    regs = {"stat": [(np.ones(len(z), bool), beta)], "shift": [(np.asarray(d >= TAU), beta)], "flip": [(np.asarray(d < TAU2), beta), (np.asarray(d >= TAU2), -beta)]}
    if kind not in regs:
        raise SystemExit("мир %r ∉ %s" % (kind, sorted(regs)))
    g = np.zeros(len(z))
    for sel, bt in regs[kind]:
        s = sel & ok
        gg = bt * zt[s]
        c = float(gg.max())
        g[s] = gg - (c + float(np.log(np.mean(np.exp(gg - c)))))
    return g


def eff(D: dict, seed: int, kind: str = "shift") -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(g_eff(D, kind) - 0.5 * S0 ** 2 + S0 * xi)


def oracle(D: dict, kind: str = "shift") -> np.ndarray:
    return D["F0"] * np.exp(g_eff(D, kind))


def _gates(D: dict, ps: list, pl: list) -> list:
    return ["окно s: " + b for b in SW._prop_bad(D, ps)] + ["окно l: " + b for b in SW._prop_bad(D, pl)]


def run(var: str) -> pd.DataFrame:
    REG.require("TW", spec(var)["id"])       # сторож «реестр до прогона» — до любого чтения данных; неизвестный вариант — отказ в spec
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = load()
    ps, pl = both(D)
    bad = _gates(D, ps, pl)
    if bad:
        raise SystemExit("свойство уровня нарушено: %s — запись отказана" % "; ".join(bad[:5]))
    eq, n, ok = long_eq_drr(D, pl)
    if not ok:
        raise SystemExit("длинное окно ≠ W15-DRr побитно (%d из %d) — нужна строка W15-TWl до регистрации; запись отказана" % (eq, n))
    df = assemble(D, var, ps, pl)
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; длинное окно = W15-DRr побитно (%d из %d); активных месяцев %d" % (VARS[var]["id"], f.name, eq, n, sum(r["active"] for _, _, r in ps)))
    return df


def _same(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    return list(old.columns) == list(new.columns) and all(old[c].equals(new[c]) if old[c].dtype == object else old[c].to_numpy().tobytes() == new[c].to_numpy().tobytes()
                                                          for c in new.columns)


def check() -> list:
    """Только чтение. Ряды записаны — свойство на реальном пути, длинное окно = DRr, записанное = повторный проход побитно; не записаны — свойство mean_T A = 1 каждого окна
    на синтетике над W9 (seeds разработки PRE_NULL, PRE_EFF), реальная RV не используется."""
    bad = []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        D = syn_frame()
        print("check: ряды W15-TW не записаны (до регистрации) — свойство уровня на синтетике над W9, seeds %d, %d; реальная RV не используется" % (PRE_NULL, PRE_EFF))
        for name, Ds in (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("сдвиг %d" % PRE_EFF, KS.with_rv(D, eff(D, PRE_EFF, "shift")))):
            ps, pl = both(Ds)
            bad += ["[%s] %s" % (name, b) for b in _gates(Ds, ps, pl)]
            for w, parts in (("s", ps), ("l", pl)):
                print("check [%s] окно %s: %s" % (name, w, SW._summary(LABEL[w], SW.levels(Ds, parts))))
            ml = mix_levels(Ds, ps, pl)
            print("check [%s] итог ½A_s + ½A_l (диагностика, ограничение не заявлено): mean_T_l A − 1 ∈ [%.2e; %.2e], mean_T_s A − 1 ∈ [%.2e; %.2e]"
                  % (name, ml["dmix_Tl"].min(), ml["dmix_Tl"].max(), ml["dmix_Ts"].min(), ml["dmix_Ts"].max()))
        return bad
    D = load()
    ps, pl = both(D)
    bad += _gates(D, ps, pl)
    eq, n, ok = long_eq_drr(D, pl)
    bad += [] if ok else ["длинное окно ≠ W15-DRr побитно (%d из %d)" % (eq, n)]
    for v, f in saved.items():
        same = _same(pd.read_parquet(f), assemble(D, v, ps, pl))
        bad += [] if same else ["%s: записанный ряд ≠ повторный проход побитно" % VARS[v]["id"]]
        print("check: %s записанный = повторный проход побитно: %s" % (VARS[v]["id"], same))
    return bad


def main(argv) -> int:
    if "--run" in argv:
        i = argv.index("--run") + 1
        run(argv[i] if i < len(argv) else "")
        return 0
    if "--check" in argv:
        bad = check()
        print("OK" if not bad else "ОТКАЗ: " + "; ".join(bad[:20]))
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
