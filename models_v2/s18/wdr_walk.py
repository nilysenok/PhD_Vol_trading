"""W15-DR, помесячный проход (карточка `docs/otchety/harj_struct/W15/DR/CARD.md`, разд. 4–7; отличие — `W15/DR/DIFF.md`; Ж-300 п. 01).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Опора F⁰ := W9-U1n — сохранённый выпущенный ряд (`W9_PATH`, sha `W9_SHA`; колонки d, t_plus, F — без rv), не пересчитывается. Вход x — признак сессии d из склада `wdr_data`
(sha массивов `STORE_SHA`): wdr1 — u = (D − E_перест[D])/RV (main), wdrr — D/RV (abl; общий корректор 09–10), wdre — E_перест[D]/RV (ctrl).
Одна и та же процедура для трёх рядов (различается только x):
  z̃ = clip((x − mean_T x)/sd_T x, ±4) (`wk_model.std`, ddof 1); X = [1, z̃]; θ̂ = argmin mean_T[U·e^{−Xθ} + Xθ] + λ_L θ₁², U = RV/W9, λ_L = 0,25 (`wq_model.fit_point`, класс W6-Q1 /
  W8-S1n, один наклон; цель = mean_T d_t + const, d_t = L(Y, W9·e^{Xθ}) − L(Y, W9) — то же, что γ = 0 у варианта 10);
  h = X b̂; ln A_R = clip(h_R; min_T h, max_T h) − m_T, m_T = ln mean_T e^{h_T} (`ws_model.final`, без правки); ln F = ln W9 + ln A. Свободный член сокращается: один коэффициент.
  Показатели уровня `lev` (dA_T, nclip_T, mlnA_T) — из того же применённого множителя: строка применения одна для R и T (↺ D1, CARD разд. исправлений).
Переоценка — первый торговый день месяца D; пул — пары D_M с t⁺ ≤ D (`r_loss.pool_of("CK")`); T — пул без маски; включение ≥ 630 пар (`r_walk.MIN_POOL`).
До включения и в строках маски (нет конечного x) F = W9 копией (ветка, не пересчёт). Сетки λ, отбора и seeds в проходе нет.
Синтетика (только проверки): RV_syn = W9·exp(g − σ₀²/2 + σ₀ξ), σ₀ = 0,5; нуль g ≡ 0 (`wk_syn.null`); мир эффекта `eff(D, seed, key)`: g = β·x̃_gen − ln mean e^{β x̃_gen} (по строкам вне маски),
x̃_gen — стандартизация key по всем строкам вне маски, обрезка ±4, β = 0,10; оракул `oracle(D, key)` = W9·e^{g}.
API: `VARS`, `OUT`, `W9_PATH`, `W9_SHA`, `STORE_SHA`, `PRE_NULL`, `PRE_EFF`, `BETA`; `spec(var)`; `frame(st, check)`; `load()`; `syn_frame()`; `month(D, var, a, b, P)`; `walk(D, var, pool=None, th_of=None)`;
`assemble(D, var, parts)`; `g_eff(D, key)`; `eff(D, seed, key)`; `oracle(D, key)`; `run(var)` — только после регистрации; `check()` — только чтение.
Запуск: python3 -W ignore -m models_v2.s18.wdr_walk --run wdr1|wdrr|wdre | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wdr_data as WDD  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402

OUT = WFD.ROOT / "data/regen/harj_struct/W15/DR"
W9_PATH = WFD.ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet"
W9_SHA = "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"
STORE_SHA = "7da7cd8273062a0814a923406028c86aa1d4b3650023222ac890a4369ed26c96"      # sha256 массивов склада wdr-1 (`wdr_data.store_sha`), CARD разд. 3
PRE_NULL, PRE_EFF = 84100, 84101          # seeds разработки (`W15/DR/SEEDS.md`) — `--check` до записи рядов
LAM_L, BETA, S0, NP = 0.25, 0.10, KS.S0, 2
VARS = {
    "wdr1": dict(id="W15-DR1", x="u"),
    "wdrr": dict(id="W15-DRr", x="dr"),
    "wdre": dict(id="W15-DRe", x="er"),
}
KEYS = ("u", "dr", "er")


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def frame(st: dict, check: bool = True) -> dict:
    """Кадр: даты и цель — rck (sha, T_SHA / P_SHA); F0 := W9-U1n (d, t_plus, F — без rv; sha); FR — S-RCK (справочно); Z[key] — признак сессии d склада; маска — нет конечного x."""
    if check and (WFD.sha_file(WFD.RCK) != WFD.RCK_SHA or WFD.sha_file(W9_PATH) != W9_SHA):
        raise SystemExit("sha256 rck или W9-U1n ≠ зафиксированному — отказ")
    if check and WDD.store_sha(st) != STORE_SHA:
        raise SystemExit("склад wdr: sha массивов %s… ≠ зафиксированному %s… — отказ" % (WDD.store_sha(st)[:12], STORE_SHA[:12]))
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
        raise SystemExit("склад wdr: нет сессии для %d дат d — отказ" % int((pos < 0).sum()))
    Z = {k: np.asarray(st[k], float)[pos][:, None] for k in KEYS}
    mask = ~np.isfinite(np.column_stack([Z[k] for k in KEYS])).all(1)       # общая маска трёх рядов: строка без любого из трёх x
    return dict(x=x, d=d, tp=tp, rv=x["rv"].to_numpy(float), F0=F0, FR=x["F"].to_numpy(float), Z=Z, mask=mask, pos=pos)


def load() -> dict:
    return frame(WDD.get())


def syn_frame() -> dict:
    """Реальные календарь, W9, S-RCK и признаки; поле rv — NaN (реальная RV t⁺ не участвует)."""
    D = load()
    return KS.with_rv(D, np.full(len(D["F0"]), np.nan))


def month(D: dict, var: str, a: int, b: int, P: np.ndarray) -> tuple:
    z, mask = D["Z"][spec(var)["x"]], D["mask"]
    R = np.arange(a, b)
    okR = ~mask[R]
    T = P[~mask[P]]
    XT, XR = M.std(z[T], z[R[okR]])
    return T, okR, XT, XR


def fit(XT: np.ndarray, UT: np.ndarray) -> np.ndarray:
    return QM.fit_point(XT, UT, np.array([0.0, LAM_L]))


def walk(D: dict, var: str, pool=None, th_of=None) -> list:
    """[(a, b, res)] по месяцам. pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ. th_of(XT, UT, a) — подмена θ̂ (только проверки вложения)."""
    spec(var)
    x, mask = D["x"], D["mask"]
    U = D["rv"] / D["F0"]
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="", lev=None)
        if res["active"]:
            T, okR, XT, XR = month(D, var, a, b, P)
            th = fit(XT, U[T]) if th_of is None else np.asarray(th_of(XT, U[T], a), float)
            if not np.isfinite(th).all():
                raise SystemExit("%s: b̂ не конечны — отказ" % pd.Timestamp(D["d"][a]).date())
            hT, hR = XT @ th, XR @ th
            nR = b - a
            okR, hR = np.r_[okR, np.ones(len(T), bool)], np.r_[hR, hT]      # ↺ D1: строки R месяца и обучающие пары T — одно применение множителя (строка ниже), показатели уровня — из него
            lnA = np.zeros(nR + len(T))
            lnA[okR], m, nclip = SM.final(hT, hR)
            lnA, lnT, okR = lnA[:nR], lnA[nR:], okR[:nR]
            ncT = int(np.sum(lnT != hT - m))      # пары T, где применённый ln A ≠ h − m (обрезка на T); остаток счёта строки применения — обрезка на R
            res.update(nT=len(T), k=-m, p=th, nclip=nclip - ncT, nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA, sha=WK._sha(T, XT, XR),
                       lev=dict(m=m, dA_T=float(np.mean(np.exp(lnT)) - 1.0), nclip_T=ncT, mlnA_T=float(np.mean(lnT)), mlnA_R=float(np.mean(lnA[okR])) if okR.any() else np.nan,
                                mA_R=float(np.mean(np.exp(lnA[okR]))) if okR.any() else np.nan))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """F = W9·exp(ln A) на обученных строках вне маски, иначе W9 копией (ветка); колонки W9 (опора), x (вход ряда), p0 = b̂₀, p1 = b̂₁ (наклон при z̃), k = −m_T."""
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
                       "lnA": np.where(done, lnA, 0.0), "active": act, "masked": mk[:n], "refit": ref, "x": D["Z"][spec(var)["x"]][:n, 0]})
    for k, v in cols.items():
        df[k] = v
    return df


def g_eff(D: dict, key: str, beta: float = BETA) -> np.ndarray:
    """ln E[U | x] мира эффекта: β·x̃_gen, нормировано mean e^{g} = 1 по строкам вне маски (в маске g := 0 — строки не обучаются и не прогнозируются)."""
    z, ok = D["Z"][key][:, 0], ~D["mask"]
    mu, sd = z[ok].mean(), z[ok].std(ddof=1)
    g = np.where(ok, beta * np.clip((np.nan_to_num(z) - mu) / sd, -4.0, 4.0), 0.0)
    c = float(g[ok].max())
    return np.where(ok, g - (c + float(np.log(np.mean(np.exp(g[ok] - c))))), 0.0)


def eff(D: dict, seed: int, key: str = "u") -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(g_eff(D, key) - 0.5 * S0 ** 2 + S0 * xi)


def oracle(D: dict, key: str = "u") -> np.ndarray:
    return D["F0"] * np.exp(g_eff(D, key))


def run(var: str) -> pd.DataFrame:
    REG.require("DR", spec(var)["id"])       # сторож «реестр до прогона» — до любого чтения данных; неизвестный вариант — отказ в spec
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = load()
    parts = walk(D, var)
    bad = SW._prop_bad(D, parts)
    if bad:
        raise SystemExit("свойство уровня нарушено: %s — запись отказана" % "; ".join(bad[:5]))
    df = assemble(D, var, parts)
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, строк маски %d, строк с обрезкой %d" % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()),
                                                                                   int(df["masked"].sum()), int(df.groupby("refit")["nclip"].first().sum())))
    return df


def check() -> list:
    """Только чтение. Ряды записаны — свойство на реальном пути и сверка записанного с повторным walk побитно; не записаны — свойство mean_T A = 1 на каждом активном месяце
    на синтетике над W9 (seeds разработки PRE_NULL, PRE_EFF), реальная RV не используется."""
    bad = []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        D = syn_frame()
        print("check: ряды W15-DR не записаны (до регистрации) — свойство уровня на синтетике над W9, seeds %d, %d; реальная RV не используется" % (PRE_NULL, PRE_EFF))
        for name, Ds in (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("эффект u %d" % PRE_EFF, KS.with_rv(D, eff(D, PRE_EFF)))):
            for v in VARS:
                parts = walk(Ds, v)
                bad += ["[%s] %s %s" % (name, v, b) for b in SW._prop_bad(Ds, parts)]
                print("check [%s] %s" % (name, SW._summary(VARS[v]["id"], SW.levels(Ds, parts))))
        return bad
    D = load()
    for v, f in saved.items():
        parts = walk(D, v)
        bad += ["%s %s" % (v, b) for b in SW._prop_bad(D, parts)]
        print("check " + SW._summary(VARS[v]["id"], SW.levels(D, parts)))
        again, old = assemble(D, v, parts), pd.read_parquet(f)
        same = list(old.columns) == list(again.columns) and all(old[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns)
        bad += [] if same else ["%s: записанный ряд ≠ повторный walk побитно" % VARS[v]["id"]]
        print("check: %s записанный = повторный walk побитно: %s" % (VARS[v]["id"], same))
    return bad


def diag(D: dict) -> list:
    """Пересечение признаков с прежними механизмами — только входы (без цели): G3 `c_park` = ln(Park/RV) = ln(D/RV) − ln(4 ln 2), z склада K (wk-1),
    ln(F_A/S-RCK) (вклад W1-A), ln(AG1/S-RCK) (вклад AG), ln A W9 = ln(W9/F_A). Пирсон / Спирмен на 2198 датах d."""
    from models_v2.s18 import wk_data as WKD
    w9 = pd.read_parquet(W9_PATH, columns=["F_A", "lnA"])
    ag = pd.read_parquet(WFD.ROOT / "data/regen/harj_struct/W12/AG/W12-AG1.parquet", columns=["d", "F"])
    if not np.array_equal(ag["d"].to_numpy("datetime64[ns]"), D["d"]):
        return ["AG1: даты ≠ rck"]
    stk = WKD.load(WKD.OUT)
    pk = stk["dates"].get_indexer(pd.DatetimeIndex(D["x"]["d"]))
    other = {"c_park (G3)": np.log(D["Z"]["dr"][:, 0] / (4.0 * np.log(2.0))), "z1 K": stk["z1"][pk], "z2 K": stk["z2"][pk], "z3 K": stk["z3"][pk],
             "ln(F_A/S-RCK) W1-A": np.log(w9["F_A"].to_numpy(float) / D["FR"]), "ln(AG1/S-RCK)": np.log(ag["F"].to_numpy(float) / D["FR"]),
             "ln A W9": w9["lnA"].to_numpy(float), "E/RV": D["Z"]["er"][:, 0], "D/RV": D["Z"]["dr"][:, 0]}
    for k in KEYS:
        xs, row = D["Z"][k][:, 0], []
        for nm, o in other.items():
            ok = np.isfinite(xs) & np.isfinite(o)
            row.append("%s %.3f/%.3f" % (nm, float(np.corrcoef(xs[ok], o[ok])[0, 1]), float(pd.Series(xs[ok]).rank().corr(pd.Series(o[ok]).rank()))))
        print("diag: %s (Пирсон/Спирмен): %s" % ({"u": "u", "dr": "D/RV", "er": "E/RV"}[k], "; ".join(row)))
    return []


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
