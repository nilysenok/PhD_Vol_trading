"""W15-WP, помесячный проход (карточка `docs/otchety/harj_struct/W15/WP/CARD.md`, разд. 2–7; отличие — `W15/WP/DIFF.md`; Ж-300 п. 10).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Копия прохода общего корректора W15-DRr (`wdr_walk.walk`; импорт модуля соседней команды запрещён `w1_guard`) — побитная сверка: гейт G5 (синтетика), G6 (рабочий путь, γ = 0).
Единственное отличие — функция подгонки `fit(XT, UT, gamma, lab)` (`wwp_model.fit`): γ = 0 — `wq_model.fit_point` (DRr), γ = 0,5 — цель (1 − γ)·mean_T d + γ·max_b mean_{T_b} d + λθ₁².
Опора F⁰ := W9-U1n (`W9_PATH`, sha `W9_SHA`; d, t_plus, F). Вход x = D/RV сессии d — склад `wdr-1` файлом `STORE` (sha файла `STORE_FILE_SHA`, массивов `STORE_SHA`), маска — общая маска DR (нет u, dr или er).
  z̃ = clip((x − mean_T x)/sd_T x, ±4) (`wk_model.std`); X = [1, z̃]; θ̂ — `fit`; ln A = clip(h; min_T h, max_T h) − m_T (`ws_model.final`) — одна строка применения для R и T, показатели уровня из неё
  (D1, № 205); ln F = ln W9 + ln A. Переоценка — первый торговый день месяца D; пул t⁺ ≤ D (`r_loss.pool_of("CK")`), T — пул без маски, по возрастанию t⁺; блоки — `wwp_model.blocks(|T|)`; включение ≥ 630.
Синтетика (только проверки): RV_syn = W9·exp(g − σ₀²/2 + σ₀ξ); стационарный мир `eff(D, seed)` (g = β·x̃_gen, нормировано, β = 0,10); неоднородный мир `het(D, seed)` (знак эффекта обращён
в блоках D_M k ≡ 2 mod 3 по 126 строк); оракулы `oracle(D)`, `oracle_het(D)`; `weak(rv, F, Fc, F0)` — слабые блоки по контролю (план разд. 9.2 п. 5).
API: `VARS`, `OUT`, `STORE`, `PRE_NULL`, `PRE_EFF`, `PRE_HET`; `store()`; `frame(st)`; `load()`; `syn_frame()`; `month`; `fit`; `walk(D, var, pool, th_of)`; `assemble`; `run(var)` — только после
регистрации; `check()` — только чтение.
Запуск: python3 -W ignore -m models_v2.s18.wwp_walk --run wwp1 | --check"""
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
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402
from models_v2.s18 import wwp_model as WM  # noqa: E402

OUT = WFD.ROOT / "data/regen/harj_struct/W15/WP"
W9_PATH = WFD.ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet"
W9_SHA = "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"
STORE = WFD.ROOT / "data/regen/harj_struct/W15/DR/store/wdr_store.npz"      # склад wdr-1 команды DR (только чтение)
STORE_FILE_SHA = "808ed3874bf299585824b4cf155909dea44346f5c21c59421c0b0d1be04dc734"
STORE_SHA = "7da7cd8273062a0814a923406028c86aa1d4b3650023222ac890a4369ed26c96"      # = wdr_walk.STORE_SHA (правило wdr_data.store_sha)
ARR = ("dates", "rv", "K", "D", "E", "se", "u", "dr", "er")
PRE_NULL, PRE_EFF, PRE_HET = 85000, 85001, 85002          # seeds разработки (`W15/WP/SEEDS.md`)
LAM_L, BETA, S0, NP, HB = WM.LAM_L, 0.10, KS.S0, 2, 126
PATHS = {"fit_point": 0, "origin": 1, "polish": 2, "ip": 3}
VARS = {
    "wwp1": dict(id="W15-WP1", x="dr", gamma=WM.GAMMA),
    "ctl": dict(id="W15-DRr", x="dr", gamma=0.0),        # контроль γ = 0 (= W15-DRr; регистрирует DR) — только проверки и `--nest-drr`
}
KEYS = ("u", "dr", "er")
T2402 = np.datetime64("2022-02-24")


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def store() -> dict:
    """Склад wdr-1 файлом: sha файла и sha массивов (правило `wdr_data.store_sha`) — иначе отказ."""
    if WFD.sha_file(STORE) != STORE_FILE_SHA:
        raise SystemExit("склад wdr-1 %s: sha файла ≠ зафиксированному — отказ" % STORE.name)
    z = np.load(STORE, allow_pickle=False)
    st = {k: z[k] for k in ARR}
    h = hashlib.sha256()
    for k in ARR:
        h.update(np.ascontiguousarray(np.asarray(st[k])).tobytes())
    if h.hexdigest() != STORE_SHA:
        raise SystemExit("склад wdr-1: sha массивов %s… ≠ %s… — отказ" % (h.hexdigest()[:12], STORE_SHA[:12]))
    st["dates"], st["meta"] = pd.DatetimeIndex(st["dates"]), json.loads(str(z["meta"]))
    return st


def frame(st: dict, check: bool = True) -> dict:
    """Кадр — как `wdr_walk.frame`: даты и цель — rck (sha, T_SHA / P_SHA); F0 := W9-U1n; FR — S-RCK (справочно); Z[key] — признак сессии d; маска — нет любого из u, dr, er."""
    if check and (WFD.sha_file(WFD.RCK) != WFD.RCK_SHA or WFD.sha_file(W9_PATH) != W9_SHA):
        raise SystemExit("sha256 rck или W9-U1n ≠ зафиксированному — отказ")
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
    mask = ~np.isfinite(np.column_stack([Z[k] for k in KEYS])).all(1)
    return dict(x=x, d=d, tp=tp, rv=x["rv"].to_numpy(float), F0=F0, FR=x["F"].to_numpy(float), Z=Z, mask=mask, pos=pos)


def load() -> dict:
    return frame(store())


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


def fit(XT: np.ndarray, UT: np.ndarray, gamma: float, lab: np.ndarray) -> tuple:
    return WM.fit(XT, UT, gamma, lab, LAM_L)


def walk(D: dict, var: str, pool=None, th_of=None) -> list:
    """[(a, b, res)] по месяцам — копия `wdr_walk.walk`, подгонка `fit` с γ варианта; res["wp"] — сведения решателя. Пара с t⁺ > D или пул не по возрастанию t⁺ — отказ."""
    gamma = spec(var)["gamma"]
    x, mask = D["x"], D["mask"]
    U = D["rv"] / D["F0"]
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="", lev=None, wp=None)
        if res["active"]:
            T, okR, XT, XR = month(D, var, a, b, P)
            if np.any(np.diff(D["tp"][T]) < np.timedelta64(0, "ns")):
                raise SystemExit("T не по возрастанию t⁺ — блоки не определены, отказ")
            lab = WM.blocks(len(T))
            th, inf = fit(XT, U[T], gamma, lab) if th_of is None else (np.asarray(th_of(XT, U[T], a), float), dict(path="th_of", K=0, amax=-1, nact=0, it=0, stat=np.nan))
            if not np.isfinite(th).all():
                raise SystemExit("%s: b̂ не конечны — отказ" % pd.Timestamp(D["d"][a]).date())
            if inf.get("amax", -1) >= 0:
                inf["a2402"] = bool(np.any(D["tp"][T][lab == inf["amax"]] == T2402))
            hT, hR = XT @ th, XR @ th
            nR = b - a
            okR, hR = np.r_[okR, np.ones(len(T), bool)], np.r_[hR, hT]      # D1 (№ 205): строки R месяца и пары T — одно применение множителя, показатели уровня — из него
            lnA = np.zeros(nR + len(T))
            lnA[okR], m, nclip = SM.final(hT, hR)
            lnA, lnT, okR = lnA[:nR], lnA[nR:], okR[:nR]
            ncT = int(np.sum(lnT != hT - m))      # пары T, где применённый ln A ≠ h − m (обрезка на T)
            res.update(nT=len(T), k=-m, p=th, nclip=nclip - ncT, nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA, sha=WK._sha(T, XT, XR),
                       lev=dict(m=m, dA_T=float(np.mean(np.exp(lnT)) - 1.0), nclip_T=ncT, mlnA_T=float(np.mean(lnT)), mlnA_R=float(np.mean(lnA[okR])) if okR.any() else np.nan,
                                mA_R=float(np.mean(np.exp(lnA[okR]))) if okR.any() else np.nan), wp=inf)
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """Колонки `wdr_walk.assemble` (F, W9, lnA, active, masked, refit, x, n_pool, n_train, k, nclip, nzclip, p0, p1) + решатель: path (0 fit_point, 1 origin, 2 polish, 3 ip), K, amax, nact, a2402."""
    x, n, mk = D["x"], parts[-1][1], D["mask"]
    lnA, done = np.zeros(n), np.zeros(n, bool)
    cols = {k: np.full(n, np.nan) for k in ["n_pool", "n_train", "k", "nclip", "nzclip"] + ["p%d" % i for i in range(NP)] + ["path", "K", "amax", "nact", "a2402"]}
    act, ref = np.zeros(n, bool), np.empty(n, "datetime64[ns]")
    for a, b, r in parts:
        act[a:b], ref[a:b] = r["active"], D["d"][a]
        for c, v in (("n_pool", r["n"]), ("n_train", r["nT"]), ("k", r["k"]), ("nclip", r["nclip"]), ("nzclip", r["nzclip"])):
            cols[c][a:b] = v
        for i in range(NP):
            cols["p%d" % i][a:b] = r["p"][i]
        if r["wp"] is not None:
            w = r["wp"]
            for c, v in (("path", PATHS.get(w["path"], -1)), ("K", w["K"]), ("amax", w["amax"]), ("nact", w["nact"]), ("a2402", float(w.get("a2402", np.nan)))):
                cols[c][a:b] = v
        if r["lnA"] is not None:
            lnA[a:b], done[a:b] = r["lnA"], ~mk[a:b]
    F0 = D["F0"][:n]
    F = np.where(done, F0 * np.exp(lnA), F0)
    df = pd.DataFrame({"d": x["d"].iloc[:n].to_numpy(), "t_plus": x["t_plus"].iloc[:n].to_numpy(), "rv": x["rv"].iloc[:n].to_numpy(), "F": F, "W9": F0,
                       "lnA": np.where(done, lnA, 0.0), "active": act, "masked": mk[:n], "refit": ref, "x": D["Z"][spec(var)["x"]][:n, 0]})
    for k, v in cols.items():
        df[k] = v
    return df


def _norm(g: np.ndarray, ok: np.ndarray) -> np.ndarray:
    c = float(g[ok].max())
    return np.where(ok, g - (c + float(np.log(np.mean(np.exp(g[ok] - c))))), 0.0)


def _zgen(D: dict) -> tuple:
    z, ok = D["Z"]["dr"][:, 0], ~D["mask"]
    mu, sd = z[ok].mean(), z[ok].std(ddof=1)
    return np.clip((np.nan_to_num(z) - mu) / sd, -4.0, 4.0), ok


def g_eff(D: dict, beta: float = BETA) -> np.ndarray:
    """Стационарный мир: ln E[U | x] = β·x̃_gen − норма (mean e^{g} = 1 по строкам вне маски) — форма `wdr_walk.g_eff` с ключом dr."""
    z, ok = _zgen(D)
    return _norm(np.where(ok, beta * z, 0.0), ok)


def rev(n: int) -> np.ndarray:
    """Обращённые блоки неоднородного мира: строки D_M i с ⌊i/126⌋ ≡ 2 (mod 3)."""
    return (np.arange(n) // HB) % 3 == 2


def g_het(D: dict, beta: float = BETA) -> np.ndarray:
    """Неоднородный мир: g = s_k·β·x̃_gen − норма, s_k = −1 в обращённых блоках, +1 в остальных."""
    z, ok = _zgen(D)
    return _norm(np.where(ok, np.where(rev(len(z)), -beta, beta) * z, 0.0), ok)


def _draw(D: dict, seed: int, g: np.ndarray) -> np.ndarray:
    xi = np.random.default_rng(seed).standard_normal(len(D["F0"]))
    return D["F0"] * np.exp(g - 0.5 * S0 ** 2 + S0 * xi)


def eff(D: dict, seed: int) -> np.ndarray:
    return _draw(D, seed, g_eff(D))


def het(D: dict, seed: int) -> np.ndarray:
    return _draw(D, seed, g_het(D))


def oracle(D: dict) -> np.ndarray:
    return D["F0"] * np.exp(g_eff(D))


def oracle_het(D: dict) -> np.ndarray:
    return D["F0"] * np.exp(g_het(D))


def _loss(rv, F) -> np.ndarray:
    u = np.asarray(rv, float) / np.asarray(F, float)
    return u - np.log(u) - 1.0


def weak(rv, F, Fc, F0, nb: int = HB) -> dict:
    """План разд. 9.2 п. 5 (описание, без p): блоки по nb датам от начала; d = L(Y, ·) − L(Y, W9); слабый блок — средняя d контроля Fc > 0 (по контролю, не по основному ряду).
    -> max_b средней d у F и Fc, средние d по слабым блокам (по датам), число слабых блоков, цена q(F) − q(Fc) абсолютно и в % q(Fc)."""
    l0 = _loss(rv, F0)
    dF, dC = _loss(rv, F) - l0, _loss(rv, Fc) - l0
    k = np.arange(len(dF)) // nb
    bF, bC = np.bincount(k, dF) / np.bincount(k), np.bincount(k, dC) / np.bincount(k)
    w = np.isin(k, np.flatnonzero(bC > 0))
    qF, qC = float(np.mean(_loss(rv, F))), float(np.mean(_loss(rv, Fc)))
    return dict(max_b=float(bF.max()), max_b_ctrl=float(bC.max()), n_weak=int((bC > 0).sum()), n_blocks=len(bC), weak=float(dF[w].mean()) if w.any() else np.nan,
                weak_ctrl=float(dC[w].mean()) if w.any() else np.nan, price_abs=qF - qC, price_pct=100.0 * (qF / qC - 1.0))


def run(var: str) -> pd.DataFrame:
    if var != "wwp1":
        raise SystemExit("запись — только W15-WP1 (контроль γ = 0 = W15-DRr регистрирует и пишет DR)")
    REG.require("WP", spec(var)["id"])       # сторож «реестр до прогона» — до любого чтения данных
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
    print("%s: записан %s; активных месяцев %d, строк маски %d; пути решателя %s" % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()), int(df["masked"].sum()),
                                                                          df.groupby("refit")["path"].first().value_counts().to_dict()))
    return df


def check() -> list:
    """Только чтение. W15-WP1 записан — свойство на реальном пути и сверка записанного с повторным walk побитно; не записан — свойство mean_T A = 1 на каждом активном месяце
    на синтетике над W9 (seeds разработки PRE_NULL, PRE_EFF, PRE_HET) у WP1 и контроля γ = 0; реальная RV не используется."""
    bad, f = [], OUT / (VARS["wwp1"]["id"] + ".parquet")
    if not f.exists():
        D = syn_frame()
        print("check: W15-WP1 не записан (до регистрации) — свойство уровня на синтетике над W9, seeds %d, %d, %d; реальная RV не используется" % (PRE_NULL, PRE_EFF, PRE_HET))
        for name, Ds in (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("эффект D/RV %d" % PRE_EFF, KS.with_rv(D, eff(D, PRE_EFF))),
                         ("неоднородный %d" % PRE_HET, KS.with_rv(D, het(D, PRE_HET)))):
            for v in VARS:
                parts = walk(Ds, v)
                bad += ["[%s] %s %s" % (name, v, b) for b in SW._prop_bad(Ds, parts)]
                print("check [%s] %s" % (name, SW._summary(VARS[v]["id"], SW.levels(Ds, parts))))
        return bad
    D = load()
    parts = walk(D, "wwp1")
    bad += ["wwp1 %s" % b for b in SW._prop_bad(D, parts)]
    print("check " + SW._summary("W15-WP1", SW.levels(D, parts)))
    again, old = assemble(D, "wwp1", parts), pd.read_parquet(f)
    same = list(old.columns) == list(again.columns) and all(old[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns)
    bad += [] if same else ["W15-WP1: записанный ряд ≠ повторный walk побитно"]
    print("check: W15-WP1 записанный = повторный walk побитно: %s" % same)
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
