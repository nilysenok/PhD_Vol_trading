"""W15-HW, помесячный проход (карточка `docs/otchety/harj_struct/W15/HW/CARD.md` разд. 2–7; доказательства — `W15/HW/DIFF.md`; Ж-300, пункт 4). Схема — пункт 03 (`W15/SV`).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Опора — выпущенный W9-U1n (`W9_PATH`, sha `W9_SHA`; d, t_plus, F, masked — rv не читается). Пары — окно M (`R/rck.parquet`, sha списков = `wf_data.SHA_T`, `SHA_DT`).
Вход φ_d и цели t⁺ — склад `whw_data` (до регистрации — scratchpad). Переоценка — первый торговый день месяца D; пул P — `r_loss.pool_of("CK")` (t⁺ ≤ D),
включение |P| ≥ 630 (`r_walk.MIN_POOL`); T = P без маски; маска = маска W9 ∪ строки без конечного φ_d. X = [1, z̃_φ] (`wk_model.std` по T).
Части: W15-HW1 — цели Y_L, Y_S (медленная и короткая группы Хаара), s = Σ_T Y_L/(Σ_T Y_L + Σ_T Y_S); W15-HWd — одна цель Y (s = 1); W15-HWp — Y_L,π, Y_S,π
(бары переставлены, склад). Подгонка — `whw_model.fit`, λ = 0,25.
L = ln Σ_k s_k e^{X b_k}; ln A = `ws_model.final`(L_T, L_R) в `_applied` (та же строка на T даёт показатели уровня — образец D1, `mutations.md` № 205); F = W9·e^{ln A};
Fl, Fs — части выпуска (Fl + Fs = F). До включения, в маске — F = W9 копией (ветка).
Публичное API: `VARS`, `OUT`, `W9_PATH`, `W9_SHA`, `NP`; `frame(targets=False, store=None) -> dict`; `walk(D, var, pool=None, s_fix=None, slopes=True) -> list`;
`assemble(D, var, parts) -> DataFrame`; `prop_bad(parts) -> list`; `sum_bad(df) -> list`; `run(var)` — только после регистрации (`w1_reg.require("HW", id)`), отказ при существующем выходе;
`check()` — только чтение (до записи — синтетика seeds разработки, реальные цели не используются).
Запуск: python3 -W ignore -m models_v2.s18.whw_walk --run hw1|hwd|hwp | --check"""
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
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import whw_data as WD  # noqa: E402
from models_v2.s18 import whw_model as HM  # noqa: E402
from models_v2.s18 import whw_syn as SY  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402

OUT = WD.ROOT / "data/regen/harj_struct/W15/HW"
W9_PATH = WD.ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet"
W9_SHA = "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"
TOL_PROP, TOL_SUM, NP, NB = 1e-12, 1e-12, 4, 2          # NB — коэффициентов на часть (свободный член и наклон при z̃_φ)
VARS = {
    "hw1": dict(id="W15-HW1", tgt=("yl", "ys")),
    "hwd": dict(id="W15-HWd", tgt=("y",)),
    "hwp": dict(id="W15-HWp", tgt=("ylp", "ysp")),
}
TGT = {"yl": "el", "ys": "es", "y": "rv", "ylp": "elp", "ysp": "esp"}      # поле кадра -> колонка склада (на дне t⁺)


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def frame(targets: bool = False, store=None) -> dict:
    """Кадр 2198 пар: d, t⁺, W9 (F0), φ_d (Z, (n, 1)), маска; Y — цели t⁺ из склада при targets=True (с проверкой rv склада = rv rck побитно), иначе NaN."""
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA or WFD.sha_file(W9_PATH) != W9_SHA:
        raise SystemExit("sha256 rck.parquet или W9-U1n.parquet ≠ зафиксированному — отказ")
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus"])
    if WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT) or len(x) != WFD.N_D:
        raise SystemExit("sha256 списка t⁺ или пар (d, t⁺) ≠ пакету или не 2198 пар — отказ")
    w = pd.read_parquet(W9_PATH, columns=["d", "t_plus", "F", "masked"])
    d, tp = x["d"].to_numpy("datetime64[ns]"), x["t_plus"].to_numpy("datetime64[ns]")
    if not (np.array_equal(w["d"].to_numpy("datetime64[ns]"), d) and np.array_equal(w["t_plus"].to_numpy("datetime64[ns]"), tp)):
        raise SystemExit("W9-U1n: d, t_plus ≠ rck побитно — отказ")
    F0 = w["F"].to_numpy(float)
    if not (np.isfinite(F0).all() and (F0 > 0).all()):
        raise SystemExit("W9 не конечен или ≤ 0 — отказ (подстановок нет, Д4)")
    st = WD.load(store).set_index("date")
    pd_, pt = st.index.get_indexer(pd.DatetimeIndex(d)), st.index.get_indexer(pd.DatetimeIndex(tp))
    if (pd_ < 0).any() or (pt < 0).any():
        raise SystemExit("склад HW: нет сессии для %d дат d / %d дат t⁺ — отказ" % (int((pd_ < 0).sum()), int((pt < 0).sum())))
    Z = st[["phi"]].to_numpy(float)[pd_]
    mask = w["masked"].to_numpy(bool) | ~np.isfinite(Z).all(1)
    nan = np.full(len(d), np.nan)
    Y = {k: (st[c].to_numpy(float)[pt] if targets else nan.copy()) for k, c in TGT.items()}
    if targets:
        rv = pd.read_parquet(WFD.RCK, columns=["rv"])["rv"].to_numpy(float)
        if Y["y"].tobytes() != rv.tobytes():
            raise SystemExit("rv склада HW на t⁺ ≠ rv rck побитно — отказ")
    return dict(x=x, d=d, tp=tp, F0=F0, Z=Z, mask=mask, Y=Y)


def _bounds(D: dict) -> list:
    pos = YA.month_starts(D["x"]["d"])
    return list(zip(pos, pos[1:] + [len(D["x"])]))


def _applied(LT: np.ndarray, LR: np.ndarray, ys: list) -> tuple:
    """Применённый множитель -> (ln A, m, обрезанных строк). Одна строка кода и для выпуска на R, и для свойства mean_T A = 1 на парах T (образец D1, № 205; CARD разд. 6).
    ys — цели частей на T: в строке применения не участвуют (уровень закреплён нормировкой, k_T не применяется); переданы, чтобы подмена строки исполнялась в той же области имён."""
    lnR, m, nclip = HM.final(LT, LR)
    return lnR, m, nclip


def _month(D: dict, v: dict, P: np.ndarray, R: np.ndarray, s_fix, slopes: bool) -> dict:
    mask = D["mask"]
    T = P[~mask[P]]
    okR = ~mask[R]
    XT, XR = M.std(D["Z"][T], D["Z"][R[okR]])
    ys = [D["Y"][k][T] for k in v["tgt"]]
    if len(ys) == 1:
        sh = [1.0]
    else:
        s = float(ys[0].sum() / (ys[0].sum() + ys[1].sum())) if s_fix is None else float(s_fix)
        sh = [s, 1.0 - s]
    W9T = D["F0"][T]
    fits = [HM.fit(XT, y, k * W9T, slopes=slopes) for k, y in zip(sh, ys)]
    parts = [(k, b) for k, (b, _) in zip(sh, fits)]
    LT, _ = HM.combine(XT, parts)
    LR, hR = HM.combine(XR, parts)
    lnR, m, nclip = _applied(LT, LR, ys)
    lnT, _, ncT = _applied(LT, LT, ys)          # тот же применённый множитель на обучающих парах T — показатели уровня из него (D1)
    dA = float(np.mean(np.exp(lnT)) - 1.0)
    p = np.full(NP, np.nan)
    p[: NB * len(parts)] = np.concatenate([b for _, b in parts])
    return dict(T=T, okR=okR, s=sh[0], sh=sh, p=p, m=m, nclip=nclip, lnR=lnR, LT=LT, LR=LR, hR=hR, dA=dA, ncT=ncT, grad=max(f[1]["grad"] for f in fits),
                it=max(f[1]["it"] for f in fits), nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)))


def walk(D: dict, var: str, pool=None, s_fix=None, slopes: bool = True) -> list:
    """[(a, b, res)] по месяцам. pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ.
    s_fix — подмена доли s (только проверка леммы 1); slopes=False — только свободные члены (нейтральная точка)."""
    v = spec(var)
    pool = pool or (lambda a: RL.pool_of("CK", None, D["x"], a))
    out = []
    for a, b in _bounds(D):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, s=np.nan, p=np.full(NP, np.nan), m=np.nan, nclip=0, nzclip=0, lnA=None, mo=None)
        if res["active"]:
            mo = _month(D, v, P, np.arange(a, b), s_fix, slopes)
            lnA = np.zeros(b - a)
            lnA[mo["okR"]] = mo["lnR"]
            res.update(nT=len(mo["T"]), s=mo["s"], p=mo["p"], m=mo["m"], nclip=mo["nclip"], nzclip=mo["nzclip"], lnA=lnA, mo=mo)
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """F = W9·e^{ln A} на обученных строках, иначе W9 копией (ветка); Fl, Fs — части выпуска на обученных строках (иначе NaN)."""
    n, mk, W = parts[-1][1], D["mask"], D["F0"]
    lnA, done = np.zeros(n), np.zeros(n, bool)
    Fl, Fs = np.full(n, np.nan), np.full(n, np.nan)
    cols = {k: np.full(n, np.nan) for k in ["n_pool", "n_train", "s", "m", "nclip", "nzclip"] + ["p%d" % i for i in range(NP)]}
    act, ref = np.zeros(n, bool), np.empty(n, "datetime64[ns]")
    for a, b, r in parts:
        act[a:b], ref[a:b] = r["active"], D["d"][a]
        for k, f in (("n_pool", "n"), ("n_train", "nT"), ("s", "s"), ("m", "m"), ("nclip", "nclip"), ("nzclip", "nzclip")):
            cols[k][a:b] = r[f]
        for i in range(NP):
            cols["p%d" % i][a:b] = r["p"][i]
        if r["lnA"] is not None:
            mo, R = r["mo"], np.arange(a, b)
            lnA[a:b], done[a:b] = r["lnA"], ~mk[a:b]
            Rk = R[mo["okR"]]
            fs = HM.split(W[Rk], mo["sh"], mo["hR"], mo["lnR"], mo["LR"])
            Fl[Rk] = fs[0]
            Fs[Rk] = fs[1] if len(fs) > 1 else 0.0
    F = np.where(done, W[:n] * np.exp(lnA), W[:n])       # до включения и в маске — копия W9 (ветка, не пересчёт)
    df = pd.DataFrame({"d": D["x"]["d"].iloc[:n].to_numpy(), "t_plus": D["x"]["t_plus"].iloc[:n].to_numpy(), "F": F, "Fl": Fl, "Fs": Fs,
                       "lnA": np.where(done, lnA, 0.0), "W9": W[:n], "active": act, "masked": mk[:n], "refit": ref})
    for k, v in cols.items():
        df[k] = v
    return df


def prop_bad(parts: list) -> list:
    """mean_T A = 1 (≤ TOL_PROP) и 0 обрезанных строк T на каждом активном месяце — для применённого множителя (`_applied` на L_T — та же строка, что выпуск на R)."""
    return ["месяц %d: |mean_T A − 1| = %.1e, обрезанных строк T %d" % (a, abs(r["mo"]["dA"]), r["mo"]["ncT"]) for a, b, r in parts
            if r["active"] and not (abs(r["mo"]["dA"]) <= TOL_PROP and r["mo"]["ncT"] == 0)]


def sum_bad(df: pd.DataFrame) -> list:
    """Fl + Fs = F (≤ TOL_SUM отн.) на обученных строках; F > 0 и конечен везде."""
    ok = np.isfinite(df["Fl"].to_numpy())
    e = np.abs(df["Fl"].to_numpy()[ok] + df["Fs"].to_numpy()[ok] - df["F"].to_numpy()[ok]) / df["F"].to_numpy()[ok]
    F = df["F"].to_numpy()
    bad = [] if (e <= TOL_SUM).all() else ["Fl + Fs ≠ F сверх %.0e на %d строках (max %.1e)" % (TOL_SUM, int((e > TOL_SUM).sum()), e.max())]
    return bad + ([] if np.isfinite(F).all() and (F > 0).all() and (df["Fl"].to_numpy()[ok] > 0).all() else ["F не конечен / ≤ 0 или часть ≤ 0"])


def run(var: str) -> pd.DataFrame:
    REG.require("HW", spec(var)["id"])       # сторож «реестр до прогона» — до любого чтения данных; неизвестный вариант — отказ в spec
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    if not WD.STORE.exists():
        raise SystemExit("нет боевого склада %s — сначала `whw_data --write` (после регистрации)" % WD.STORE)
    if not WD.load(WD.STORE).equals(WD.load(WD.SCR_STORE)):
        raise SystemExit("боевой склад ≠ складу проверок (scratchpad) побитно — запись отказана")
    D = frame(targets=True, store=WD.STORE)
    parts = walk(D, var)
    df = assemble(D, var, parts)
    bad = prop_bad(parts) + sum_bad(df)
    if bad:
        raise SystemExit("свойство уровня или Fl + Fs = F нарушены: %s — запись отказана" % "; ".join(bad[:5]))
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    df.insert(2, "rv", ref["rv"].to_numpy(float))
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, строк маски %d, строк с обрезкой L %d" % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()),
                                                                                       int(df["masked"].sum()), int(df.groupby("refit")["nclip"].first().sum())))
    return df


def check() -> list:
    """Только чтение. Ряды записаны — повторный проход на реальном пути = записанному побитно и свойство; не записаны — свойство и Fl + Fs = F на синтетике
    (NULL, EFF; seeds разработки `whw_syn.PRE_NULL`, `PRE_EFF`), реальные цели не используются."""
    bad = []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        D = frame(targets=False)
        print("check: ряды W15-HW не записаны (до регистрации) — синтетика над W9, seeds %d, %d; реальные цели не используются" % (SY.PRE_NULL, SY.PRE_EFF))
        for name, Ds in (("NULL %d" % SY.PRE_NULL, SY.with_y(D, SY.null(D, SY.PRE_NULL))), ("EFF %d" % SY.PRE_EFF, SY.with_y(D, SY.eff(D, SY.PRE_EFF)))):
            for v in VARS:
                parts = walk(Ds, v)
                df = assemble(Ds, v, parts)
                b = prop_bad(parts) + sum_bad(df)
                bad += ["[%s] %s %s" % (name, v, x) for x in b]
                mx = max((abs(r["mo"]["dA"]) for _, _, r in parts if r["active"]), default=np.nan)
                print("check [%s] %s: активных месяцев %d; max |mean_T A − 1| = %.1e; Fl + Fs = F и F > 0: %s" % (name, VARS[v]["id"], sum(r["active"] for _, _, r in parts), mx, not b))
        return bad
    D = frame(targets=True, store=WD.STORE)
    for v, f in saved.items():
        parts = walk(D, v)
        again, old = assemble(D, v, parts), pd.read_parquet(f)
        again.insert(2, "rv", D["Y"]["y"])
        same = list(old.columns) == list(again.columns) and all(old[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns if old[c].dtype != object)
        bad += prop_bad(parts) + ([] if same else ["%s: записанный ряд ≠ повторный проход побитно" % VARS[v]["id"]])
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
