"""W8-U, помесячный проход (карточка `docs/otchety/harj_struct/W8/U/CARD.md`, разд. 2–5; Ж-285 п. 2): поправка класса W6-Q2, заново обученная поверх W1-A, ln F = ln F_A + ln A(x).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Опора F_A — сохранённый W1-A1 (`data/regen/harj_struct/W1/A/W1-A1.parquet`, sha `A_SHA`): исторически вневыборочный прогноз, выпущенный в день d (до 2020-08-03 = S-RCK побитно, 649 дат).
U = RV/F_A, ε = ln U — ошибки относительно F_A (не S-RCK). Класс поправки — W6-Q2 **без изменений**: X = [1, z̃₁..₃, z̃₁²/s₁..z̃₃²/s₃] (`wp_walk.design(·, "scale")`, z̃ — `wk_model.std`),
гребень МНК ln U с Λ = diag(0, λ_L×3, λ_Q×3), λ_L = 0,25, λ_Q = 0,5 (`wq_model.fit_ln`, `lam_vec`), калибровка k_T и обрезка h (`wk_model.calibrate`).
Те же даты, вход x (склад K `wk-1`), пул (`r_loss.pool_of("CK")`, t⁺ ≤ D), T (пул без маски), включение 630 (`r_walk.MIN_POOL`, 75 месяцев с 2020-08-03), маска 2022-04-29; до включения и в маске F = F_A копией.
Модель — `wq_model` (импорт без правки); отдельного модуля модели нет: класс не меняется.
Ряды (`VARS`, регистрируются): wu1 — W8-U1 (main); wu1c — W8-U1c (форма выключена: h ≡ 0, ln A = k_T = ln mean_T U — только уровень, abl/retrain);
wu1t — W8-U1t (перенос готовой W6-Q2 без переобучения: ln A = ln A_Q2 сохранённого W6-Q2, ablx/off); wu1e — W8-U1e (контроль: x на 252 сессии склада раньше, маска K1e).
Варианты только для проверок (`CHK`, не записываются): u1l — без квадратов (λ_Q = ∞), u1big — λ_Q = 1e12.
Публичное API: `VARS`, `CHK`, `OUT`, `A_PATH`, `A_SHA`, `Q2_PATH`, `Q2_SHA`; `spec(var)`; `load_base(D) -> (F_A, ln A_Q2)`; `over_a(D, FA, lnT) -> dict`; `load() -> dict`;
`trans_ln(Dr) -> ndarray` (ln A пути W6-Q2 над S-RCK на кадре Dr, для синтетики); `walk(D, var, pool=None) -> list`; `assemble(D, var, parts) -> DataFrame`; `run(var)` — только после регистрации.
Запуск: python3 -W ignore -m models_v2.s18.wu_walk --run wu1|wu1c|wu1t|wu1e (после «зарегистрировано»)"""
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
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import wq_walk as Q  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W8/U"
A_PATH = WKD.ROOT / "data/regen/harj_struct/W1/A/W1-A1.parquet"
A_SHA = "6dc5a72b6c9ac0bd64b507dcdfdd1e1f51100ba8c383139ace6bf8e6b5a82c65"
Q2_PATH = WKD.ROOT / "data/regen/harj_struct/W6/Q/W6-Q2.parquet"
Q2_SHA = "7f744becc09cf13ddad4e85908d4d66dab24bfd72fa8b2bf35fdfe112eb19e87"
NP = WK.NP
INF = np.inf
LAM = (QM.LAM_L, QM.LAM_Q)
VARS = {
    "wu1": dict(id="W8-U1", z="main", fit="ln", quad="scale", lam=LAM),
    "wu1c": dict(id="W8-U1c", z="main", fit="const", quad="off", lam=None),
    "wu1t": dict(id="W8-U1t", z="main", fit="trans", quad=None, lam=None),
    "wu1e": dict(id="W8-U1e", z="shift", fit="ln", quad="scale", lam=LAM),
}
CHK = {
    "u1l": dict(z="main", fit="ln", quad="off", lam=(QM.LAM_L, INF)),
    "u1big": dict(z="main", fit="ln", quad="scale", lam=(QM.LAM_L, 1e12)),
}
ZKEY = {"main": "wk1a", "shift": "wk1e"}       # ряд K с той же маской — для `wk_walk.assemble`


def spec(var: str) -> dict:
    v = VARS.get(var) or CHK.get(var)
    if v is None:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS) + sorted(CHK)))
    return v


def load_base(D: dict, check: bool = True) -> tuple:
    """(F_A, ln A_Q2) на датах D: W1-A1 (d, t_plus, F, refit_R — без rv) и W6-Q2 (d, t_plus, F, lnA — без rv); отказ при расхождении sha, дат, F ≤ 0, refit_R вне [месяц d; d], F_Q2 ≠ S-RCK·exp(lnA)."""
    if check and (WFD.sha_file(A_PATH) != A_SHA or WFD.sha_file(Q2_PATH) != Q2_SHA):
        raise SystemExit("sha256 W1-A1 или W6-Q2 ≠ зафиксированному — отказ")
    a = pd.read_parquet(A_PATH, columns=["d", "t_plus", "F", "refit_R"])
    q = pd.read_parquet(Q2_PATH, columns=["d", "t_plus", "F", "lnA"])
    for nm, f in (("W1-A1", a), ("W6-Q2", q)):
        if len(f) != len(D["d"]) or not (np.array_equal(f["d"].to_numpy("datetime64[ns]"), D["d"]) and np.array_equal(f["t_plus"].to_numpy("datetime64[ns]"), D["tp"])):
            raise SystemExit("%s: d, t_plus ≠ rck побитно — отказ" % nm)
    FA = a["F"].to_numpy(float)
    if not (np.isfinite(FA).all() and (FA > 0).all()):
        raise SystemExit("F_A не конечен или ≤ 0 — отказ (подстановок нет, Д4)")
    d, rf = pd.DatetimeIndex(a["d"]), pd.DatetimeIndex(a["refit_R"])
    if not ((rf <= d).all() and ((rf.year == d.year) & (rf.month == d.month)).all()):
        raise SystemExit("W1-A1: дата переоценки R не в месяце d или позже d — отказ")
    lnT = q["lnA"].to_numpy(float)
    if q["F"].to_numpy(float).tobytes() != (D["F0"] * np.exp(lnT)).tobytes():
        raise SystemExit("W6-Q2: F ≠ S-RCK·exp(lnA) побитно — отказ")
    return FA, lnT


def over_a(D: dict, FA: np.ndarray, lnT: np.ndarray) -> dict:
    """Кадр прохода над A: F0 := F_A (опора), FR — S-RCK (только справочно и для переноса), lnT — ln A переносимой W6-Q2."""
    return dict(D, F0=np.asarray(FA, float), FR=D["F0"], lnT=np.asarray(lnT, float))


def load() -> dict:
    if not WKD.OUT.exists():
        raise SystemExit("нет склада %s (W3-K) — отказ" % WKD.OUT)
    D = WK.load(st=WKD.load(WKD.OUT))
    return over_a(D, *load_base(D))


def trans_ln(Dr: dict) -> np.ndarray:
    """ln A пути W6-Q2 (`wq_walk.walk(Dr, "wq2")`, опора Dr["F0"] = S-RCK) по всем датам; 0 до включения и в маске. На реальных данных — сохранённый lnA W6-Q2 (не пересчитывается)."""
    out = np.zeros(len(Dr["d"]))
    for a, b, r in Q.walk(Dr, "wq2"):
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def _fit(v: dict, QT: np.ndarray, UT: np.ndarray) -> np.ndarray:
    if v["fit"] == "ln":
        return QM.fit_ln(QT, np.log(UT), QM.lam_vec(*v["lam"], QT.shape[1]))
    raise SystemExit("вид подгонки %r ∉ ln" % v["fit"])


def walk(D: dict, var: str, pool=None) -> list:
    """[(a, b, res)] по месяцам, как `wq_walk.walk`, опора D["F0"] = F_A. pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ."""
    v = spec(var)
    x, U = D["x"], D["rv"] / D["F0"]
    Z, mask = D["Z"][v["z"]], D["masks"][v["z"]]
    pool = pool or (lambda a: RL.pool_of("CK", None, x, a))
    pos, out = YA.month_starts(x["d"]), []
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        R = np.arange(a, b)
        okR = ~mask[R]
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, k=np.nan, p=np.full(NP, np.nan), nclip=0, nzclip=0, lnA=None, sha="")
        if res["active"]:
            T = P[~mask[P]]
            XT, XR = M.std(Z[T], Z[R[okR]])
            lnA = np.zeros(len(R))
            if v["fit"] == "trans":          # перенос готовой поправки W6-Q2 (над S-RCK): без подгонки и без калибровки к F_A
                lnA[okR], th, k, nclip = D["lnT"][R[okR]], np.zeros(0), np.nan, 0
            elif v["fit"] == "const":        # форма выключена: h ≡ 0, ln A = k_T = ln mean_T U
                lnA[okR], k, nclip = M.calibrate(np.zeros(len(T)), U[T], np.zeros(int(okR.sum())))
                th = np.zeros(0)
            else:
                QT, QR = W.design(XT, XR, v["quad"])
                th = _fit(v, QT, U[T])
                lnA[okR], k, nclip = M.calibrate(QT @ th, U[T], QR @ th)
            res.update(nT=len(T), k=k, p=np.pad(th, (0, NP - len(th)), constant_values=np.nan), nclip=nclip,
                       nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA, sha=WK._sha(T, XT, XR))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """Сборка `wk_walk.assemble`: F = F_A·exp(ln A) на обученных строках, иначе F_A копией (ветка); колонка F_A — опора."""
    df = WK.assemble(D, ZKEY[spec(var)["z"]], parts)
    df["F_A"] = D["F0"][: len(df)]
    return df


def run(var: str) -> pd.DataFrame:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s (варианты проверок не записываются)" % (var, sorted(VARS)))
    REG.require("U", VARS[var]["id"])
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = load()
    df = assemble(D, var, walk(D, var))
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, строк маски %d, строк с обрезкой формы %d" % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()),
                                                                                          int(df["masked"].sum()), int(df.groupby("refit")["nclip"].first().sum())))
    return df


def main(argv) -> int:
    if "--run" in argv:
        i = argv.index("--run") + 1
        run(argv[i] if i < len(argv) else "")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
