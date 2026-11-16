"""W5-P, помесячный проход (карточка `docs/otchety/harj_struct/W5/P/CARD.md`, разд. 4–6): слой над S-RCK, ln F = ln F⁰ + ln A(x), те же даты, вход, пул, T, маска, переоценка, включение 630, калибровка k_T, обрезка h и λ, что у W3-K.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Общий код с W3-K (импорт без правки): `wk_walk.load/build` (F⁰, RV, x, маски, сдвиг 252 сессии), `wk_walk.assemble` (сборка ряда), `wk_model.std/fit_point/calibrate`, `r_loss.pool_of("CK")`, `r_walk.MIN_POOL`, `x1_ya_walk.month_starts`.
Структура `walk` повторяет `wk_walk.walk` построчно; отличие — только матрица формы `design` (квадратичные столбцы) и вид подгонки `dist2`. Отбора λ, блоков и правила «2 из 3» нет. До включения и в строках маски F = F⁰ копией.
Ряды (`VARS`, регистрируются): wp1 — W5-P1 (point, [1, z̃, z̃²] — форма просмотра), wp2 — W5-P2 (dist2, μ = [1, z̃, z̃²]·b, σ постоянна), wp1e — W5-P1e (как W5-P1, x — состояние сессии на 252 сессии склада раньше, маска K1e),
wp1s — W5-P1s (как W5-P1, столбцы z̃² разделены на sd_T(z̃²) — штраф λ в единицах линейных столбцов; отдельный ряд, не замена).
Варианты только для проверок (`CHK`, не регистрируются, `run` их отказывает): quad ∈ {off, zero, center, scale} — вложение в K1a (B2, B3), инвариантность и масштаб штрафа (B10); xs = full — общий код с K1 (B4).
Публичное API: `VARS`, `CHK`, `OUT`; `design(XT, XR, quad)`; `walk(D, var, pool=None) -> list`; `assemble(D, var, parts) -> DataFrame`; `run(var)` — только после регистрации (`w1_reg.require`), отказ при существующем выходе.
Запуск: python3 -W ignore -m models_v2.s18.wp_walk --run wp1|wp2|wp1e"""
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
from models_v2.s18 import wp_model as PM  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W5/P"
NP = WK.NP
VARS = {
    "wp1": dict(id="W5-P1", z="main", fit="point", quad="on", xs=None),
    "wp2": dict(id="W5-P2", z="main", fit="dist2", quad="on", xs="const"),
    "wp1e": dict(id="W5-P1e", z="shift", fit="point", quad="on", xs=None),
    "wp1s": dict(id="W5-P1s", z="main", fit="point", quad="scale", xs=None),     # B10 (б): правило, объявленное до счёта, сработало — масштаб z̃² под штраф, отдельным рядом
}
CHK = {
    "lin": dict(z="main", fit="point", quad="off", xs=None),          # B2: = W3-K1a побитно
    "zero": dict(z="main", fit="point", quad="zero", xs=None),        # B3: z̃² · 0, ≤ 1e-12 к W3-K1a
    "k1": dict(z="main", fit="dist2", quad="off", xs="full"),         # B4: = W3-K1 побитно
    "lin2": dict(z="main", fit="dist2", quad="off", xs="const"),      # B5: σ const, линейное μ
    "c1": dict(z="main", fit="point", quad="center", xs=None),        # B10 (а)
    "c2": dict(z="main", fit="dist2", quad="center", xs="const"),
    "s2": dict(z="main", fit="dist2", quad="scale", xs="const"),
}
ZKEY = {"main": "wk1a", "shift": "wk1e"}       # ряд K с той же маской — для `wk_walk.assemble`


def spec(var: str) -> dict:
    v = VARS.get(var) or CHK.get(var)
    if v is None:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS) + sorted(CHK)))
    return v


def design(XT: np.ndarray, XR: np.ndarray, quad: str) -> tuple:
    """Матрица формы для T и R одним построителем: on — [1, z̃, z̃²] (`wp_model.quad`); off — [1, z̃]; zero — z̃²·0; center — z̃² − mean_T; scale — z̃²/sd_T (ddof 1; sd = 0 → 1)."""
    if quad == "on":
        return PM.quad(XT), PM.quad(XR)
    if quad == "off":
        return XT, XR
    QT, QR = XT[:, 1:] ** 2, XR[:, 1:] ** 2
    if quad == "zero":
        QT, QR = 0.0 * QT, 0.0 * QR
    elif quad == "center":
        mu = QT.mean(axis=0)
        QT, QR = QT - mu, QR - mu
    elif quad == "scale":
        sd = QT.std(axis=0, ddof=1)
        sd = np.where(sd > 0, sd, 1.0)
        QT, QR = QT / sd, QR / sd
    else:
        raise SystemExit("design: quad %r ∉ on, off, zero, center, scale" % quad)
    return np.hstack([XT, QT]), np.hstack([XR, QR])


def _fit(v: dict, QT: np.ndarray, QR: np.ndarray, e: np.ndarray, U: np.ndarray) -> tuple:
    if v["fit"] == "point":
        p = M.fit_point(QT, U)
        return p, M.shape("point", p, QT), M.shape("point", p, QR), p
    sT, sR = (QT[:, :1], QR[:, :1]) if v["xs"] == "const" else (QT, QR)
    p = PM.fit_dist2(QT, sT, e)
    return p, PM.shape("dist2", p, QT, sT), PM.shape("dist2", p, QR, sR), np.concatenate(p)


def walk(D: dict, var: str, pool=None) -> list:
    """[(a, b, res)] по месяцам, как `wk_walk.walk`. pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D — отказ."""
    v = spec(var)
    x, U = D["x"], D["rv"] / D["F0"]
    e, Z, mask = np.log(U), D["Z"][v["z"]], D["masks"][v["z"]]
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
            QT, QR = design(XT, XR, v["quad"])
            _, hT, hR, flat = _fit(v, QT, QR, e[T], U[T])
            lnA = np.zeros(len(R))
            lnA[okR], k, nclip = M.calibrate(hT, U[T], hR)
            if len(flat) > NP:
                raise SystemExit("параметров %d > %d — вариант не для сборки" % (len(flat), NP))
            res.update(nT=len(T), k=k, p=np.pad(flat, (0, NP - len(flat)), constant_values=np.nan), nclip=nclip,
                       nzclip=int(np.sum(np.abs(XR[:, 1:]) >= M.ZCLIP)), lnA=lnA, sha=WK._sha(T, XT, XR))
        out.append((a, b, res))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    return WK.assemble(D, ZKEY[spec(var)["z"]], parts)


def run(var: str) -> pd.DataFrame:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s (варианты проверок не записываются)" % (var, sorted(VARS)))
    REG.require("P", VARS[var]["id"])
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    if not WKD.OUT.exists():
        raise SystemExit("нет склада %s (W3-K) — отказ" % WKD.OUT)
    D = WK.load(st=WKD.load(WKD.OUT))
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
