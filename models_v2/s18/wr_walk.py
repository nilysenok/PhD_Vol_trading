"""W7-Q2L, запуск абляции квадратов распределительной версии (карточка `docs/otchety/harj_struct/W7/R/CARD.md`, Ж-283 п. 3).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Ряд = вариант `q2l` из `wq_walk.CHK` без изменений: гребень МНК ln U, X = [1, z̃₁..₃], λ_L = 0,25, квадраты выключены; пул, маска, калибровка, обрезка — как W6-Q2. `wq_*` не правятся.
API: `OUT`, `ID`, `build(D)`, `run()` — только после регистрации (`w1_reg.require("R", "W7-Q2L")`), отказ при существующем выходе;
`check()` — только чтение: вложения и PIT на синтетике, сверка записанного ряда (если он есть) с повторным `walk` побитно.
Запуск: python3 -W ignore -m models_v2.s18.wr_walk --run | --check. На реальной RV до регистрации не считается."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_syn as S  # noqa: E402
from models_v2.s18 import wq_walk as Q  # noqa: E402

ID, VAR = "W7-Q2L", "q2l"
OUT = WKD.ROOT / "data/regen/harj_struct/W7/R"
SEED_NULL, SEED_QUAD = 83001, 83002        # вне диапазона допуска Q 52000…52999 и видимых seeds
TOL_BIG, TAUT = 1e-8, 0.01


def _load() -> dict:
    if not WKD.OUT.exists():
        raise SystemExit("нет склада %s (W3-K) — отказ" % WKD.OUT)
    return WK.load(st=WKD.load(WKD.OUT))


def build(D: dict, pool=None) -> pd.DataFrame:
    return Q.assemble(D, VAR, Q.walk(D, VAR, pool))


def _bad_frame(df: pd.DataFrame) -> list:
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    bad = []
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        bad.append("d, t_plus, rv ≠ rck побитно или не %d дат" % WFD.N_D)
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        bad.append("прогноз не конечен или ≤ 0")
    return bad


def run() -> pd.DataFrame:
    REG.require("R", ID)
    f = OUT / (ID + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    df = build(_load())
    bad = _bad_frame(df)
    if bad:
        raise SystemExit("; ".join(bad) + " — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (ID + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, строк маски %d, строк с обрезкой формы %d" % (ID, f.name, int(df.groupby("refit")["active"].first().sum()),
                                                                                      int(df["masked"].sum()), int(df.groupby("refit")["nclip"].first().sum())))
    return df


def _lnA(D: dict, var: str) -> np.ndarray:
    out = np.zeros(len(D["F0"]))
    for a, b, r in Q.walk(D, var):
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def check() -> list:
    """Только чтение. Возвращает список отказов (пусто — OK)."""
    D, bad = _load(), []
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv", "F"])
    e = build(D, pool=lambda a: np.array([], int))
    same = e["F"].to_numpy().tobytes() == ref["F"].to_numpy().tobytes() and all(np.array_equal(e[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv"))
    bad += [] if same else ["пустой пул: F ≠ S-RCK побитно"]
    print("check: пустой пул (реальные входы, без подгонки) → F = S-RCK побитно: %s" % same)
    Dn, Dq = KS.with_rv(D, KS.null(D, SEED_NULL)), KS.with_rv(D, S.quadw(D, SEED_QUAD))
    d = float(np.max(np.abs(_lnA(Dn, "q2big") - _lnA(Dn, VAR))))
    bad += [] if d <= TOL_BIG else ["q2big → q2l: %.2e > %.0e" % (d, TOL_BIG)]
    print("check: нуль seed %d, max |Δ ln A| (λ_Q = 1e12 → q2l) = %.2e (допуск %.0e)" % (SEED_NULL, d, TOL_BIG))
    fq = build(Dq)
    diff = float(np.max(np.abs(np.log(fq["F"].to_numpy() / Q.assemble(Dq, "wq2", Q.walk(Dq, "wq2"))["F"].to_numpy()))))
    bad += [] if diff > TAUT else ["q2l ≈ wq2 на квадратичном мире — вложение слепо"]
    bad += ["синтетика: F не конечен или ≤ 0"] * (not (np.isfinite(fq["F"]).all() and (fq["F"] > 0).all()))
    print("check: квадратичный мир seed %d, max |ln F(q2l)/F(wq2)| = %.3f (> %.2f)" % (SEED_QUAD, diff, TAUT))
    f = OUT / (ID + ".parquet")
    if not f.exists():
        print("check: ряд %s не записан — сверка с повторным walk пропущена" % ID)
        return bad
    saved = pd.read_parquet(f)
    again = build(D)
    same = list(saved.columns) == list(again.columns) and all(saved[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns)
    bad += [] if same else ["записанный ряд ≠ повторный walk побитно"]
    print("check: записанный ряд = повторный walk побитно: %s" % same)
    return bad


def main(argv) -> int:
    if "--run" in argv:
        run()
        return 0
    if "--check" in argv:
        bad = check()
        print("OK" if not bad else "ОТКАЗ: " + "; ".join(bad))
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
