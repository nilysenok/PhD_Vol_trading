"""W14-IT, единственный расчёт на реальной RV (карточка `docs/otchety/harj_struct/IT/CARD.md` разд. 4, 9). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
`compute()` — первым действием `w1_reg.require("IT", "W14-IT1")` (реестр до прогона; пока строки нет в реестре — отказ, расчёта нет; волну W14 подключает инженер); затем `allow_real_it()`, реальные входы со сверкой с `rck` побитно,
контроль `E1.run` (η, α; обязан совпасть с `rck.pi` и `rck.X1_R` побитно), один проход IT (неявный шаг), колонки GT плюс u_q, u_star, u_gt, p_star, pi_next, n_it (−1 — пара не обработана), q_eq_pi, eta_u.
`write()` — `data/regen/harj_struct/W14/IT/W14-IT1.parquet`; существующий выход с иным содержимым — отказ (SystemExit), с тем же — без перезаписи. `check()` — только чтение; n ≠ 2198 или нет регистрации — отчёт (список), не исключение.
Запуск (только после допуска и регистрации — координатор): python3 -W ignore -m models_v2.s18.wit_run --write | --check"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.s15 import de_e1_state as E1
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wgt_core as K
from models_v2.s18 import wit_core as T

ID, N = "W14-IT1", 2198
OUT = K.ROOT / "data/regen/harj_struct/W14/IT"
FILE = OUT / (ID + ".parquet")


def compute() -> pd.DataFrame:
    REG.require("IT", ID)
    T.allow_real_it()
    r = K.inputs_real()
    rk = r["rck"]
    c = E1.run(np.asarray(r["Y"]), r["B"], r["C"], r["s"], r["d"], r["tp"])
    if not (c["pi"] == rk["pi"].to_numpy()).all() or not (c["F"] == rk["X1_R"].to_numpy()).all():
        raise SystemExit("контроль E1.run ≠ rck.pi / rck.X1_R побитно — расчёт отказан")
    o = T.pass_(r["Y"], r["B"], r["C"], r["s"], r["d"], r["tp"], r["kappa"], r["on"], c["eta"], c["a0"], c["a1"], "it")
    if not (np.isfinite(o["F"]).all() and (o["F"] > 0).all()):
        raise SystemExit("F IT нечисловой или неположительный — расчёт отказан")
    n_pr = int((o["n_it"] >= 0).sum())
    print("W14-IT1: обработано пар %d; q ≠ π_i у %d; итераций решателя: медиана %d, максимум %d" % (n_pr, int((~o["q_eq_pi"][o["n_it"] >= 0]).sum()), int(np.median(o["n_it"][o["n_it"] >= 0])), int(o["n_it"].max())))
    cols = {k: o[k] for k in ("pi", "pi0", "pi1", "a0", "a1", "eta", "X", "F", "g", "step", "n_new", "u_q", "u_star", "u_gt", "p_star", "pi_next", "n_it", "q_eq_pi", "eta_u")}
    return pd.DataFrame(dict(d=r["d"], t_plus=r["tp"], rv=np.asarray(r["Y"]), B=r["B"], C=r["C"], kappa=r["kappa"], on=r["on"], **cols, pi_ctrl=rk["pi"].to_numpy(float), F_ctrl=rk["F"].to_numpy(float)))


def _equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        return True
    except AssertionError:
        return False


def write() -> None:
    df = compute()
    if FILE.exists():
        if not _equal(pd.read_parquet(FILE), df):
            raise SystemExit("%s существует и отличается от пересчёта — перезапись отказана" % FILE.name)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FILE, index=False)


def check() -> list:
    if not FILE.exists():
        return ["нет %s" % FILE.name]
    got = pd.read_parquet(FILE)
    if len(got) != N:
        return ["n = %d ≠ %d" % (len(got), N)]
    try:
        df = compute()
    except SystemExit as e:
        return ["пересчёт отказан: %s" % e]
    bad = [] if _equal(got, df) else ["выход ≠ пересчёту"]
    pr = got["n_it"].to_numpy() >= 0
    bad += [] if int(pr.sum()) == N - 1 and bool(got["q_eq_pi"].to_numpy()[pr].all()) else ["q_eq_pi не у всех %d обработанных пар" % (N - 1)]
    rk = pd.read_parquet(K.RCK, columns=["d", "t_plus", "rv", "pi", "F"])
    for a, b in (("d", "d"), ("t_plus", "t_plus"), ("rv", "rv"), ("pi_ctrl", "pi"), ("F_ctrl", "F")):
        bad += [] if (got[a].to_numpy("datetime64[ns]" if a in ("d", "t_plus") else float) == rk[b].to_numpy("datetime64[ns]" if a in ("d", "t_plus") else float)).all() else ["%s ≠ rck.%s" % (a, b)]
    return bad + ([] if np.isfinite(got["F"]).all() and (got["F"] > 0).all() else ["F ≤ 0 или нечисловой"])


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
        print("W14-IT1: записан %s" % FILE)
    elif "--check" in sys.argv:
        b = check()
        print("wit_run --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
