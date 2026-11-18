"""W13-GT, единственный расчёт на реальной RV (карточка `docs/otchety/harj_struct/GT/CARD.md` разд. 4, 6, 10). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
`compute()` — первым действием `w1_reg.require("GT", "W13-GT1")` (реестр до прогона; пока строки нет в реестре — отказ, расчёта нет); затем `allow_real_g()`, реальные входы со сверкой с `rck` побитно,
контроль `E1.run` (η, α; обязан совпасть с `rck.pi` побитно), проход GT (сигнал g по выпущенному F_j), колонки по карточке разд. 6.
`write()` — `data/regen/harj_struct/W13/GT/W13-GT1.parquet`; существующий выход с иным содержимым — отказ (SystemExit), с тем же — без перезаписи. `check()` — только чтение: файл есть, n = 2198, d / t_plus / rv и pi_ctrl, F_ctrl = `rck` побитно, F > 0 и конечен.
Запуск (только после допуска и регистрации — координатор): python3 -W ignore -m models_v2.s18.wgt_run --write | --check"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.s15 import de_e1_state as E1
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wgt_core as K

ID, N = "W13-GT1", 2198
OUT = K.ROOT / "data/regen/harj_struct/W13/GT"
FILE = OUT / (ID + ".parquet")


def compute() -> pd.DataFrame:
    REG.require("GT", ID)
    K.allow_real_g()
    r = K.inputs_real()
    rk = r["rck"]
    c = E1.run(np.asarray(r["Y"]), r["B"], r["C"], r["s"], r["d"], r["tp"])
    if not (c["pi"] == rk["pi"].to_numpy()).all() or not (c["F"] == rk["X1_R"].to_numpy()).all():
        raise SystemExit("контроль E1.run ≠ rck.pi / rck.X1_R побитно — расчёт отказан")
    o = K.pass_(r["Y"], r["B"], r["C"], r["s"], r["d"], r["tp"], r["kappa"], r["on"], c["eta"], c["a0"], c["a1"], "g")
    if not (np.isfinite(o["F"]).all() and (o["F"] > 0).all()):
        raise SystemExit("F GT нечисловой или неположительный — расчёт отказан")
    return pd.DataFrame(dict(d=r["d"], t_plus=r["tp"], rv=np.asarray(r["Y"]), B=r["B"], C=r["C"], kappa=r["kappa"], on=r["on"], pi=o["pi"], pi0=o["pi0"], pi1=o["pi1"], a0=o["a0"], a1=o["a1"], eta=o["eta"],
                             X=o["X"], F=o["F"], g=o["g"], step=o["step"], n_new=o["n_new"], pi_ctrl=rk["pi"].to_numpy(float), F_ctrl=rk["F"].to_numpy(float)))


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
    df = compute()
    if not FILE.exists():
        return ["нет %s" % FILE.name]
    got = pd.read_parquet(FILE)
    bad = [] if len(got) == N else ["n = %d ≠ %d" % (len(got), N)]
    bad += [] if _equal(got, df) else ["выход ≠ пересчёту"]
    if len(got) != len(df):
        return bad
    rk =pd.read_parquet(K.RCK, columns=["d", "t_plus", "rv", "pi", "F"])
    for a, b in (("d", "d"), ("t_plus", "t_plus"), ("rv", "rv"), ("pi_ctrl", "pi"), ("F_ctrl", "F")):
        bad += [] if (got[a].to_numpy("datetime64[ns]" if a in ("d", "t_plus") else float) == rk[b].to_numpy("datetime64[ns]" if a in ("d", "t_plus") else float)).all() else ["%s ≠ rck.%s" % (a, b)]
    return bad + ([] if np.isfinite(got["F"]).all() and (got["F"] > 0).all() else ["F ≤ 0 или нечисловой"])


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
        print("W13-GT1: записан %s" % FILE)
    elif "--check" in sys.argv:
        b = check()
        print("wgt_run --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
