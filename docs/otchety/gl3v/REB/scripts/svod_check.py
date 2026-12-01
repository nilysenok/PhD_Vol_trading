"""REB G6: SVOD/TSELI.csv и COVERAGE/STATUSY.csv против пересобранных М17 full (свои ключи, рекомендованная версия).

Источник статусов цели и завершения горизонта — `COVERAGE/STATUSY.csv` (генератор `cov/status.py`: цель достигнута = М17 full рекомендованной ≤ цели).
`SVOD/STATUSY.csv` — ручной вход SVOD (ход конвейера, статус проверки), статусов цели не задаёт (`SVOD/README.md`, `REB/RASSL_T19.md`): сверка с ним давала ложные расхождения."""
import re
import sys

import pandas as pd

import reb_ctx as X
import reb_lib as L

STATUSY = "COVERAGE/STATUSY.csv"
MAP = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Гибрид": "Гибрид"}


def printed_status_reached(status: str) -> bool:
    """Статус `COVERAGE/STATUSY.csv`: «горизонт завершён, цель достигнута» / «…, цель не достигнута»; иное слово — ошибка, а не «не достигнута»."""
    if "цель не достигнута" in status:
        return False
    if "цель достигнута" in status:
        return True
    raise ValueError(f"неизвестный статус цели: {status!r}")


def main():
    x = X.compute()
    ts = pd.read_csv(L.GL + "SVOD/TSELI.csv", dtype=str)
    st = pd.read_csv(L.GL + STATUSY, dtype=str, keep_default_na=False)
    rows = []
    for _, r in ts.iterrows():
        m, h = r["модель"], int(r["h"])
        if m not in MAP:
            continue
        tgt = float(r["цель Ж-312"].replace(",", "."))
        v = x.m17_own[(m, h)]
        s = st[(st["модель"] == m) & (st["h"].astype(int) == h)].iloc[0]
        reached = v <= tgt
        printed_reached = printed_status_reached(s["статус"])
        ok_stat = reached == printed_reached
        txt = s["основание"]
        nums = [float(a.replace(",", ".")) for a in re.findall(r"М17(?: full)?\s*(0[,.]\d+|1[,.]\d+)", txt)]
        rows.append({"модель": m, "h": h, "цель": tgt, "М17 свои ключи": v, "достигнута (пересчёт)": reached,
                     "статус в STATUSY": s["статус"], "согласовано": ok_stat, "числа М17 в тексте": nums})
    d = pd.DataFrame(rows)
    bad = d[~d["согласовано"]]
    print("строк TSELI %d (с целью: %d), расхождений %d" % (len(ts), len(d), len(bad)))
    print(d.to_string())
    if "--write" in sys.argv:
        d.to_csv(L.REB + "SVOD_CHECK.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
