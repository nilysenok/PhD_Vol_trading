"""L2: журнал сделок из позиций. Сделка = отрезок ненулевой позиции одного знака; разворот
(+1 → −1 без паузы) = закрытие и открытие, две сделки (mutations.md, разворот).

Результат сделки после комиссии = сумма daily_gross_return отрезка минус комиссия на входе и
на выходе (по правилу stage5_msp.py:176-186: comm·|Δpos| списывается в день изменения позиции;
день разворота делится: comm·|prev| закрываемой сделке, comm·|cur| открываемой).
Сумма результатов всех сделок бумаги = сумма её дневной чистой доходности (проверяется тестом).
"""
import numpy as np
import pandas as pd

from l2_yadro import COMM


def _ticker_parts(tk, g, comm, start_id):
    """Строки частей (trade_id, date, ticker, amount) и сводка сделок одной бумаги."""
    pos = g["position"].values
    gross = g["daily_gross_return"].values
    dates = g["date"].values
    prev = 0.0
    tid, parts, info = start_id - 1, [], {}
    for t in range(len(pos)):
        cur = pos[t]
        flip = np.sign(cur) != np.sign(prev)  # смена знака, включая вход из нуля и выход в ноль
        if cur != 0 and flip:
            tid += 1
            info[tid] = {"ticker": tk, "vhod": dates[t], "vyhod": pd.NaT,
                         "storona": "long" if cur > 0 else "short", "dney": 0}
        if prev != 0 and flip:  # закрытие предыдущей сделки (при развороте — это tid-1)
            old = tid - 1 if cur != 0 else tid
            info[old]["vyhod"] = dates[t]
            parts.append((old, dates[t], tk, -comm * abs(prev)))
        if cur != 0 and flip:
            parts.append((tid, dates[t], tk, -comm * abs(cur)))
        elif cur != 0 and cur != prev:  # докупка/сброс внутри сделки (подход B: масштаб по σ)
            parts.append((tid, dates[t], tk, -comm * abs(cur - prev)))
        if cur != 0:
            parts.append((tid, dates[t], tk, gross[t]))
            info[tid]["dney"] += 1
            info[tid]["posl_den"] = dates[t]  # последний день с позицией
        prev = cur
    return tid, parts, info


def journal(d, comm=COMM):
    """Возвращает (сделки, части): сделки — по строке на сделку, части — вклад по (сделка, дата, бумага)."""
    parts, info, tid = [], {}, 1
    for tk, g in d.sort_values(["ticker", "date"]).groupby("ticker"):
        last, p, inf = _ticker_parts(tk, g.reset_index(drop=True), comm, tid)
        tid = last + 1
        parts += p
        info.update(inf)
    pa = pd.DataFrame(parts, columns=["trade_id", "date", "ticker", "amount"])
    cols = ["ticker", "vhod", "vyhod", "storona", "dney", "posl_den"]
    tr = pd.DataFrame.from_dict(info, orient="index", columns=cols).rename_axis("trade_id")
    tr["rezultat"] = pa.groupby("trade_id")["amount"].sum()
    tr["otkryta"] = tr["vyhod"].isna()
    return tr.reset_index(), pa


def svod_sdelok(st, app, d, tr):
    """Строки сводки: ВСЕГО, по бумагам, по годам входа (год входа = год решения)."""
    c = counts(d, tr)
    n_years = d["date"].dt.year.nunique()
    rows = [{"strategiya": st, "podhod": app, "razrez": "ВСЕГО", "klyuch": "все", "sdelok": c["sdelok_zhurnal"],
             "vhodov_iz_nulya": c["vhodov_iz_nulya"], "razvorotov": c["razvorotov"],
             "sdelok_v_god_na_bumagu": round(c["sdelok_zhurnal"] / n_years / d["ticker"].nunique(), 3),
             "summa_rezultata": round(tr["rezultat"].sum(), 6)}]
    for key, col in (("bumaga", tr["ticker"]), ("god", pd.to_datetime(tr["vhod"]).dt.year)):
        for k, g in tr.groupby(col):
            rows.append({"strategiya": st, "podhod": app, "razrez": key, "klyuch": str(k), "sdelok": len(g),
                         "summa_rezultata": round(g["rezultat"].sum(), 6)})
    return rows


def counts(d, tr):
    """Число сделок тремя определениями: сделки журнала; входы по определению stage5_msp.py:140
    (из нуля в ненулевую, разворот не считается); смены знака позиции (разворот = 1 смена)."""
    entries = changes = reversals = 0
    for _, g in d.sort_values(["ticker", "date"]).groupby("ticker"):
        s = np.sign(g["position"].values)
        entries += int(np.sum((s[1:] != 0) & (s[:-1] == 0)))
        ch = s[1:] != s[:-1]
        changes += int(ch.sum())
        reversals += int(np.sum(ch & (s[1:] != 0) & (s[:-1] != 0)))
    return {"sdelok_zhurnal": len(tr), "vhodov_iz_nulya": entries, "smen_znaka": changes, "razvorotov": reversals}
