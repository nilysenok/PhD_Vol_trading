"""L6: параметры подхода A (S5/S6) по годам 2022–2026 и их сжатая запись для таблицы по тикерам.

Источники: 2022–2025 — vyhod/l4/parametry.csv; 2026 — vyhod/l7/parametry_A_varianty.csv, вариант V0 (в L4 у A только
2020–2025). V0 на 2022–2025 обязан совпадать с L4 (sverit_parametry). Ансамбль: до 10 конфигураций на (бумага, год);
позиция — большинство голосов (strategies_walkforward_v4_1.py:352-356 S5, :567-570 S6); в таблицу идут число
конфигураций и главные поля первой (лучшей по обучающему Шарпу), полный состав — l6_parametry.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_vhod as I  # noqa: E402
from a_obshchee import HVOST_GOD  # noqa: E402

F_L4 = I.ROOT / "docs/plany/diap/vyhod/l4/parametry.csv"
F_L7 = I.ROOT / "docs/plany/diap/vyhod/l7/parametry_A_varianty.csv"
GOD_HVOST = HVOST_GOD
CHAST = ("sig", "rm", "ex")
NE_PODBIRAETSYA = "не подбирается в коде хвоста 2026"  # SIGNAL_GRIDS["S5"] = {}, у S6 только окно и dev (strategies_walkforward.py:83-84)


def chitat():
    """(L4 для A за 2022–2025, V0 из L7 за 2022–2026) — обе таблицы с теми же ключами strategy/ticker/test_year."""
    a = pd.read_csv(F_L4)
    a = a[(a["approach"] == "A") & (a["test_year"] >= 2022) & a["strategy"].isin(I.STRAT.values())]
    b = pd.read_csv(F_L7)
    return a, b[b["variant"] == "V0"]


def sverit_parametry(a, b):
    """V0 на 2022–2025 совпадает с L4 по (стратегия, бумага, год) и по составу; всего 170 ключей. → (bad, info)."""
    m = a.merge(b, on=["strategy", "ticker", "test_year"], how="outer", suffixes=("_l4", "_l7"), indicator=True)
    m = m[m["test_year"] < GOD_HVOST]
    sovp = int((m["parametry_json_l4"] == m["parametry_json_l7"]).sum())
    info = [f"параметры: V0 = L4 на 2022–2025: {sovp} из {len(a)}; ключей V0 за {GOD_HVOST}: {int((b['test_year'] == GOD_HVOST).sum())}"]
    return ([] if sovp == len(a) == len(m) else [info[0]]), info


def parametry():
    """170 строк: стратегия, бумага, год, число конфигураций и поля первой (sig_*, rm_*, ex_*), источник, движок
    (V41 — 2022–2025, V4 — хвост 2026)."""
    a, b = chitat()
    p = pd.concat([a.assign(istochnik="L4", dvizhok="V41"), b[b["test_year"] == GOD_HVOST].assign(istochnik="L7 V0", dvizhok="V4")])
    inv = {v: k for k, v in I.STRAT.items()}
    rows = []
    for r in p.sort_values(["strategy", "ticker", "test_year"]).itertuples():
        cfg = json.loads(r.parametry_json)
        row = {"strategiya": inv[r.strategy], "bumaga": r.ticker, "god_testa": int(r.test_year), "chislo_konfiguracij": len(cfg),
               "istochnik": r.istochnik, "dvizhok": r.dvizhok}
        for pref, part in zip(CHAST, cfg[0]):
            row.update({f"{pref}_{k.lstrip('_')}": v for k, v in part.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def kratko(r):
    """Главные поля первой конфигурации одной строки l6_parametry: «2024: 10 конф.; …»."""
    def g(k):
        v = r.get(k)
        return int(v) if isinstance(v, float) and v == v and v == int(v) and k.endswith(("set", "hold", "window")) else v
    if r.get("dvizhok") == "V4":  # хвост 2026: движок V4, другой состав полей (l7_varianty.py:78-95)
        sig = (f"pivot — {NE_PODBIRAETSYA}" if r["strategiya"] == "S5" else
               f"VWAP-окно {g('sig_vwap_window')}, dev {g('sig_dev_mult')}, bias и фильтры — {NE_PODBIRAETSYA}")
        return (f"{int(r['god_testa'])}: {int(r['chislo_konfiguracij'])} конф.; {sig}; "
                f"atr tp {g('rm_tp_mult')} sl {g('rm_sl_mult')}; hold {g('rm_max_hold')}")
    if r["strategiya"] == "S5":
        sig = f"pivot {g('sig_pivot_period')} {g('sig_pivot_type')}, фильтры {g('sig_filter_set')}"
    else:
        sig = f"VWAP-окно {g('sig_vwap_window')}, dev {g('sig_dev_mult')}, bias {g('sig_dir_bias')}, фильтры {g('sig_filter_set')}"
    if g("rm_rm_type") == "atr":
        rm = f"atr tp {g('rm_tp_mult')} sl {g('rm_sl_mult')}"
    elif r["strategiya"] == "S5":
        rm = f"pivot tp {g('rm_tp_target')} sl {g('rm_sl_target')}"
    else:
        rm = f"vwap sl_dev {g('rm_sl_dev')}"
    return f"{int(r['god_testa'])}: {int(r['chislo_konfiguracij'])} конф.; {sig}; {rm}; hold {g('rm_max_hold')}"


def po_bumagam(par, period):
    """{(стратегия, бумага): строка по годам} — для П1 годы 2022–2025, для П2 2022–2026."""
    last = I.P1_END.year if period == "P1" else GOD_HVOST
    p = par[par["god_testa"] <= last]
    return {k: " | ".join(kratko(r) for _, r in g.sort_values("god_testa").iterrows()) for k, g in p.groupby(["strategiya", "bumaga"])}
