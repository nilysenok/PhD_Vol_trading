"""Сверки пакета: (1) М17 по файлам потерь = числа ворот до шести знаков (чтение А) и чтение Б; второй путь — `lgbm_nhc.chtenie.m17` по ряду;
(2) ключи рядов против рядов HAR-J K14 на тех же датах (расхождения списком). HAR-J — только чтение."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.lgbm_nhc import chtenie
from models_v2.gl3v.lgbm_nhry import build, losses, spec


def _route2(m: dict, key: str, reading: str) -> float:
    """М17 по ряду функцией `chtenie.m17` (не по файлу потерь); h5 — по столбцам зёрен (потеря строки = среднее потерь зёрен)."""
    win = "full" if key.startswith("full") else "t2019"
    if m["seeds"] is None:
        return chtenie.m17(m["ser"], reading, win, "tp")["m17"]
    w = m["seeds"].pivot(index=["ticker", "date"], columns="seed", values="f")
    w.columns = [f"s{c}" for c in w.columns]
    d = m["ser"][["ticker", "date", "tp", "rv"]].merge(w.reset_index(), on=["ticker", "date"], validate="one_to_one")
    return chtenie.m17(d, reading, win, "tp", tuple(w.columns))["m17"]


def numbers(made: dict) -> list:
    """Строки сверки: ключ файла, версия, М17 из потерь (А, Б), М17 по ряду (А), записанное, ок (равны до 6 знаков)."""
    rows = []
    for key, m in made.items():
        h, win, ver, rec = spec.GATES[build.KEYS[key]]
        a, b = losses.m17(m["pot"], "A"), losses.m17(m["pot"], "B")
        a2 = _route2(m, key, "A")
        row = {"key": key, "versiya": ver, "h": h, "m17_A": a, "m17_B": b, "m17_A_ryad": a2, "zapisano": rec, "n": int(m["pot"]["v_m17"].sum())}
        row["ok"] = round(a, 6) == rec and abs(a - a2) < 1e-12
        if key.startswith("full"):
            row["zapisano_B"] = spec.GATES_B[build.KEYS[key]]
            row["ok"] = row["ok"] and round(b, 6) == row["zapisano_B"]
        if key.startswith("T2019"):
            row["val18"] = losses.m17(m["pot"], "A", "v_val18") if m["pot"]["v_val18"].any() else float("nan")
        rows.append(row)
    return rows


def load_made() -> dict:
    """Пакет из файлов каталога данных (то, что увидит потребитель)."""
    made = {}
    for key in build.KEYS:
        n = build.file_names(key)
        made[key] = {p: (pd.read_parquet(spec.OUT / f"{f}.parquet") if p in n else None) for p, f in n.items()}
        made[key].setdefault("seeds", None)
    return made


def _harj_name(key: str) -> str:
    h = spec.GATES[build.KEYS[key]][0]
    return f"{spec.HJ}_{'T2019_' if key.startswith('T2019') else ''}h{h}.parquet"


def keys_harj(made: dict) -> list:
    """По файлу: строк у нас / у HAR-J, только у нас, только у HAR-J, число разных `tp` на общих ключах; `diff` — полный список расхождений (ticker, date, side, key)."""
    out = []
    for key, m in made.items():
        hj = spec.read(spec.HARJ / _harj_name(key), columns=["ticker", "date", "tp"] + (["rol"] if key.startswith("T2019") else []))
        mine = m["ser"][["ticker", "date", "tp"]]
        j = mine.merge(hj, on=["ticker", "date"], how="outer", suffixes=("", "_hj"), indicator=True)
        only_l, only_h = j[j["_merge"] == "left_only"], j[j["_merge"] == "right_only"]
        both = j[j["_merge"] == "both"]
        diff = pd.concat([only_l.assign(side="только наши"), only_h.assign(side="только HAR-J")])[["ticker", "date", "side"]].assign(key=key)
        out.append({"key": key, "n_lgbm": len(mine), "n_harj": len(hj), "only_lgbm": len(only_l), "only_harj": len(only_h), "tp_diff": int((both["tp"] != both["tp_hj"]).sum()), "diff": diff})
    return out


def harj_numbers() -> dict:
    """М17 новой HAR-J K14 по её файлам потерь (чтение А): {(h, 'full'|'T2019'): число}; сверка с её запиской — до шести знаков (HAR-J только чтение)."""
    out = {}
    for h in (1, 5, 22):
        for win in ("full", "T2019"):
            d = spec.read(spec.HARJ / f"{spec.HJ}_POTERI_{win}_h{h}.parquet")
            out[(h, win)] = losses.m17(d)
    return out


HJ_RECORDED = {(1, "full"): 0.482459, (5, "full"): 0.729579, (22, "full"): 0.901400, (1, "T2019"): 0.298536, (5, "T2019"): 0.407206, (22, "T2019"): 0.462513}


def main() -> int:
    made = load_made()
    res = numbers(made)
    hj = harj_numbers()
    for k, v in hj.items():
        print(f"{'ок ' if round(v, 6) == HJ_RECORDED[k] else 'НЕТ'} HAR-J K14 h{k[0]} {k[1]}: {v:.6f} / {HJ_RECORDED[k]:.6f}")
    if any(round(v, 6) != HJ_RECORDED[k] for k, v in hj.items()):
        return 1
    for r in res:
        print(f"{'ок ' if r['ok'] else 'НЕТ'} {r['key']:12s} {r['versiya']:16s} А {r['m17_A']:.6f} (записано {r['zapisano']:.6f}; по ряду {r['m17_A_ryad']:.6f}); Б {r['m17_B']:.6f}")
    ks = keys_harj(made)
    for k in ks:
        print(f"ключи {k['key']:12s} у нас {k['n_lgbm']} у HAR-J {k['n_harj']} только у нас {k['only_lgbm']} только у HAR-J {k['only_harj']} разный tp {k['tp_diff']}")
    return 0 if all(r["ok"] for r in res) else 1
