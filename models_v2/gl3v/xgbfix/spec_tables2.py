"""Дополнение 04.12 (круг 2), после счёта: сборка новых таблиц (csv) — уравнивание калибровки, окно «без 2022», сводка расхождения с целевым документом, факты, sha входов.
Существующие таблицы не меняются (S4_PARA получает только столбец p_holm). Ничего не пишет; запись — `spec_run --write`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import spec_cal as K, spec_calc as C, spec_facts as F, spec_series as SS

HS = SS.HS
CLAIM_RX = r"^- На h5 оба бустинга хуже HAR-J"


def calibration(D: dict) -> dict:
    """S6_KAL_RYADY (ряды: исходная без КЛ / с КЛ1 / с КЛ по правилу (24), текущая, текущая без КЛ), S6_KAL_PARA (текущая против каждой строки исходной, общие строки, Холм m = 3), S6_KAL_PRAVILO (правило (24) на dev)."""
    rows, cmp, dev = [], [], []
    for h in HS:
        r, c, d = K.calibration_tables(h, D["print"][h], D["spec"][("cur", h)], SS.current_raw(h), D["ids"][("cur", h)], SS.SPECS[h][1], SS.tp_of(h))
        rows, cmp, dev = rows + r, cmp + c, dev + d
    cm = pd.DataFrame(cmp)
    cm["p_holm"] = K.holm_groups(cm, ["cmp_id", "window"])
    cm["share_of_raw_pct"] = K.share_of_raw(cm)
    return {"S6_KAL_RYADY": pd.DataFrame(rows), "S6_KAL_PARA": cm, "S6_KAL_PRAVILO": pd.DataFrame(dev)}


def bez2022(D: dict) -> pd.DataFrame:
    """Окна против точной HAR-J R14: full, без 2022, 2022–2025, 2023–2025 для исходной и текущей на трёх h; Холм m = 3 по горизонтам внутри (спецификация, окно)."""
    rows = []
    for k in ("orig", "cur"):
        for h in HS:
            bid, _, fb, _, _ = D["har"][h]["exact"]
            rows += [K.window_row(h, k, D["ids"][(k, h)], D["spec"][(k, h)], fb, w, y, bid) for w, y in K.WIN_HARJ.items()]
    df = pd.DataFrame(rows)
    df["p_holm"] = K.holm_groups(df, ["spec", "window"])
    return df


def celi(S7: pd.DataFrame, tgt: dict, tsrc: str) -> pd.DataFrame:
    """Расхождение с целевым документом: цель «бустинг против HAR-J» (число документа) и расчёт против точной HAR-J R14 (full, без 2022, 2022–2025); разрыв в п. п."""
    doc = F.O.ROOT / "docs/plany/Целевые_значения_глава3.md"
    claim_n = F.O.find_line(doc, CLAIM_RX)
    claim = F.O.lines(doc)[claim_n - 1].lstrip("- ").strip() if claim_n else "не найдено"
    rows = []
    for k in ("orig", "cur"):
        for h in HS:
            x = {w: S7[(S7["spec"] == k) & (S7["h"] == h) & (S7["window"] == w)].iloc[0] for w in K.WIN_HARJ}
            rows.append({"spec": k, "spec_id": x["full"]["spec_id"], "h": h, "target_pct": tgt[h], "target_source": tsrc, "claim": claim, "claim_source": f"{F.O.REL(doc)}:{claim_n}",
                         "full_rel_pct": x["full"]["rel_pct"], "full_p_one": x["full"]["p_one"], "full_p_two": x["full"]["p_two"],
                         "no2022_rel_pct": x["без 2022"]["rel_pct"], "no2022_p_one": x["без 2022"]["p_one"], "no2022_p_two": x["без 2022"]["p_two"],
                         "w2022_2025_rel_pct": x["2022-2025"]["rel_pct"], "gap_full_pp": x["full"]["rel_pct"] - tgt[h]})
    return pd.DataFrame(rows)


def holm_for_para(df: pd.DataFrame) -> pd.DataFrame:
    """S4_PARA: столбец p_holm (m = 3 горизонта) для текущей основной версии на общих строках внутри окна; у остальных строк — NaN."""
    m = (df["cur_spec"] == "cur") & (df["scope"] == "общие строки")
    out = df.copy()
    out["p_holm"] = np.nan
    out.loc[m, "p_holm"] = K.holm_groups(df[m], ["window"])
    return out


def build_extra(D: dict, tgt: dict, tsrc: str) -> dict:
    """Все новые таблицы, кроме S4_PARA."""
    t = calibration(D)
    s7 = bez2022(D)
    return {**t, "S7_BEZ2022": s7, "S_UTECHKI": F.utechki(), "S_OTBOR": F.otbor(), "S_CELI": celi(s7, tgt, tsrc), "VHODY_SHA": F.vhody()}
