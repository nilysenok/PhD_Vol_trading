"""Дополнение 04.12 (круг 2), после счёта: гейты G17–G23 (читают csv и md этого каталога, печатают доказательство). Числа ANALYST — независимый расчёт свежего аналитика (`docs/plany/xgb/cikly/K2_spec.md`,
скрипты вне репозитория): сверка, не источник текста. Ничего не пишут."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common.data import ROOT
from . import spec_facts, spec_md2

DIR = ROOT / "docs/plany/xgb/spec"
ANALYST = {  # h: (КЛ правила (24), М17 full исходная + КЛ правила, М17 full исходная + КЛ1, разница % текущей к исходной + правило, p двусторонний, М17 текущая без КЛ)
    1: ("KL2", 0.3678, 0.3666, 0.21, 0.8533, 0.4157), 5: ("KL4", 0.8056, 0.7552, -22.70, 0.1467, None), 22: ("KL0", 1.0798, 0.8753, -2.30, 0.2177, None)}
ANALYST_Y = {("cur", 5): (-1.68, 0.62), ("cur", 22): (17.83, 1.45), ("orig", 5): (45.04, 21.81)}  # разница к точной HAR-J: full, без 2022 (%)
MD_FILES = ("SPEC_SRAVNENIE.md", "KLYUCH_CHISLA.md", "OTCHET.md")


def holm_independent(p: list, m: int = 3) -> list:
    """Холм без `common.stats.holm`: сортировка, (m − i)·p, накопленный максимум, потолок 1."""
    o = sorted(range(len(p)), key=lambda i: p[i])
    out, run = [0.0] * len(p), 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def g17(T: dict) -> list:
    R, C = T["S6_KAL_RYADY"], T["S6_KAL_PARA"]
    out = []
    for h, (kl, m_rule, m_kl1, rel, p2, m_raw) in ANALYST.items():
        r = R[R["h"] == h].set_index("row_id")
        c = C[(C["h"] == h) & (C["window"] == "full") & (C["cmp_id"] == "cur_vs_orig_rule")].iloc[0]
        out += [(r.loc["orig_rule", "kl"] == kl and round(r.loc["orig_rule", "M17_full"], 4) == m_rule, f"h{h}: правило (24) выбрало {r.loc['orig_rule', 'kl']} (аналитик {kl}), М17 {r.loc['orig_rule', 'M17_full']:.4f} (аналитик {m_rule})"),
                (round(r.loc["orig_kl1", "M17_full"], 4) == m_kl1, f"h{h}: исходная + КЛ1 {r.loc['orig_kl1', 'M17_full']:.4f} (аналитик {m_kl1})"),
                (abs(c.rel_pct - rel) < 0.006 and abs(c.p_two - p2) < 5e-5, f"h{h}: разница к исходной + правило {c.rel_pct:+.2f} % (аналитик {rel:+.2f}), p двуст. {c.p_two:.4f} (аналитик {p2})")]
        if m_raw:
            out.append((round(r.loc["cur_raw", "M17_full"], 4) == m_raw, f"h{h}: текущая без КЛ {r.loc['cur_raw', 'M17_full']:.4f} (аналитик {m_raw})"))
    out.append((float(R["recal_diff"].max()) < 1e-9, f"текущая из сырого ряда проектной КЛ на обрезанной панели = ряд версии: макс. |Δ М17| {R['recal_diff'].max():.1e}"))
    cur = T["S2_ITOG"].set_index(["spec", "h"])["M17"]
    out.append((all(abs(R[(R["h"] == h) & (R["row_id"] == "cur")]["M17_full"].iloc[0] - cur[("cur", h)]) < 1e-12 for h in (1, 5, 22)), "М17 текущей в S6_KAL_RYADY = S2_ITOG"))
    return out


def g18(T: dict) -> list:
    P, C = T["S4_PARA"], T["S6_KAL_PARA"]
    out = []
    for name, df, keys in (("S4_PARA", P[(P["cur_spec"] == "cur") & (P["scope"] == "общие строки")], ["window"]), ("S6_KAL_PARA", C, ["cmp_id", "window"])):
        bad = 0
        for _, g in df.groupby(keys):
            bad += int(not np.allclose(g["p_holm"].to_numpy(float), holm_independent(g["p_one"].tolist()), rtol=0, atol=1e-12))
        out.append((bad == 0 and len(df) > 0, f"{name}: p Холма (m = 3) = независимый пересчёт, групп с расхождением {bad}"))
    h5 = P[(P["h"] == 5) & (P["cur_spec"] == "cur") & (P["scope"] == "общие строки") & (P["window"] == "full")].iloc[0]
    out.append((abs(h5.p_one - 0.0468) < 5e-5 and abs(h5.p_holm - 0.0936) < 5e-5 and h5.p_holm >= h5.p_one, f"S4_PARA h5 full: p {h5.p_one:.4f} → Холм {h5.p_holm:.4f} (аналитик 0,0468 → 0,094)"))
    return out


def g19(T: dict) -> list:
    D, out = T["S7_BEZ2022"], []
    for (k, h), (full, no22) in ANALYST_Y.items():
        a = D[(D["spec"] == k) & (D["h"] == h)].set_index("window")["rel_pct"]
        out.append((abs(a["full"] - full) < 0.006 and abs(a["без 2022"] - no22) < 0.006, f"{k} h{h}: full {a['full']:+.2f} % (аналитик {full:+.2f}), без 2022 {a['без 2022']:+.2f} % (аналитик {no22:+.2f})"))
    x = D[(D["spec"] == "cur") & (D["h"] == 5) & (D["window"] == "без 2022")].iloc[0]
    out.append((abs(x.p_one - 0.805) < 5e-4, f"cur h5 без 2022: p (XGB лучше) {x.p_one:.4f} (аналитик 0,805)"))
    out.append((int(D[D["window"] == "без 2022"]["n_rows"].max()) < int(D[D["window"] == "full"]["n_rows"].min()), "окно «без 2022» короче full (год исключён)"))
    return out


def g20(T: dict) -> list:
    u, o = T["S_UTECHKI"], T["S_OTBOR"]
    return [(len(u) >= 6 and (u["verified"] == "да").all() and u["source"].str.contains(":").all(), f"S_UTECHKI: фактов {len(u)}, проверено да у всех, источники с номерами строк"),
            (len(o) >= 5 and (o["verified"] == "да").all() and ~o["source"].str.contains("не найдено").any(), f"S_OTBOR: фактов {len(o)}, проверено да у всех"),
            (spec_facts.NEUTRAL in (DIR / "SPEC_SRAVNENIE.md").read_text(encoding="utf-8"), "нейтральный вывод про особенности исходного ряда есть в SPEC_SRAVNENIE.md")]


def g21(T: dict) -> list:
    from . import spec_tables as ST
    tgt, src = ST.targets_vs_harj()
    c = T["S_CELI"]
    ok = all(r.target_pct == tgt[int(r.h)] and r.target_source == src for r in c.itertuples())
    cu = c[c["spec"] == "cur"].set_index("h")
    return [(ok and len(c) == 6, f"цели = документ ({src}): {[tgt[h] for h in (1, 5, 22)]}"),
            (abs(cu.loc[5, "full_rel_pct"] + 1.68) < 0.006 and abs(cu.loc[22, "full_rel_pct"] - 17.83) < 0.006, f"расчёт текущей против точной R14: h5 {cu.loc[5, 'full_rel_pct']:+.2f} %, h22 {cu.loc[22, 'full_rel_pct']:+.2f} %"),
            (abs(cu.loc[5, "no2022_rel_pct"] - 0.62) < 0.006 and abs(cu.loc[22, "no2022_rel_pct"] - 1.45) < 0.006, f"без 2022: h5 {cu.loc[5, 'no2022_rel_pct']:+.2f} %, h22 {cu.loc[22, 'no2022_rel_pct']:+.2f} %")]


def g22(T: dict) -> list:
    d, live = T["VHODY_SHA"], spec_facts.vhody()
    diff = spec_facts.sha_diff(d, live)
    need = {"цели", "манифест FIX", "STUPENI", "печатный ряд", "params"}
    return [(not diff, f"sha входов: файлов {len(d)}, расхождений {len(diff)} {diff}"), (need <= set(d["group"]) and d["sha256"].str.len().eq(64).all(), f"группы входов {sorted(set(d['group']))}")]


def g23(T: dict) -> list:
    out = []
    for n in MD_FILES:
        text = (DIR / n).read_text(encoding="utf-8")
        out.append((not spec_md2.scan_significant(text), f"{n}: слова «значим…» нет ({spec_md2.scan_significant(text)[:1]})"))
    p_ge = [(r.window, r.h) for r in T["S6_KAL_PARA"].itertuples() if r.p_holm >= spec_md2.ALPHA]
    out.append((len(p_ge) > 0, f"есть строки с p Холма ≥ 0,05 ({len(p_ge)}); для них слов о значимости нет"))
    out.append(("заглядыван" in (DIR / "OTCHET.md").read_text(encoding="utf-8").lower(), "OTCHET.md называет особенности исходного ряда (заглядывание вперёд)"))
    return out


GATES = {"G17": g17, "G18": g18, "G19": g19, "G20": g20, "G21": g21, "G22": g22, "G23": g23}


def gate(g: str, T: dict) -> int:
    if g not in GATES:
        print(f"неизвестный гейт {g}")
        return 2
    res = GATES[g](T)
    for ok, msg in res:
        print(("ok   " if ok else "FAIL ") + msg)
    return 0 if all(ok for ok, _ in res) else 1
