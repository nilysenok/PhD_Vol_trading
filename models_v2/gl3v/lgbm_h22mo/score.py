"""Счёт H22-70 на dev: среда слоёв и базы (`lgbm_h22bag.score.build_world`, импорт), ряды BAG / BAGM / контроль «только F3» по сохранённым обучениям, одиночные реализации, половины, полный набор, K1.

Слои — `lgbm_h22n.ens.layered`: параметры слоёв оцениваются PIT заново на каждом входном ряде (на день d — пары с t⁺ ≤ d). Только dev (`define.check_cut`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import score as SC, store
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22mo import define as DM, member as MB
from models_v2.gl3v.lgbm_h22n import ens, panel

FAM = {"MON": ("BAGM", 0.0), "F3": ("BAGFo", 1.0)}  # член → (имя версии, вес F3)
KNOWN = {"ENS.K": 0.434424, "BAG": 0.459742, "MON.only": 0.426707, "F3.only": 0.521731, "MON.full": 0.407841}  # ответы: В17-BAG, диагностика В19-SV22 (просмотр до листа)
TOL = 5e-7


def pre_of(rd: MB.Reader, member: str, bs) -> tuple:
    """(ряд до слоёв, {зерно: ряд зерна}) версии «только член»: вес другого члена 0; другой член не читается."""
    f, per = rd.member(member, bs)
    w3 = FAM[member][1]
    mk = lambda x: DM.pre_mix(x if member == "F3" else None, x if member == "MON" else None, w3)  # noqa: E731
    return mk(f), {s: mk(v) for s, v in per.items()}


def add_only(e, S: dict, rd: MB.Reader, member: str, name: str, bs, seeds_too: bool = True) -> None:
    """S[name.ALL] и (seeds_too) S[name.ALL.s]: версия «только член» по bs под слоями (слои оцениваются заново на этом ряде)."""
    f, per = pre_of(rd, member, bs)
    S[f"{name}.ALL"] = ens.layered(e, f)
    for s, v in (per.items() if seeds_too else ()):
        S[f"{name}.ALL.{s}"] = ens.layered(e, v)


def add_bag(e, S: dict, rd: MB.Reader, name: str, bs, seeds_too: bool = False) -> None:
    """S[name.ALL] — ансамбль ½ F3 × ½ MON, усреднённых по bs (определение BAG); при seeds_too — ещё по зёрнам."""
    f3, f3s = rd.member("F3", bs)
    mon, mons = rd.member("MON", bs)
    S[f"{name}.ALL"] = SC.ensemble(e, f3, mon)
    if seeds_too:
        for s in DM.SEEDS:
            S[f"{name}.ALL.{s}"] = SC.ensemble(e, f3s[s], mons[s])


def years_m17(D: pd.DataFrame, f: np.ndarray) -> dict:
    return {Y: SC.year_m17(D, f, Y) for Y in DM.YEARS}


def singles(e, rd: MB.Reader, kind: str) -> pd.DataFrame:
    """16 одиночных реализаций b = 1…16: kind ∈ {MON, F3, BAG} (BAG — ансамбль F3_b × MON_b). М17 dev и по годам."""
    D, rows = e.D, []
    for b in DM.B_ALL:
        T: dict = {}
        if kind == "BAG":
            add_bag(e, T, rd, "x", [b])
        else:
            add_only(e, T, rd, kind, "x", [b], False)
        f = T["x.ALL"]
        rows.append({"семья": kind, "b": b, "M17_dev": ens.own_m17(D, f), **{f"M17_{Y}": v for Y, v in years_m17(D, f).items()}})
    return pd.DataFrame(rows)


def flag_columns(A: pd.DataFrame, ref_bag: pd.DataFrame) -> pd.DataFrame:
    """Флаги: лучше медианы одиночных BAG (строго); «плохо» (А) — год > 1,10 × медианы года у одиночных BAG; (Б) — > 1,10 × медианы года своей семьи; хуже медианы BAG года (без запаса)."""
    A = A.copy()
    A["лучше_медианы_BAG"] = (A["M17_dev"] < ref_bag["M17_dev"].median()).astype(int)
    for Y in DM.YEARS:
        c = f"M17_{Y}"
        A[f"плохо_А_{Y}"] = [int(DM.bad_year(v, ref_bag[c].median())) for v in A[c]]
        A[f"плохо_Б_{Y}"] = [int(DM.bad_year(v, A[c].median())) for v in A[c]]
        A[f"хуже_медианы_BAG_{Y}"] = (A[c] > ref_bag[c].median()).astype(int)
    return A


def build(root, out=store.OUT) -> dict:
    """Все ряды листа по сохранённым обучениям (240 MON + 240 F3 для BAG и контроля). Нет хотя бы одного файла — отказ в `member.load_raw`."""
    w = SC.build_world(root)
    D, S, e = w["D"], w["S"], w["e"]
    DM.check_cut(D)
    pr, _, _, _ = panel.build_matrix(root)
    rd = MB.Reader(SC.Keys(pr, D), panel.data_sha(root), store.code_sha(), out)
    add_bag(e, S, rd, "BAG", DM.B_ALL, True)
    for m, (name, _) in FAM.items():
        add_only(e, S, rd, m, name, DM.B_ALL)
    add_only(e, S, rd, "MON", "BAGM1", range(1, 9), False)
    add_only(e, S, rd, "MON", "BAGM2", range(9, 17), False)
    S["MONfull.ALL"], S["F3full.ALL"] = ens.layered(e, D["mon"].to_numpy()), ens.layered(e, D["f3"].to_numpy())
    S["BAGK1.ALL"], S["BAGMK1.ALL"] = layer.apply(S["BAG.ALL"], w["g2"]), layer.apply(S["BAGM.ALL"], w["g2"])
    for s in DM.SEEDS:
        S[f"BAGK1.ALL.{s}"], S[f"BAGMK1.ALL.{s}"] = layer.apply(S[f"BAG.ALL.{s}"], w["g2"]), layer.apply(S[f"BAGM.ALL.{s}"], w["g2"])
    one = {k: singles(e, rd, k) for k in ("BAG", "MON", "F3")}
    one = {k: flag_columns(v, one["BAG"]) for k, v in one.items()}
    return {"w": w, "D": D, "S": S, "e": e, "rd": rd, "one": one, "g2": w["g2"]}
