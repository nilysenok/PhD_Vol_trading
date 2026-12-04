"""П. 2 и 3 задания В4-H22R2: MON как член ансамбля с F3 и ансамбли сохранённых рядов LightGBM h22. Только dev, обучений нет.

Таблицы: R3_mon (MON, ансамбль F3 × MON, слои поверх, по зёрнам, без 2020-02…04, гибриды «рынок одного ряда + относительная часть другого»),
R3b_mon_mesyacy (вклад месяцев в выигрыш), R4_ansambli (геометрические средние F3 с каждым сохранённым рядом LightGBM, слои поверх).
Ряды HAR-J, XGBoost, GRU не подмешиваются. Full MON просмотрен ранее (docs/otchety/gl3v/T4/K3/K3_CMP.md) — помечено в строках.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r2_lib as L

M, MR = L.M, L.MR
GWE = (0.0, 0.25, 0.5, 0.75, 1.0)
NOTE_MON = "full MON просмотрен ранее (docs/otchety/gl3v/T4/K3/K3_CMP.md)"
NOT_MODEL = ("T3c2.C1.c2",)  # контроль без модели — в ансамбли не идёт


def gmix(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    return np.exp((1 - w) * np.log(a) + w * np.log(b))


def pit_w(C, a: np.ndarray, b: np.ndarray) -> tuple:
    f, i = L.pit_pick(C, [gmix(a, b, w) for w in GWE])
    return f, np.array(GWE)[i]


def sub_eff(D: pd.DataFrame, f: np.ndarray, base: str, mask: np.ndarray) -> float:
    """Эффект М17 к базе на части строк."""
    q = pd.DataFrame({"t": D["ticker"], "c": M.ql(D["rv"], f), "b": M.ql(D["rv"], D[base])})[mask]
    g = q.groupby("t")[["c", "b"]].mean()
    return float(100 * (1 - g["c"].mean() / g["b"].mean()))


def t_mon(D: pd.DataFrame, C) -> tuple:  # xtask: длинная — линейный перечень строк таблицы
    R = []
    add = lambda *a, **k: R.append(L.row2(C, *a, **k))  # noqa: E731
    f, mon, s3 = D["f"].to_numpy(), D["mon"].to_numpy(), D["s3"].to_numpy()
    for s in M.SEEDS:
        D[f"mon_{s}"] = L.read_series(L.T3 + f"T3c11.M22.h22.s{s}.parquet", D)
    sd = lambda fn: " / ".join(f"{C.row('', fn(s), '', base=f's3_{s}')['эффект_%']:+.2f}" for s in M.SEEDS)  # noqa: E731
    out_m = (D["date"] < "2020-02-01") | (D["date"] > "2020-04-30")
    out_t = (D["tp"] < "2020-02-01") | (D["tp"] > "2020-04-30")
    cand = {"MON": mon, "MON → срез → пол": L.layers(C, D, mon)}
    for w in (0.25, 0.5, 0.75):
        cand[f"ансамбль F3^{1 - w} × MON^{w}"] = gmix(f, mon, w)
        cand[f"ансамбль F3^{1 - w} × MON^{w} → срез → пол"] = L.layers(C, D, gmix(f, mon, w))
    fw, w = pit_w(C, f, mon)
    cand["ансамбль F3 × MON, вес PIT"] = fw
    cand["ансамбль F3 × MON, вес PIT → срез → пол"] = L.layers(C, D, fw)
    cand["max(F3, MON) → срез → пол"] = L.layers(C, D, np.maximum(f, mon))
    cand["min(F3, MON) → срез → пол"] = L.layers(C, D, np.minimum(f, mon))
    lm = L.layers(C, D, mon)
    cand["гибрид: рыночная часть MON + относительная часть S3"] = L.shift_mk(D, "s3", L.mk_part(D, lm))
    D["_lm"] = lm
    cand["гибрид: рыночная часть S3 + относительная часть MON"] = L.shift_mk(D, "_lm", L.mk_part(D, "s3"))
    cand["ансамбль слоёв: (S3 × [MON → срез → пол])^½"] = np.sqrt(s3 * lm)
    seeds = {"MON → срез → пол": lambda s: L.layers(C, D, D[f"mon_{s}"].to_numpy()),
             "ансамбль F3^0.5 × MON^0.5 → срез → пол": lambda s: L.layers(C, D, gmix(D[f"s{s}"].to_numpy(), D[f"mon_{s}"].to_numpy(), 0.5)),
             "ансамбль F3^0.75 × MON^0.25 → срез → пол": lambda s: L.layers(C, D, gmix(D[f"s{s}"].to_numpy(), D[f"mon_{s}"].to_numpy(), 0.25)),
             "ансамбль F3 × MON, вес PIT → срез → пол": lambda s: L.layers(C, D, pit_w(C, D[f"s{s}"].to_numpy(), D[f"mon_{s}"].to_numpy())[0])}
    for nm, v in cand.items():
        note = NOTE_MON + f"; к S3 без дат прогноза 2020-02…04: {sub_eff(D, v, 's3', out_m.to_numpy()):+.2f} %; без дат цели 2020-02…04: {sub_eff(D, v, 's3', out_t.to_numpy()):+.2f} %"
        if nm in seeds:
            note += f"; по зёрнам к S3 зерна: {sd(seeds[nm])}"
        if "вес PIT" in nm:
            note += f"; w по годам {L.by_year(w, D)}"
        add(nm, v, "PIT" if ("→" in nm or "PIT" in nm) else "сохранённые ряды", note=note)
    # вклад месяцев в выигрыш ансамбля со слоями к S3
    best = cand["ансамбль F3^0.5 × MON^0.5 → срез → пол"]
    d = pd.DataFrame({"мес": D["date"].dt.to_period("M").astype(str), "t": D["ticker"], "g": M.ql(D["rv"], s3) - M.ql(D["rv"], best), "gm": M.ql(D["rv"], s3) - M.ql(D["rv"], lm)})
    n_t = D.groupby("ticker").size()
    d["wgt"] = 1.0 / (17 * d["t"].map(n_t))  # вес строки в М17
    mm = d.assign(g=d["g"] * d["wgt"], gm=d["gm"] * d["wgt"]).groupby("мес")[["g", "gm"]].sum()
    mm = mm.rename(columns={"g": "вклад_в_М17_ансамбль½+слои_к_S3", "gm": "вклад_в_М17_MON+слои_к_S3"}).reset_index()
    mm["доля_от_выигрыша_ансамбля"] = mm["вклад_в_М17_ансамбль½+слои_к_S3"] / mm["вклад_в_М17_ансамбль½+слои_к_S3"].sum()
    return pd.DataFrame(R), mm


def stored(D: pd.DataFrame) -> dict:
    """Сохранённые ряды LightGBM h22 на dev (id → ряд): перечень первого набора (D8) + T400."""
    S = {}
    for i in MR.IDS:
        if i in NOT_MODEL:
            continue
        v, n = MR.load(i, D)
        if v is not None:
            S[i] = v
    S["UPR10.LG22.T400"] = L.read_series(L.UPR + "UPR10.LG22.T400.av.dev.s0.parquet", D)
    return S


def t_ens(D: pd.DataFrame, C, S: dict) -> pd.DataFrame:
    R = []
    f = D["f"].to_numpy()
    for i, v in S.items():
        g = np.sqrt(f * v)
        r0 = C.row(i, g, "")
        r = L.row2(C, f"(F3 × {i})^½ → срез → пол", L.layers(C, D, g), "PIT", note=(NOTE_MON if ("M22" in i or "MON" in i or "ME22" in i or "MQ22" in i or "MEQ22" in i) else ""))
        r["что"] = MR.IDS.get(i, "400 деревьев без остановки")
        r["ряд_один_к_F3_%"] = C.row(i, v, "")["эффект_%"]
        r["ансамбль_без_слоёв_к_F3_%"], r["ансамбль_без_слоёв_лет"], r["ансамбль_без_слоёв_p"] = r0["эффект_%"], r0["лет_лучше"], r0["DM_NW_p1"]
        r["corr_ошибок_ln_с_F3"] = float(np.corrcoef(np.log(D["rv"] / f), np.log(D["rv"] / v))[0, 1])
        R.append(r)
    T = pd.DataFrame(R).sort_values("к_S3_%", ascending=False).reset_index(drop=True)
    # тройки без рядов с монотонностью: среднее F3 и двух лучших «не-MON» рядов; и среднее всех рядов без MON
    nm = [i for i in T["ряд"].str.extract(r"× (.+?)\)")[0] if not any(k in i for k in ("MON", "M22", "ME22", "MQ22", "MEQ22"))]
    extra = []
    if len(nm) >= 2:
        a, b = S[nm[0]], S[nm[1]]
        extra.append(L.row2(C, f"(F3 × {nm[0]} × {nm[1]})^⅓ → срез → пол", L.layers(C, D, np.exp((np.log(f) + np.log(a) + np.log(b)) / 3)), "PIT", note="тройка выбрана по dev — потолок"))
    allv = np.exp(np.mean([np.log(f)] + [np.log(S[i]) for i in nm], axis=0))
    extra.append(L.row2(C, f"геом. среднее F3 и всех {len(nm)} рядов без монотонности → срез → пол", L.layers(C, D, allv), "PIT", note="без выбора пары"))
    pos = [i for i in nm if float(T.loc[T["ряд"].str.contains(i, regex=False), "ряд_один_к_F3_%"].iloc[0]) > -5]
    allp = np.exp(np.mean([np.log(f)] + [np.log(S[i]) for i in pos], axis=0))
    extra.append(L.row2(C, f"геом. среднее F3 и {len(pos)} рядов без монотонности не хуже −5 % к F3 → срез → пол", L.layers(C, D, allp), "PIT", note="отбор рядов по dev — потолок"))
    return pd.concat([T, pd.DataFrame(extra)], ignore_index=True)


def build(D, C) -> dict:
    mon, mm = t_mon(D, C)
    return {"R3_mon.csv": mon, "R3b_mon_mesyacy.csv": mm, "R4_ansambli.csv": t_ens(D, C, stored(D))}
