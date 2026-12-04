"""Лист Р: сборка таблиц разложения из рядов (без записи файлов). Ничего не обучается: ряды читает `razl_data`, числа считает `razl_core`.

Таблицы (DataFrame, русские заголовки как в csv): UZLY, M17, VKLAD, VOSPR, CEL, ZAPIS. Тождество «сумма вкладов = полный путь» проверяет `razl_core.ladder` (IdentityError).
"""
from __future__ import annotations

import math

import pandas as pd

from . import razl_core as C, razl_data as D, razl_facts as FA, razl_files as F, razl_sha as SHA, razl_shag1 as SH1, razl_spec as S, razl_src as SRC

KL = {"raw": "без КЛ", "kl1": "КЛ1", "kl4": "КЛ4 (записана у версии)"}
REC_KL = {"T2FULLR2": "kl4"}  # узлы, у которых записанная калибровка версии — не КЛ1 (T2-FULL.r2: KL4 в манифесте); показывается отдельной графой


def col(series: str, variant: str) -> str:
    return f"{series}|{variant}"


def present_nodes() -> list:
    return [i for i in S.NODES if D.available(S.SPEC[i]["series"])]


def seed_col(c: str, seed: int) -> str:
    return f"{c}|s{seed}"


COUNTERFACT = C.COUNTERFACT


def load_losses(keys: list) -> tuple:
    """Потери присутствующих рядов в обоих вариантах: (по рядам {«ряд|вариант»: node_loss}, по зёрнам {«ряд|вариант|s42»: node_loss}). Кадры каждого варианта строятся один раз.
    У печатного ряда одно зерно (random_state 42), у остальных — зёрна 42–44 по порядку файлов ряда."""
    own, per = {}, {}
    for k, v in [(k, v) for k in keys for v in ("raw", "kl1")] + [(k, v) for k, v in REC_KL.items() if k in keys]:
        fr = D.frames(k, v)
        own[col(k, v)] = C.node_loss(fr)
        if v != "kl4":
            per.update({seed_col(col(k, v), s): C.node_loss([f]) for s, f in zip(D.SEEDS, fr)})
    return own, per


def uzly_table(present: list) -> pd.DataFrame:
    from models_v2.gl3v.t2.spec import H0  # noqa: PLC0415
    man, meta, facts = D.manifest(), {k: D.meta(k) for k in ("K2", "I5", "XL6")}, FA.spec_facts()
    rows = []
    for i in S.NODES:
        s = FA.fill(S.SPEC[i], facts)
        k = s["series"]
        m, ok = meta.get(k, {}), i in present
        trees = s["trees"] or (D.trees_text(m) if m else (F.series_trees_text(k) + s.get("trees_tail", "") if ok and F.series_trees(k) else S.NF + " (ряда нет)"))
        inputs = s["inputs"] or (D.inputs_text(m) if m else S.NF)
        if i == 0:
            gp = D.hp_text(D.print_hp()) + f"; n_estimators {facts['p_trees']}, early_stopping_rounds {facts['p_es']}"
        elif i in (1, 2):
            gp = f"HP-H0: {D.hp_text(H0)}; ES-потолок {facts['cap1']} (C1_CARD §3.1, S2_CARD §0)"
        elif i == 3:
            gp = D.hp_text(man["T2S2.D1"]["hp"]["params"]) + f"; ES-потолок {facts['cap1']}"
        else:
            gp = D.hp_text(m["hp"]) + f"; ES-потолок {m['cap']}"
        rows.append({"узел": i, "версия": s["ver_id"], "что это": s["name"], "входов": s["inputs_n"], "входы": inputs, "глубина": s["depth"], "деревья": trees, "гиперпараметры": gp,
                     "зёрна": s["seeds"], "переоценка": s["refit"], "калибровка версии": s["calib"], "что меняется против предыдущего узла": s["change"],
                     "несколько изменений сразу": s["multi"], "по служебным файлам рядов": F.diff_text(i), "источник": s["src"], "ряд есть в копии": "да" if ok else "нет", "путь ряда": "; ".join(D.missing(k)[:1]) if not ok else str(D.SERIES[k][0][0].relative_to(D.ROOT))})
    return pd.DataFrame(rows)


def m17_table(W: pd.DataFrame, own: dict, ks: dict, present: list) -> pd.DataFrame:
    """М17 и D1 каждого узла и варианта по окнам: на общих строках (W) и на собственных; число строк печатается."""
    rows = []
    for i in [x for x in present if x != 7]:  # узел 7 = узел 6 с КЛ1 (тот же ряд): отдельных строк нет
        s = S.SPEC[i]
        for v in ("raw", "kl1") + ((REC_KL[s["series"]],) if s["series"] in REC_KL else ()):
            c = col(s["series"], v)
            Wo = C.wide({c: own[c]})
            for w in C.WINDOW_ORDER:
                mc, nc = C.m17_in(W, c, w, ks)
                mo, no = C.m17_in(Wo, c, w, ks)
                rows.append({"узел": i, "ряд": s["ver_id"], "вариант": KL[v], "окно": w, "строк общих": nc, "М17 общие": mc, "D1 общие": C.d1_in(W, c, w, ks),
                             "строк своих": no, "М17 свои": mo, "D1 свои": C.d1_in(Wo, c, w, ks), "примечание": COUNTERFACT if (i == 0 and v == "kl1") else ""})
    return pd.DataFrame(rows)


def zerna_table(Ws: pd.DataFrame, ks: dict, present: list) -> pd.DataFrame:
    """М17 каждого зерна узла на общих строках (потери зёрен по отдельности) и разброс между зёрнами: min, max, полуразмах. Узел 0 — одно зерно: полуразмах не оценён (NaN)."""
    rows = []
    for i in [x for x in present if x != 7]:  # узел 7 = узел 6 с КЛ1
        s = S.SPEC[i]
        for v in ("raw", "kl1"):
            c = col(s["series"], v)
            seeds = [x for x in D.SEEDS if seed_col(c, x) in Ws.columns]
            for w in C.WINDOW_ORDER:
                vals = {x: C.m17_in(Ws, seed_col(c, x), w, ks)[0] for x in seeds}
                lst = list(vals.values())
                rows.append({"узел": i, "ряд": s["ver_id"], "вариант": KL[v], "окно": w, "зёрен": len(seeds), **{f"М17 зерно {x}": vals.get(x, float("nan")) for x in D.SEEDS},
                             "min": min(lst), "max": max(lst), "полуразмах": C.half_range(lst), "строк общих": C.m17_in(Ws, seed_col(c, seeds[0]), w, ks)[1]})
    return pd.DataFrame(rows)


def sprav_table(Ws: pd.DataFrame, ks: dict, first_series: str = "T2FULLR2") -> pd.DataFrame:
    """Справочно: шаг 0 → 1 лестницы A на трёх зёрнах (среднее потерь, как в лестнице) и на каждом зерне отдельно. Ансамбля прогнозов нет: «три зерна» — усреднение потерь,
    поэтому разница с одним зерном показывает, что число зёрен — не источник вклада шага. Доля — от полного пути узел 0 → узел 7 лестницы A."""
    rows = []
    c0, c1, c7 = col(S.SPEC[0]["series"], "raw"), col(first_series, "raw"), col(S.SPEC[7]["series"], "kl1")
    for w in C.WINDOW_ORDER:
        m0, n = C.m17_in(Ws, c0, w, ks)
        total = C.m17_in(Ws, c7, w, ks)[0] - m0
        for label, c in [("три зерна (среднее потерь, как в лестнице)", c1)] + [(f"одно зерно {x}", seed_col(c1, x)) for x in D.SEEDS]:
            m1 = C.m17_in(Ws, c, w, ks)[0]
            rows.append({"окно": w, "строка": f"узел 1, {label}", "М17 узла 0": m0, "М17 узла 1": m1, "вклад шага 0 → 1": m1 - m0, "доля полного пути, %": 100.0 * (m1 - m0) / total, "строк общих": n})
    return pd.DataFrame(rows)


def vklad_table(m17tab: pd.DataFrame, present: list, zerna: pd.DataFrame | None = None) -> pd.DataFrame:
    """Вклады шагов двух лестниц по окнам на общих строках: A — калибровка последним шагом (узел 7), B — калибровка первой.
    `zerna` — таблица разброса зёрен (`zerna_table`): порог «в пределах разброса зёрен» — полуразмах М17 между зёрнами большего из двух узлов шага (без неё порог не оценён)."""
    cols_a = {i: col(S.SPEC[i]["series"], S.SPEC[i]["variant"]) for i in S.NODES}
    cols_b = {i: col(S.SPEC[i]["series"], "kl1") for i in S.NODES}
    seqs = C.sequences(cols_a, cols_b, present)
    hr = {}
    if zerna is not None:
        inv = {KL["raw"]: "raw", KL["kl1"]: "kl1"}
        hr = {(col(S.SPEC[int(r["узел"])]["series"], inv[r["вариант"]]), r["окно"]): r["полуразмах"] for _, r in zerna.iterrows()}
    name = {"A": "A: без калибровки, КЛ1 последним шагом", "B": "B: калибровка первой (КЛ1 у каждого узла)"}
    rows = []
    for w in C.WINDOW_ORDER:
        sub = m17tab[(m17tab["окно"] == w) & m17tab["вариант"].isin([KL["raw"], KL["kl1"]])]  # КЛ4 узла 1 — отдельная графа, в лестницы не входит
        vals ={col(S.SPEC[r["узел"]]["series"], "kl1" if r["вариант"] == "КЛ1" else "raw"): r["М17 общие"] for _, r in sub.iterrows()}
        n = int(sub["строк общих"].iloc[0])
        for lad, seq in seqs.items():
            res = C.ladder(vals, seq, all_ids=S.NODES)
            for j, st in enumerate(res["steps"], 1):
                cal0 = lad == "B" and st["ot"] == st["k"]
                a, b = hr.get((st["col_ot"], w), float("nan")), hr.get((st["col_k"], w), float("nan"))
                thr = max((x for x in (a, b) if not pd.isna(x)), default=float("nan"))
                rows.append({"лестница": name[lad], "окно": w, "шаг": j, "от узла": st["ot"], "к узлу": st["k"], "тип": "калибровка узла (первой)" if cal0 else ("нет изменения (КЛ1 уже применена)" if lad == "B" and st["k"] == 7 and st["ot"] == 6 else ("калибровка КЛ1 (последним шагом)" if lad == "A" and st["k"] == 7 else "смена версии")),
                             "объединены (ряда нет)": ",".join(map(str, st["skipped"])), "М17 от": st["m17_ot"], "М17 к": st["m17_k"], "вклад ΔQLIKE": st["delta"], "доля полного пути, %": st["dolya"],
                             "изменение к предыдущему, %": st["otn"], "строк общих": n, "полный путь": res["total"], "невязка тождества": res["residual"],
                             "полуразмах зёрен от узла": a, "полуразмах зёрен к узлу": b, "порог разброса зёрен": thr,
                             "в пределах разброса зёрен": "не оценён" if pd.isna(thr) else ("да" if C.within_noise(st["delta"], thr) else "нет")})
    return pd.DataFrame(rows)


def recorded_list(man: dict, stup: dict) -> list:
    """Записанные числа (ряд, вариант, окно, метрика, значение, допуск, источник): манифест FIX_h5 (полная точность), STUPENI.csv и M17.md (4 знака)."""
    out = []
    for key, sid in (("K2", "T2S5.K2"), ("I5", "UPR8.XG5.I5"), ("D1", "T2S2.D1"), ("KVR2", "T2U.Kv.r2"), ("T2FULLR2", "T2-FULL.r2")):
        n, src = man[sid]["numbers"], f"docs/otchety/gl3v/FIX/FIX_h5.json ({sid}, numbers)"
        out += [(key, "raw", "full", "М17", n["m17_full_raw"], 1e-9, src), (key, "raw", "dev", "М17", n["m17_dev_raw"], 1e-9, src)]
        v = REC_KL.get(key, "kl1")  # у T2-FULL.r2 в манифесте КЛ4, не КЛ1: записанное число сверяется с КЛ4; КЛ1 для этого узла записанного числа не имеет
        out += [(key, v, "full", "М17", n["m17_full"], 1e-9, src), (key, v, "dev", "М17", n["m17_dev"], 1e-9, src)]
    ss = "docs/plany/lestnicy/XG5/rezultat/STUPENI.csv"
    for v, sid in (("raw", "LAD.XG5.XL6.К0"), ("kl1", "LAD.XG5.XL6.К1")):
        out += [("XL6", v, "dev", "М17", stup[sid][0], 5e-5, ss), ("XL6", v, "full", "М17", stup[sid][1], 5e-5, ss)]
    pr = SRC.m17_print_row()  # печатные числа читаются из M17.md (строка находится кодом), не вписаны
    m = f"{SRC.M17_MD} (строка {pr['line']}, XGBoost печатный, full)"
    return out + [("PRINT", "raw", "full", "М17", pr["m17"], 5e-5, m), ("PRINT", "raw", "full", "D1", pr["d1"], 5e-5, m)]


def vospr_table(Wown: dict, ks: dict, man: dict, stup: dict) -> pd.DataFrame:
    rows = []
    for key, v, w, met, rec, tol, src in recorded_list(man, stup):
        c = col(key, v)
        if c not in Wown:
            rows.append({"ряд": key, "вариант": KL[v], "окно": w, "метрика": met, "записано": rec, "пересчитано": float("nan"), "допуск": tol, "разность": float("nan"), "сошлось": "ряда нет в копии", "источник записи": src})
            continue
        x = C.m17_in(Wown[c], c, w, ks)[0] if met == "М17" else C.d1_in(Wown[c], c, w, ks)
        rows.append({"ряд": key, "вариант": KL[v], "окно": w, "метрика": met, "записано": rec, "пересчитано": x, "допуск": tol, "разность": x - rec, "сошлось": "да" if abs(x - rec) <= tol else "нет", "источник записи": src})
    return pd.DataFrame(rows)


def cel_table(own: dict, present_keys: list) -> pd.DataFrame:
    """Цель y печатного ряда и рядов проекта на общих строках: число строк, расхождение (относительное, максимум)."""
    base = own[col("PRINT", "raw")]
    rows = []
    for k in present_keys:
        o = own[col(k, "raw")]
        idx = base.index.intersection(o.index)
        d = ((base.loc[idx, "rv"] - o.loc[idx, "rv"]).abs() / o.loc[idx, "rv"]).max() if len(idx) else float("nan")
        rows.append({"ряд": k, "строк у печатного": len(base), "строк у ряда": len(o), "общих": len(idx), "макс. относительное расхождение rv": float(d), "совпадает": "да" if d <= 1e-9 else "нет"})
    return pd.DataFrame(rows)


def zapis_table(man: dict, stup: dict, own_print: dict, m17t: pd.DataFrame) -> pd.DataFrame:
    """Лестница A по ЗАПИСАННЫМ числам (собственные строки каждого ряда): узлы 1–6 без КЛ из манифеста и STUPENI, узел 7 — КЛ1 (STUPENI), узел 0 — пересчёт.
    Рядом — М17 того же узла на общих строках (`m17t`) и разность: когда общие строки = собственным, разность — только округление записи."""
    nodes = {1: "T2-FULL.r2", 2: "T2U.Kv.r2", 3: "T2S2.D1", 4: "T2S5.K2", 5: "UPR8.XG5.I5"}
    rows = []

    def common(i: int, w: str) -> float:
        r = m17t[(m17t["узел"] == (6 if i == 7 else i)) & (m17t["окно"] == w) & (m17t["вариант"] == (KL["kl1"] if i == 7 else KL["raw"]))]
        return float(r["М17 общие"].iloc[0])

    for w, wm, st in (("full", "m17_full_raw", 1), ("dev", "m17_dev_raw", 0)):
        vals = {0: (own_print[w], "пересчёт печатного ряда (записанного числа на общих строках нет)")}
        for i, sid in nodes.items():
            vals[i] = (man[sid]["numbers"][wm], f"FIX_h5.json ({sid}, numbers.{wm})")
        vals[6] = (stup["LAD.XG5.XL6.К0"][st], "STUPENI.csv (LAD.XG5.XL6.К0)")
        vals[7] = (stup["LAD.XG5.XL6.К1"][st], "STUPENI.csv (LAD.XG5.XL6.К1)")
        res = C.ladder({str(i): v[0] for i, v in vals.items()}, [(i, str(i)) for i in sorted(vals)], all_ids=S.NODES)
        for i, v in vals.items():
            rows.append({"окно": w, "узел": i, "М17 записано": v[0], "М17 на общих строках": common(i, w), "разность": common(i, w) - v[0], "вклад шага от предыдущего узла": next((s["delta"] for s in res["steps"] if s["k"] == i), float("nan")),
                         "доля полного пути, %": next((s["dolya"] for s in res["steps"] if s["k"] == i), float("nan")), "полный путь": res["total"], "источник": v[1]})
    return pd.DataFrame(rows)


def build() -> dict:
    present = present_nodes()
    keys = sorted({S.SPEC[i]["series"] for i in present}, key=lambda k: list(D.SERIES).index(k))
    own, per = load_losses(keys)
    W = C.wide(own)
    Ws = C.add_columns(W, per)  # общие строки не меняются: у каждого зерна ключи общих строк обязаны быть
    ks = D.keysets(keys[0])
    Wown = {c: C.wide({c: own[c]}) for c in own}
    man, stup = D.manifest(), D.stupeni()
    m17t = m17_table(W, own, ks, present)
    zt = zerna_table(Ws, ks, present)
    own_print = {w: C.m17_in(Wown[col("PRINT", "raw")], col("PRINT", "raw"), w, ks)[0] for w in ("full", "dev")}
    return {"UZLY": uzly_table(present), "M17": m17t, "VKLAD": vklad_table(m17t, present, zt), "VOSPR": vospr_table(Wown, ks, man, stup),
            "CEL": cel_table(own, keys), "ZAPIS": zapis_table(man, stup, own_print, m17t), "ZERNA": zt, "SPRAV": sprav_table(Ws, ks), "SHAG1": SH1.table(m17t), "ZAGLYAD": SH1.zaglyad_table(),
            "VHODY": SHA.table("razl"), "present": present,
            "n_common": {w: C.m17_in(W, col(keys[0], "raw"), w, ks)[1] for w in C.WINDOW_ORDER}}


def tables_equal(a: pd.DataFrame, b: pd.DataFrame, tol: float = 1e-12) -> bool:
    """Таблицы равны: те же столбцы и строки; числа — с допуском, текст — точно."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        for x, y in zip(a[c].tolist(), b[c].tolist()):
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                if not (math.isclose(float(x), float(y), rel_tol=tol, abs_tol=tol) or (math.isnan(float(x)) and math.isnan(float(y)))):
                    return False
            elif isinstance(x, (int, float)) or isinstance(y, (int, float)):  # число (в том числе пустая ячейка NaN) против текста — не равны, а не ValueError
                return False
            elif str(x) != str(y):
                return False
    return True
