"""Р5-SLOZH: строки таблицы сложности V2 по снимку входов (`slozhnost2_src.collect`): 7 моделей × 3 h, версии точная / простая / рекомендованная, кандидаты S2 (91)."""
from __future__ import annotations

from .slozhnost import rnn_params

LINEAR = ("HAR-J", "HAR-C")
FE = 17  # бумаг в панели: у версий с `het=fe` по свободному члену на бумагу
T1_KEY = {(1, "T1-FULL-FINAL"): "h1.exact", (1, "T1S.S1"): "h1.current", (5, "T1-FULL-FINAL"): "h5.exact", (5, "T1-U5-K6x0"): "h5.current",
          (22, "T1-FULL-FINAL"): "h22.exact", (1, "T1S2.R1"): "h1.R1"}
S2C = [(1, "HAR-J", "T1S2.R1"), (5, "XGBoost", "T2S2.D1"), (22, "XGBoost", "T2S2.K3"), (5, "LightGBM", "T3S2.R2")]
T1_SCOPE = "обучение шага 2021 на одной бумаге SBER, threads = 1, медиана повторов (T1/S2/timing.json, STAT/SLOZH2_TIME.json)"
T2_SCOPE = "одна модель на все бумаги, год 2025, зерно 42, n_jobs = 1, медиана 3; прогноз — строки SBER за год (T2/S2/S2_FULL.md; точность прогноза 0,1 мс)"
T3_SCOPE = "модель шага 2021 на все бумаги, зерно 42, n_jobs = 1, медиана 3; прогноз SBER 2021, медиана 20 (T3/S2/S2_FULL.md)"
NO_MODEL = "нет файла модели: число параметров по версии не записано, переобучение вне листа"


def unmeasured(why: str) -> dict:
    return {"fit_s": None, "pred_ms": None, "time_note": f"не измерено: {why}"}


def row(h: int, model: str, version: str, **kw) -> dict:
    base = {"h": h, "model": model, "version": version, "kinds": "", "status": "", "kl": "", "m17_dev": None, "features": None, "params": None, "params_note": "",
            "components": 1, "components_note": "", "fit_s": None, "pred_ms": None, "time_note": "", "why": ""}
    return base | kw


def comps(kl: str) -> tuple:
    return (2, "модель + слой калибровки " + kl) if kl not in ("", "KL0") else (1, "модель (КЛ0 — без слоя калибровки)")


CONTROL = "контроль HAR-RV"  # метка роли строк HAR-RV без компоненты скачков в манифесте FIX (Р5-FIXR6, (101))


def is_control(v: dict) -> bool:
    return CONTROL in v["role"]


def kinds_of(v: dict) -> str:
    if is_control(v):
        return "контроль HAR-RV, не замена HAR-J (101)"
    k = [{"exact": "точная", "simple": "простая"}.get(v["role"], "")]
    if "простая" in v["role"] and v["role"] != "simple":
        k = ["простая (промежуточная)" if "промежуточная" in v["role"] else "простая"]
    return "; ".join([x for x in k if x] + (["рекомендованная"] if v["recommended"] else []))


def t1_time(snap: dict, h: int, vid: str) -> dict:
    key = T1_KEY.get((h, vid))
    r = snap["t1"]["time22"].get(key) or snap["t1"]["timing"].get(key) if key else None
    if r is None:
        return unmeasured("нет записи времени версии и измерителя в листе")
    return {"fit_s": r["fit_ms_one"] / 1000, "pred_ms": r["pred_ms_one"], "time_note": T1_SCOPE}


def tree_cx(snap: dict, h: int, model: str, vid: str) -> dict | None:
    tab = snap["t2"].get(str(h), {}) if model == "XGBoost" else snap["t3"]["series"] if h == 5 else {}
    return tab.get(vid)


def fix_row(snap: dict, h: int, v: dict) -> dict:
    kl, model, vid = v["kl"], v["model"], v["series_id"]
    c, cn = comps(kl)
    r = row(h, model, vid, kinds=kinds_of(v), kl=kl, m17_dev=v["numbers"].get("m17_dev"), features=int(v["n_inputs"]), components=c, components_note=cn,
            status="рекомендована" if v["recommended"] else "контроль HAR-RV: не роль HAR-J (101)" if is_control(v) else "не рекомендована (версия манифеста FIX)")
    if model in LINEAR:
        n = int(v["n_inputs"])
        r |= {"features": n - FE if n > FE else n - 1, "params": n, "params_note": "линейная: параметров = входов манифеста (МНК, общие наклоны + свободный член на бумагу или общий)"}
        r |= t1_time(snap, h, vid) if model == "HAR-J" else unmeasured("измеритель времени для HAR-C в листе не написан")
        return r
    t = tree_cx(snap, h, model, vid)
    if t is None:
        return r | {"params_note": NO_MODEL} | unmeasured("версия без измерителя сложности (измерители S2 — XGBoost h5, h22 и LightGBM h5)")
    xgb = model == "XGBoost"
    note = "листья на модель, среднее по моделям лет и зёрен" if xgb else "листья всех деревьев модели шага 2021, зерно 42"
    return r | {"params": t["leaves"], "params_note": note, "fit_s": t["fit_s"], "pred_ms": t["pred_ms"], "time_note": T2_SCOPE if xgb else T3_SCOPE}


def s2_row(snap: dict, h: int, model: str, vid: str) -> dict:
    base = {"status": "ждёт проверки (91)", "kinds": "рекомендованная (предварительно, S2)"}
    if model == "HAR-J":
        s, d = snap["t1"]["r1"][str(h)], snap["t1"]["r1_dec"]
        return row(h, model, vid, kl="KL1", m17_dev=float(s["m17_dev"]), features=int(s["features"]), params=int(s["params_model"]), components=2,
                   params_note="линейная: параметров модели (без калибровки), T1/S2/S2_SLOZHNOST.csv", components_note="модель + слой калибровки KL1",
                   cmp={"loss": d["loss"], "upper": d["upper"]}, **base) | t1_time(snap, h, vid)
    xgb = model == "XGBoost"
    t = snap["t2"][str(h)][vid] if xgb else snap["t3"]["series"][vid]
    d = snap["t2"]["dev"][str(h)][vid] if xgb else snap["t3"]["dev"][vid]
    c, cn = comps(d["kl"])
    return row(h, model, vid, kl=d["kl"], m17_dev=d["dev"], features=t["features"], params=t["leaves"], components=c, components_note=cn, fit_s=t["fit_s"],
               pred_ms=t["pred_ms"], time_note=T2_SCOPE if xgb else T3_SCOPE, cmp={"loss": d["loss"], "upper": d["upper"]},
               params_note="листья на модель (среднее по моделям)" if xgb else "листья всех деревьев модели шага 2021", **base)


def net_rows(snap: dict, h: int) -> list:
    n = snap["nets"]
    st = "самостоятельная модель (в FIX нет роли)"
    g = row(h, "GJR-GARCH", "M7-GJRZ", status=st, m17_dev=n[f"gjrz{h}"], params=4, components=1, components_note="одна модель, слоя калибровки в строке нет",
            params_note="нижняя оценка: ω, α, γ, β (M7_time.csv); сезонная часть M7-GJRZ в метаданных не записана", fit_s=n["gjr"]["fit_s"], pred_ms=n["gjr"]["pred_ms"],
            time_note=f"M7_time.csv: медиана шагов GJR (n = {n['gjr']['n']}); прогноз — sec_filter шага; не по часам одного замера")
    out = [g]
    for key, arch in (("LSTM", "lstm"), ("GRU", "gru")):
        out.append(row(h, key, f"M7-{key}", status=st, m17_dev=n[f"{arch}{h}"], features=21, params=rnn_params(arch), components=1,
                       components_note="одна сеть, слоя калибровки в строке нет", params_note="архитектура M7: 2 слоя, ширина 64, 21 признак (аналитически)",
                       fit_s=n[f"sec_{arch}{h}"], time_note="столбец sec ряда M7: медиана шага (бумага × год × зерно); прогноз: не измерено — нет файла модели и записи времени"))
    return out


def build_rows(snap: dict) -> list:
    out = []
    for h in (1, 5, 22):
        for v in snap["fix"][str(h)]["versions"]:
            if v["role"] in ("exact", "simple") or v["recommended"] or "простая" in v["role"] or is_control(v):
                out.append(fix_row(snap, h, v))
        have = {v["series_id"] for v in snap["fix"][str(h)]["versions"]}  # Р5-FIXV2: кандидат, уже вошедший в манифест FIX, второй строкой не повторяется
        out += [s2_row(snap, h, m, vid) for hh, m, vid in S2C if hh == h and vid not in have]
        out += net_rows(snap, h)
        out.append(row(h, "Гибрид B0 (справочно)", "T4 B0 (цикл 5)", status="справочно: не входит в 7 моделей", m17_dev=snap["hyb"][str(h)], components=4,
                       components_note="3 канала (HAR-J, XGBoost, LightGBM) + ступень D1 (T4/C5/C5_DEV.md п. 1.1)", params_note="сумма параметров каналов не сведена",
                       **unmeasured("гибрид собирается из рядов каналов, переобучения как единого объекта нет")))
    return out
