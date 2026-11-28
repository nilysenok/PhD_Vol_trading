"""Р5-SLOZH: строка «почему не проще / не сложнее» для рекомендованных версий; числа — из `NI_FIX.csv` и таблиц S2 (снимок входов), ссылки — на решения (42), (49), (55), (91)–(94)."""
from __future__ import annotations

NOT_SIMPLER = {  # без чисел: ссылки на решения; числа подставляются из снимка
    (1, "HAR-J"): "(55), (107): R1 (Cj с переобучением раз в 2 года) — простейшая HAR-J со скачками из прошедших (42); C1 (без КЛ), R2 (раз в 4 года), F1 (без месячного члена) не прошли; HAR-RV без скачков — контроль, не замена (101)",
    (5, "HAR-J"): "(55), (107): Cjfe — простейшая HAR-J со скачками из прошедших (42); P1 (общий свободный член), C1 (без КЛ), R1 (раз в 2 года), F1 (без месячного члена) не прошли; HAR-RV K6x0 — контроль, не замена (101)",
    (5, "XGBoost"): "(55): X1 (50 деревьев) не прошла (б); кандидат «23 признака» не проще (23 > 8)",
    (5, "LightGBM"): "(55): L5 («пни») не прошла",
    (22, "XGBoost"): "(49): T2U.Kv — простая версия, принятая по (42); дальнейшее упрощение — S2 K3, ждёт проверки (91)",
    (22, "HAR-J"): "версия одна (NI_FIX: пары нет), проще не строилась",
    (22, "LightGBM"): "версия одна (NI_FIX: пары нет), проще не строилась",
    (1, "LightGBM"): "простой версии нет (NI_FIX: пары нет)",
}
EXHAUSTED = {(22, "HAR-J"): "(56), (94): циклы C6, C7 ничего не приняли", (22, "LightGBM"): "(56), (93): четыре цикла без ступени, направления исчерпаны",
             (1, "LightGBM"): "(56): циклы C6, C7 ничего не приняли"}


def pair(snap: dict, h: int, model: str, vid: str) -> dict | None:
    for r in snap["ni"]:
        if int(r["h"]) == h and r["model"].startswith(model) and vid in (r["exact_id"], r["simple_id"]) and r["loss_pct"]:
            return r
    return None


def ni_text(r: dict) -> str:
    ok = "принята (а и б)" if r["accepted"] == "да" else "не принята (42)"
    return f"{r['simple_id']} + {r['simple_kl']} против {r['exact_id']} + {r['exact_kl']}: М17 dev {float(r['m17_simple']):.4f} против {float(r['m17_exact']):.4f}, потеря {float(r['loss_pct']):+.2f} %, верхняя граница {float(r['upper90_pct']):+.2f} % — {ok}"


def more_complex(rows: list, r: dict) -> str:
    """Лучшая по М17 dev из версий той же модели и h с большим числом параметров (данные этой же таблицы); пусто — таких нет."""
    if r["params"] is None or r["m17_dev"] is None:
        return ""
    big = [o for o in rows if o is not r and o["h"] == r["h"] and o["model"] == r["model"] and o["params"] is not None and o["m17_dev"] is not None
           and o["params"] > r["params"] and not o["status"].startswith(("ждёт", "контроль"))]  # контроль HAR-RV — не версия модели HAR-J (101)
    if not big:
        return ""
    o = min(big, key=lambda x: x["m17_dev"])
    rel = 100 * (o["m17_dev"] - r["m17_dev"]) / r["m17_dev"]
    return f"более сложная {o['version']} ({o['params']} параметров против {r['params']}): М17 dev {o['m17_dev']:.4f}, {rel:+.2f} % к этой версии (порог выигрыша (42а) 0,5 %)"


def why_fix(snap: dict, rows: list, r: dict) -> str:
    h, m, vid = r["h"], r["model"], r["version"]
    p = pair(snap, h, m, vid)
    simpler = NOT_SIMPLER.get((h, m), "простые кандидаты проверены правилом (42), см. NI_FIX.csv")
    if m == "HAR-C":
        simpler = "(49): простая K6x0 — " + (ni_text(p) if p else "пара не найдена")
    elif m == "XGBoost" and h == 1:
        simpler = "(49): " + (ni_text(p) if p else "пара не найдена")
    parts = [EXHAUSTED.get((h, m)), ni_text(p) if p and p["simple_id"] == vid and m != "HAR-C" else None, more_complex(rows, r)]
    cx = "; ".join(x for x in parts if x) or "версий сложнее с известным числом параметров в таблице нет; ступени улучшения — в отчётах T1–T4"
    return f"Не проще: {simpler}. Не сложнее: {cx}. Основание: (42), (59), STAT/NI_FIX.csv."


def why_s2(snap: dict, r: dict) -> str:
    c = r["cmp"]
    return (f"Предварительно ((91), независимая проверка не пройдена). Не проще: проще — только не принятые ступени S2_DEV (T*/S2/S2_DEV.md). "
            f"Не сложнее: против базы (59) потеря {c['loss']:+.3f} %, верхняя граница {c['upper']:+.3f} % (пороги 0,5 % и 1,0 %); параметров {r['params']}. FIX не переиздан.")


def why_net(r: dict) -> str:
    return "Версия одна: в FIX нет роли для M7, процедура (42) к GJR, LSTM и GRU не применялась; проще и сложнее не проверялись."


def add_why(snap: dict, rows: list) -> None:
    for r in rows:
        if r["status"].startswith("ждёт"):
            r["why"] = why_s2(snap, r)
        elif r["status"] == "рекомендована":
            r["why"] = why_fix(snap, rows, r)
        elif r["status"].startswith("самостоятельная"):
            r["why"] = why_net(r)
