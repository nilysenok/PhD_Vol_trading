"""Абзац выпуска R13 для отчёта владельцу: что вошло в выпуск по сравнению с R12. Числа и имена — только из решений клеток, манифестов и REB; в текст ничего не вписано."""

from __future__ import annotations

from .src import OtdError, P, Src, fmt

UPR11 = P + "UPR11/decisions_HJ{h}.json"
UPR10_LG22 = P + "UPR10/decisions_LG22.json"
RASSL_T19 = P + "REB/RASSL_T19.md"
HS = (1, 5, 22)


def _cx(d: dict, sid: str) -> dict:
    cx = next((s["cx"] for s in d["steps"] if s["id"] == sid), None)
    if cx is None:
        raise OtdError(f"{sid}: нет ступени в решении клетки")
    return cx


def _harj(src: Src, h: int) -> str:
    d = src.json(UPR11.format(h=h))
    rec = [v["series_id"] for v in src.json(P + f"FIX/FIX_h{h}.json")["versions"] if v["model"] == "HAR-J" and v.get("recommended")]
    if len(rec) != 1:
        raise OtdError(f"h{h}: рекомендованных версий HAR-J в манифесте {len(rec)}, нужна одна")
    w = rec[0]  # рекомендованная версия выпуска (R14: h5 — S1, не победитель решения клетки C1)
    b, a = d["base"]["cx"], _cx(d, w)
    jump = next(s["cfg"]["jump"] for s in d["steps"] if s["id"] == w)
    return (f"h{h} — `{w}` по (138): параметры {fmt(b['params'], 0)} → {fmt(a['params'], 0)}, оценки за dev {fmt(b['estimates'], 0)} → {fmt(a['estimates'], 0)}, "
            f"переоценки за dev {fmt(b['reest'], 0)} → {fmt(a['reest'], 0)} (блок скачков сохранён: {'да' if jump else 'нет'})")


def _hp_ids(src: Src) -> str:
    ids = []
    for h in HS:
        for v in src.json(P + f"FIX/FIX_h{h}.json")["versions"]:
            if v["model"] in ("XGBoost", "LightGBM") and v["role"] == "exact" and v.get("hp"):
                ids.append(f"`{v['series_id']}`")
    return ", ".join(ids)


def paragraph(src: Src, rel: int) -> str:
    """Абзац выпуска R<rel> (rel ≥ 13)."""
    lg = src.json(UPR10_LG22)
    w = lg["winner"]
    b, a = lg["base_cx"], _cx(lg, w)
    src.text(RASSL_T19)  # вход отчёта: расследование расхождения версий теста 2019 (sha в шапке)
    return (f"Выпуск R{rel}: самостоятельные упрощения HAR-J — {_harj(src, 1)}; {_harj(src, 5)}. LightGBM h22 — `{w}` по (136): деревьев {fmt(b['trees'], 0)} → {fmt(a['trees'], 0)}, "
            f"листьев {fmt(b['leaves'], 0)} → {fmt(a['leaves'], 0)}. Тест 2019 пересобран на рекомендованных версиях выпуска (`{RASSL_T19}`). "
            f"Гиперпараметры точных XGBoost и LightGBM — блок `hp` манифеста: {_hp_ids(src)}.")
