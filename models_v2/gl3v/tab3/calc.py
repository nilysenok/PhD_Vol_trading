"""Счёт 63 значений и опорных таблиц по снимку: общие ключи, одна версия модели на все метрики (MET_SPEC.md п. 3–4)."""
from __future__ import annotations

import numpy as np

from ..common import evalq, m17
from . import load, metr, snap as S, spec

HYB = "Гибрид"


def version_of(snap: dict, model: str, h: int) -> dict:
    """Описание ряда клетки (модель, h): {'files', 'series_id', 'kl', 'label'} или {'wait': причина}. Версия одна — рекомендованная по снимку."""
    if model in spec.M7_FILES:
        return {"files": snap["m7"][f"{model}|{h}"], "series_id": f"M7-{model}", "kl": "KL0", "label": "M7, КЛ0 (full)"}
    if model == HYB:
        if h == 1:
            hy = snap["hyb_h1"]
            if hy["status"] != "готов":
                return {"wait": f"ждёт Р4-T4C4a: {hy['why']}"}
            return {"files": hy["files"], "series_id": "T4 D1 на ключах FIX", "kl": "—", "label": "D1 (цикл 2) на ключах FIX_h1"}
        if h == 5:  # выпуск FIX R7, (109): гибрид h5 = C7 ANC, резерв HAR-C — справочно (47)
            hy = snap["hyb_h5"]
            return {"files": hy["files"], "series_id": hy["id"], "kl": hy["kl"], "label": "C7 ANC (ядро HAR-C+якорь ML), на dev (109)"}
        r = S.hybrid_reserve(snap, h)
        if r is None:
            return {"wait": "нет базового канала в снимке FIX"}
        return {"files": r["files"], "series_id": r["series_id"], "kl": r["kl"], "label": f"резерв = {r['model']} {r['series_id']} ({r['kl']}), (47)"}
    v = S.pick(snap, model, h)
    if v is None:
        return {"wait": "в снимке FIX нет рекомендованной версии"}
    return {"files": v["files"], "series_id": v["series_id"], "kl": v["kl"], "label": f"{v['series_id']} ({v['kl']}), рекомендованная", "calib": v.get("calib"), "s2": v.get("s2")}


def frames_of(x: dict) -> list:
    """Кадры ряда клетки: сохранённые файлы или (US.*) калибровка КЛ по закрытым парам из `us.sel` без обучения."""
    if x.get("s2"):  # версии S2 (Р5-FIXV): тот же путь, что в STAT, окно full
        from ..stat import series as SS  # noqa: PLC0415
        return SS.version_frames(x["s2"], "full")
    if x.get("calib"):
        from ..us import sel  # noqa: PLC0415
        return sel.final_frames(x["calib"]["k"], x["calib"]["kl"])
    return load.version_frames(x["files"])


def per_h(snap: dict, h: int) -> dict:
    """Все семь моделей на горизонте: общий набор ключей, строки метрик, годы, бумаги, зёрна."""
    meta = {m: version_of(snap, m, h) for m in spec.MODELS}
    frames = {m: frames_of(x) for m, x in meta.items() if "files" in x}
    keys, F = metr.align(frames)
    rv = keys["rv"].to_numpy()
    rows, qy, qt, qs = {}, {}, {}, {}
    for m, A in F.items():
        rows[m] = metr.row_for(keys, rv, A)
        ql = metr.qlike_rows(rv, A)
        L = keys.assign(a=ql)
        qy[m] = m17.m17_by_year(L, ["a"], spec.YEARS)[0]["a"]
        qt[m] = m17.per_ticker(L, ["a"], spec.YEARS)["a"]
        qs[m] = [metr.m17_of(keys, evalq.qlike(rv, A[:, s])) for s in range(A.shape[1])]
    owns = {m: _own(fr) for m, fr in frames.items()}
    own = {m: metr.m17_of(k, ls) for m, (k, ls) in owns.items()}
    if h == 5 and "Гибрид" in own and round(own["Гибрид"], 4) != round(snap["hyb_h5"]["m17_full"], 4):  # R7: гибрид h5 — на своих ключах совпасть с манифестом FIX
        raise SystemExit(f"гибрид h=5: М17 ряда {own['Гибрид']:.4f} ≠ {snap['hyb_h5']['m17_full']:.4f} в FIX_h5.json")
    if h == 22:  # резерв гибрида: М17 на своих ключах обязан совпасть с числом итога цикла 4 (C4_FULL.md)
        want = snap["hyb_res"][str(h)]["m17"]
        if "Гибрид" in own and round(own["Гибрид"], 4) != round(want, 4):
            raise SystemExit(f"резерв гибрида h={h}: М17 ряда {own['Гибрид']:.4f} ≠ {want} в C4_FULL.md")
    own_by_year = {m: m17.m17_by_year(k.assign(a=ls), ["a"], spec.YEARS)[0]["a"] for m, (k, ls) in owns.items()}
    main4 = {m: fr for m, fr in frames.items() if m in ("HAR-J", "XGBoost", "LightGBM", HYB)}  # чувствительность к набору: без M7-рядов
    k4, F4 = metr.align(main4)
    rows4 = {m: metr.row_for(k4, k4["rv"].to_numpy(), A) for m, A in F4.items()}
    return {"h": h, "rows_main4": rows4, "own_by_year": own_by_year, "n_main4": len(k4), "meta": meta, "keys": keys, "F": F, "rows": rows, "by_year": qy, "by_ticker": qt, "by_seed": qs, "own_m17": own,
            "n_frames": {m: len(fr) for m, fr in frames.items()}, "ql_rows": {m: metr.qlike_rows(rv, A) for m, A in F.items()}}


def _own(frames: list) -> tuple:
    """(ключи, потери) ряда на его собственных ключах — только для сравнения М17 «свои ключи» и «общие ключи»."""
    keys, F = metr.align({"x": frames})
    return keys, metr.qlike_rows(keys["rv"].to_numpy(), F["x"])


def all_h(snap: dict) -> dict:
    return {h: per_h(snap, h) for h in spec.HS}


def table63(res: dict) -> list:
    """63 строки: модель × h × метрика (QLIKE М17, RMSE ×10⁴, MAE ×10⁴); ожидающие клетки — значение пусто, статус «ждёт»."""
    out = []
    for m in spec.MODELS:
        for h in spec.HS:
            r, meta = res[h]["rows"].get(m), res[h]["meta"][m]
            for key, name in (("qlike_m17", "QLIKE (М17)"), ("rmse_e4", "RMSE ×10⁴"), ("mae_e4", "MAE ×10⁴")):
                out.append({"модель": m, "h": h, "метрика": name, "значение": None if r is None else r[key], "n_ключей": len(res[h]["keys"]) if r else None,
                            "ряд": meta.get("series_id", ""), "кл": meta.get("kl", ""), "версия": meta.get("label", meta.get("wait", "")),
                            "статус": "посчитано" if r else "ждёт"})
    return out


def same_version_check(rows: list) -> list:
    """Нарушения «одна версия модели на все метрики» и «одно число ключей на горизонт» (G3)."""
    bad = []
    for m in spec.MODELS:
        for h in spec.HS:
            vs = {(r["ряд"], r["кл"], r["версия"]) for r in rows if r["модель"] == m and r["h"] == h}
            if len(vs) != 1:
                bad.append(f"{m} h={h}: версий {len(vs)}")
    for h in spec.HS:
        ns = {r["n_ключей"] for r in rows if r["h"] == h and r["n_ключей"] is not None}
        if len(ns) > 1:
            bad.append(f"h={h}: разное число ключей {sorted(ns)}")
    return bad


def rel_adv(a: float, b: float) -> float:
    """Относительное преимущество A над B, % (общее определение проекта)."""
    return evalq.rel_adv(a, b)


def fin(x) -> bool:
    return x is not None and bool(np.isfinite(x))
