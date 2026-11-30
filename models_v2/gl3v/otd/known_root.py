"""Синтетический корень данных с известным ответом: те же пути и столбцы, что читает генератор, числа заданы руками."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from .src import P

MODELS = ("GJR-GARCH", "LSTM", "GRU", "HAR-J", "XGBoost", "LightGBM", "Гибрид")
HS = (1, 5, 22)
GOALS = {("HAR-J", 1): "0.480", ("HAR-J", 5): "0.740", ("HAR-J", 22): "0.900", ("XGBoost", 1): "0.390", ("XGBoost", 5): "0.930",
         ("XGBoost", 22): "1.100", ("LightGBM", 1): "0.370", ("LightGBM", 5): "0.800", ("LightGBM", 22): "0.850",
         ("Гибрид", 1): "0.300", ("Гибрид", 5): "0.600", ("Гибрид", 22): "0.700"}


def _csv(rows: list) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _v(model, sid, role, rec, kl, full, raw, n, dev):
    return {"model": model, "series_id": sid, "role": role, "recommended": rec, "kl": kl, "m17_full_cal": full, "m17_full_raw": raw,
            "n_inputs": float(n), "numbers": {"m17_dev": dev}}


def _fix(h: int) -> dict:
    vs = [_v("HAR-J", "HJ-EX", "exact", h == 22, "KL0" if h == 22 else "KL1", 0.3 + h / 100, 0.4 + h / 100, 25, 0.2 + h / 100),
          _v("XGBoost", "XG-EX", "exact", True, "KL1", 0.35 + h / 100, 0.45, 8, 0.25),
          _v("LightGBM", "LG-EX", "exact", True, "KL0", 0.36 + h / 100, 0.36 + h / 100, 234, 0.26)]
    if h != 22:
        vs.append(_v("HAR-J", "HJ-S", "simple", True, "KL1", 0.31 + h / 100, 0.41, 5, 0.21))
    if h == 1:
        vs.append(_v("XGBoost", "XG-REJ", "extra:простая не принята по (42)", False, "KL1", 0.34, 0.44, 8, 0.24))
    d = {"commit": "c0ffee", "h": h, "release": 8, "versions": vs}
    if h == 5:
        vs.append(_v("HAR-C", "HC-EX", "exact", True, "KL1", 0.6106, 0.7234, 20, 0.37))
    # выпуск R8: блок hybrid на каждом h (id канала T4C8H<h>.F, ступень, M17 full F и B0); B0 h5 = C7 ANC
    d["hybrid"] = {"id": f"T4C8H{h}.F", "stage": {1: "HH½", 5: "P5½", 22: "M22"}[h], "form": "x", "special": "y",
                   "numbers": {"m17_full": {1: 0.3606, 5: 0.6168, 22: 0.9433}[h], "m17_full_b0": {1: 0.3689, 5: 0.6166, 22: 0.9280}[h]}}
    return d


def make(root: Path) -> None:
    """Пишет файлы корня; известные ответы — в `known.EXPECT`."""
    root = Path(root)

    def w(rel, text):
        p = root / (P + rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text if isinstance(text, str) else json.dumps(text, ensure_ascii=False), encoding="utf-8")

    nn = ("GJR-GARCH", "LSTM", "GRU")
    w("SVOD/TSELI.csv", _csv([{"модель": m, "h": h, "окно диссертации": "тест 2019" if m in nn else "full D1", "цель Ж-312": GOALS.get((m, h), "—")} for m in MODELS for h in HS]))
    w("SVOD/STATUSY.csv", _csv([{"модель": m, "h": h, "простая версия": "—"} for m in MODELS for h in HS]))
    w("COVERAGE/STATUSY.csv", _csv([{"модель": m, "h": h, "статус": f"статус {m} {h}"} for m in MODELS for h in HS]))
    w("TAB/TAB_CELLS.csv", _csv([{"таблица": "3.6" if m in nn else "3.7", "строка": "Гибридная" if m == "Гибрид" else m, "столбец": f"H={h}",
                                  "диссертация_печать": f"0,{i}{h}", "статус_воспроизведения": "не совпало" if (m, h) == ("LightGBM", 5) else "совпало"}
                                 for i, m in enumerate(MODELS) for h in HS]))
    w("KAL/KAL_OSN.csv", _csv([{"model": k, "h": h, "series": k.lower(), "selected": "KL1", "M17_full_KL0": 0.9, "M17_full": 0.5 + h / 100}
                              for k in ("GJR", "LSTM", "GRU") for h in HS]))
    for h in HS:
        w(f"FIX/FIX_h{h}.json", _fix(h))
    for h in HS:  # выпуск R9: таблица 2 содержит и h = 22 (до исправления — только точная версия, подмены не было)
        a = _fix(h)
        a["versions"] = [v for v in a["versions"] if v["model"] == "HAR-J" and v["role"] == "exact"]
        if h != 22:
            a["versions"] += [_v("HAR-J", "OLD-RV", "simple", True, "KL1", 0.33 + h / 100, 0.43, 4, 0.23),
                              _v("HAR-J", "OLD-RV2", "extra:прежняя простая (x)", False, "KL1", 0.32, 0.42, 4, 0.22)]
        w(f"FIX/arhiv/FIX_h{h}_5f5e6188.json", a)
    w("STAT/FINAL_ZH1.csv", _csv([{"family": "main", "window": win, "h": h, "hyp": hyp, "hybrid": hy, "base": f"HAR-J {h}", "delta_pct": 1.5, "p1": 0.02,
                                  "p_holm": 0.2, "p_boot": 0.03, "p_boot_holm": 0.3, "status": "частично", "reserve": "нет"}
                                 for win in ("dev", "full") for h in HS for hyp in ("H1.4",)
                                 for hy in ({1: "T4C8H1.F: HH½: D1 над B0", 5: "T4C8H5.F: P5½: ANC (ядро)", 22: "T4C8H22.F: M22: калибровка"}[h],)]))
    w("T4/C7/C7_FULL_STATS.csv", _csv([{"base": "H", "m17_F": f, "m17_base": b, "adv_pct": a, "n_better": 5, "n_worse": 12, "years_better": 5, "n_years": 9,
                                       "p_nw": 0.79, "p_boot": 0.7608, "h": h, "p_holm": 1.0}
                                      for h, f, b, a in ((1, 0.3689, 0.3737, 1.3), (5, 0.6166, 0.6106, -0.988), (22, 0.928, 0.9137, -1.5))]))
    _t4(w)
    _karta(w)
    _t2(w)


def _t4(w) -> None:
    w("T4/C1/C1_R1.csv", _csv([{"scale": "C", "h": 1, "d1_base": 0.25, "d1_alt": 0.24, "name": "X1", "role": "cand", "accepted": "True"},
                              {"scale": "C", "h": 1, "d1_base": 0.24, "d1_alt": 0.23, "name": "D1", "role": "cand", "accepted": "True"},
                              {"scale": "O", "h": 5, "d1_base": 0.40, "d1_alt": 0.41, "name": "P1", "role": "cand", "accepted": "False"}]))
    for f, h in (("C2H1", 1), ("C2", 5), ("C2H22", 22)):
        w(f"T4/C2/{f}_R1.csv", _csv([{"scale": "C", "h": h, "m17_base": 0.3, "m17_alt": 0.29, "name": "P1", "role": "cand", "accepted": "True" if h == 1 else "False"}]))
    for n in (3, 4, 5, 6):
        w(f"T4/C{n}/C{n}_R1.csv", _csv([{"h": h, "m17_base": 0.3 + n / 100, "m17_alt": 0.4, "name": f"S{n}", "role": "cand", "accepted": "False"} for h in HS]))
        w(f"T4/C{n}/C{n}_DEV.md", f"# Гибрид, цикл {n}, счёт dev на шкале О\n")
    w("T4/C7/C7_R1.csv", _csv([{"h": 1, "name": "LIN", "role": "step", "m17_base": 0.2836, "m17_alt": 0.2733, "adv": 0.0363, "p_dm": 2.8e-07, "years_better": 4,
                               "tickers_better": 17, "accepted": "True"},
                              {"h": 5, "name": "ANC", "role": "step", "m17_base": 0.3708, "m17_alt": 0.3682, "adv": 0.00689, "p_dm": 0.0805, "years_better": 3,
                               "tickers_better": 14, "accepted": "True"},
                              {"h": 22, "name": "ANC", "role": "step", "m17_base": 0.5308, "m17_alt": 0.5143, "adv": 0.031, "p_dm": 0.2, "years_better": 2,
                               "tickers_better": 9, "accepted": "False"}]))
    w("T4/C7/C7_DEV.md", "# цикл 7\n\n## h = 1\n\n**Итог.** ступень LIN прошла R1 против F⁰, но не прошла ворота замены: F ≡ B0, М17 dev 0.2725; Λ = КЛ0\n\n"
      "## h = 5\n\n**Итог.** принята ступень ANC (ворот нет); F М17 dev 0.3682 против B0 0.3708; Λ = КЛ0\n\n"
      "## h = 22\n\n**Итог.** ни одна ступень не принята; F ≡ B0, М17 dev 0.5265; Λ = КЛ0\n")
    w("T4/C7/C7_FULL.md", "# итог на full\n\nfull для непринятых ступеней не считался\n")
    for c in (8, 9, 10):  # выпуск R9: таблица циклов читает циклы 8–10 одним правилом
        w(f"T4/C{c}/C{c}_R1.csv", _csv([{"h": h, "slot": "S1", "name": n, "base": "B0", "m17_base": 0.3, "m17_alt": 0.29, "pass": "True" if n == acc else "False"}
                                       for h, acc, names in ((1, "HH½", ("HH", "HH½")), (5, "P5½", ("ANC-L", "P5½")), (22, "M22", ("P22", "M22"))) for n in names]))
        w(f"T4/C{c}/C{c}_DEV.md", f"# цикл {c}\n\n## h = 1\n\n**Итог.** **принят F = HH½** (R1 пройдена): М17 dev 0.2695 против B0 0.2725 (+1.10 %). Точная по (92) не менялась.\n\n"
          "## h = 5\n\n**Итог.** **принят F = P5½**: М17 dev 0.3600 против B0 0.3682 (+2.2 %). Точная по (92) не менялась.\n\n"
          "## h = 22\n\n**Итог.** **принят F = M22**: М17 dev 0.5100 против B0 0.5265 (+3.1 %). Точная по (92) не менялась.\n")
    w("T4/C7/C7_RFIT.csv", _csv([{"run": "ANC", "months": 60, "active": 47, "theta0_share": 0.25, "h": 5}, {"run": "LIN", "months": 60, "active": 47, "theta0_share": 0.05, "h": 1}]))


def _karta(w) -> None:
    w("KARTA_SBER/KARTA.csv", _csv([
        {"id": "K01", "механизм": "смесь", "статус": "отвергнут", "переносим_в_панель_17": "да", "в_главе3": "да: P1, E1", "почему_не_сработал": "", "источник": "s1"},
        {"id": "K02", "механизм": "поправка", "статус": "отвергнут", "переносим_в_панель_17": "нет", "в_главе3": "нет", "почему_не_сработал": "копия бустинга", "источник": "s2"},
        {"id": "K26", "механизм": "вперёд", "статус": "проверка завершена", "переносим_в_панель_17": "—", "в_главе3": "—", "почему_не_сработал": "", "источник": "s3"}]))
    w("T4/C7/ARH7.md", "# ARH7\n\n## 3. x\n\n## 4. Перенос механизмов SBER: механизм → элемент C7 → что не перенесено\n\n"
      "| серия | механизм на SBER (источник) | элемент C7 | h | что не перенесено и почему |\n|---|---|---|---|---|\n"
      "| V7 (cfg8) | якорь w·ℓ (REK1 1.5) | ANC: w·ℓ | 1, 5, 22 | энкодер дорого |\n"
      "| X1 | доверие (REK1 2) | не входит | — | двойной учёт ML |\n\n## 5. Интерфейс\n")


def _t2(w) -> None:
    w("T1/S5/decision.json", {"h1": {"steps": [{"id": "S5-X", "slopes": 3, "params": 5, "components": 1, "jump": True}]}})  # шаги S5 (версии R8 вне SLOZHNOST_V2)
    w("T1/S4/SPEC_MIN.md", "# SPEC\n\nHAR-RV (`OLD-RV`, `OLD-RV2`) — только «контроль».\n")
    rows = [(h, v, f, p) for h in (1, 5) for v, f, p in (("HJ-EX", 8, 25), ("HJ-S", 4, 5), ("OLD-RV", 3, 4), ("OLD-RV2", 3, 4))]
    rows.append(rows[0])  # дубль строки с теми же значениями (в реальном файле есть)
    rows.append((22, "HJ-EX", 8, 25))
    w("T1/S7/decision.json", {"h5": {"steps": []}})  # выпуск R9: решения листов S7 и C10 (в синтетическом корне версий R9 нет)
    w("T1/C10/decision.json", {"j1": {"steps": []}, "h5": {"steps": []}})
    w("T1/C10/dev_inputs.csv", _csv([{"n_rows": 1, "n_tickers": 17}]))
    w("STAT/SLOZHNOST_V2.csv", _csv([{"h": h, "model": "HAR-J", "version": v, "features": f, "params": p} for h, v, f, p in rows]))
    st = lambda c, e, l, u, ok: {"cand": c, "m17_simple": e + l, "m17_exact": e, "loss_pct": l * 100, "upper90_pct": u, "passed": ok}
    w("T1/S3/decision.json", {"h1": {"steps": [st("Ad", 0.28, 0.03, 7.4, False), st("Aw", 0.28, 0.02, 3.5, False), st("Am", 0.28, 0.006, 1.4, False)]}})
    w("T1/S3/S3_DEV.md", "# S3\n\n| кандидат | что меняется |\n|---|---|\n| Ad | без дневного члена d |\n| Aw | без недельного члена w |\n| Am | без месячного члена m |\n")
    w("T1/S4/decision.json", {"h1": {"steps": [st("C1", 0.28, 0.08, 10.9, False)]}, "h5": {"steps": [st("C1", 0.37, 0.05, 11.5, False)]}})
    w("T1/S4/S4_DEV.md", "# S4\n\n### h = 1\n\n| версия | что |\n|---|---|\n| C1 | без калибровки (КЛ0) |\n\n### h = 5\n\n| версия | что |\n|---|---|\n| C1 | без КЛ h5 |\n")
