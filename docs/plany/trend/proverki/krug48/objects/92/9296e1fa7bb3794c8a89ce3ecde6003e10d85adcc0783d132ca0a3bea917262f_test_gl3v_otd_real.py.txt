"""Р6-OTD: на реальном корне каждая ячейка таблиц отчёта равна источнику (независимое чтение файлов)."""
from __future__ import annotations

import csv
import io
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import build  # noqa: E402

G = ROOT / "docs/otchety/gl3v/"
MODELS = ("GJR-GARCH", "LSTM", "GRU", "HAR-J", "XGBoost", "LightGBM", "Гибрид")


def rd(rel):
    with open(G / rel, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fx(h):
    return json.loads((G / f"FIX/FIX_h{h}.json").read_text(encoding="utf-8"))


def out(name):
    with open(G / "OTD" / name, encoding="utf-8", newline="") as f:
        r = list(csv.reader(f))
    return r[0], r[1:]


def c4(x, nd=4):
    return f"{float(x):.{nd}f}".replace(".", ",")


def test_check_passes_on_real_root():
    assert build.cmd_check() == 0


def test_t1_cells_equal_sources():
    cols, rows = out("OTD_T1.csv")
    assert cols == ["Модель", "Горизонт", "Диссертация", "Текущая М17", "Лучшая версия", "Простая версия", "Цель", "Статус"]
    assert len(rows) == 21  # 7 моделей × 3 h (R7 добавлял строку «Гибрид: резерв HAR-C» — с R8 резерва нет)
    ts, st, cells = rd("SVOD/TSELI.csv"), rd("COVERAGE/STATUSY.csv"), rd("TAB/TAB_CELLS.csv")
    kal = {(r["model"], r["h"]): r for r in rd("KAL/KAL_OSN.csv")}
    for m in MODELS:
        for h in (1, 5, 22):
            r = next(x for x in rows if x[0] == m and x[1] == str(h))
            t = next(x for x in ts if x["модель"] == m and x["h"] == str(h))
            goal = t["цель Ж-312"]
            assert r[6] == ("—" if goal == "—" else c4(goal, 3))
            tab = "3.6" if t["окно диссертации"] == "тест 2019" else "3.7"
            pr = next(x for x in cells if x["таблица"] == tab and x["строка"] == ("Гибридная" if m == "Гибрид" else m) and x["столбец"] == f"H={h}")
            assert r[2].startswith(pr["диссертация_печать"] + " (")
            stat = next(x for x in st if x["модель"] == m and x["h"] == str(h))["статус"]
            assert stat in r[7]
            if m in ("GJR-GARCH", "LSTM", "GRU"):
                k = kal[({"GJR-GARCH": "GJR"}.get(m, m), str(h))]
                assert r[3] == f"без КЛ {c4(k['M17_full_KL0'])}; с {k['selected']} {c4(k['M17_full'])}" and r[7].startswith("фиксация")
            elif m != "Гибрид":
                vs = [v for v in fx(h)["versions"] if v["model"] == m]
                rec = next(v for v in vs if v["recommended"])
                ex = next(v for v in vs if v["role"] == "exact")
                assert r[3].startswith(f"{c4(rec['m17_full_cal'])} ({rec['series_id']};")
                assert r[4].startswith(f"{ex['series_id']}: {c4(ex['m17_full_cal'])} ({ex['kl']}")
                sim = [v for v in vs if v["role"] == "simple"]
                assert r[5].startswith(f"{sim[0]['series_id']}: {c4(sim[0]['m17_full_cal'])}") if sim else r[5].startswith("—")
    for h in (1, 5, 22):  # R8: канал гибрида на каждом h — блок `hybrid` манифеста (число и id из манифеста); резервных строк нет
        hb = fx(h)["hybrid"]
        r = next(x for x in rows if x[0] == "Гибрид" and x[1] == str(h))
        assert r[3].startswith(f"{c4(hb['numbers']['m17_full'])} ({hb['id']}") and r[4].startswith(hb["id"]), h
        assert "резерв" not in r[7] and "резерв =" not in r[4], h
    assert not any(x[0].startswith("Гибрид:") for x in rows)  # строки «Гибрид: резерв …» выпуска R7 с R8 нет: канал вместо резерва
    for x in rows:  # ни одна строка резерва не названа достижением
        if x[0].startswith("Гибрид") and "резерв" in x[7]:
            assert "цель достигнута" not in x[7]


@pytest.mark.xfail(strict=True, reason="ждёт Р7-W8: STAT/SLOZHNOST_V2.csv не пересобран под R8, нет T1S5.h1.Z.K1E1 (RED_R8.md № 3); снять метку после пересборки")
def test_t2_cells_equal_sources():
    cols, rows = out("OTD_HARJ.csv")
    ix = {c: i for i, c in enumerate(cols)}
    v2 = rd("STAT/SLOZHNOST_V2.csv")
    spec = (G / "T1/S4/SPEC_MIN.md").read_text(encoding="utf-8")
    harrv = set(re.findall(r"`([^`]+)`", re.search(r"HAR-RV \(([^)]*)\)", spec).group(1)))
    assert {"T1S.S1", "T1S2.R1", "T1-U5-K6x0"} <= harrv
    ver = [r for r in rows if r[ix["раздел"]] == "версии"]
    ids = {(r[ix["Версия"]], r[ix["Горизонт"]]) for r in ver}
    assert {("T1S.S1", "1"), ("T1S2.R1", "1"), ("T1S4.h1.R1", "1"), ("T1-U5-K6x0", "5"), ("T1S4.h5.Cjfe", "5"), ("T1-FULL-FINAL", "1"), ("T1-FULL-FINAL", "5")} <= ids
    for r in ver:
        sid, h = r[ix["Версия"]], r[ix["Горизонт"]]
        f = next(x for x in v2 if x["model"] == "HAR-J" and x["h"] == h and x["version"] == sid)
        assert (r[ix["Признаков"]], r[ix["Параметров модели (без слоя КЛ)"]]) == (f["features"], f["params"])
        assert (r[ix["Компонента скачков"]] == "да") == (sid not in harrv)
        src = r[ix["Фаза"]]
        d = json.loads((G / (f"FIX/arhiv/FIX_h{h}_5f5e6188.json" if src.startswith("до") else f"FIX/FIX_h{h}.json")).read_text(encoding="utf-8"))
        v = next(x for x in d["versions"] if x["model"] == "HAR-J" and x["series_id"] == sid)
        assert r[ix["М17 full"]] == c4(v["m17_full_cal"]) and r[ix["М17 dev"]] == c4(v["numbers"]["m17_dev"])
    s3 = json.loads((G / "T1/S3/decision.json").read_text(encoding="utf-8"))["h1"]["steps"]
    s4 = json.loads((G / "T1/S4/decision.json").read_text(encoding="utf-8"))
    for r in (x for x in rows if x[ix["раздел"]] == "абляция"):
        name, h = r[ix["Версия"]].split(" ")[0], r[ix["Горизонт"]]
        s = next(x for x in (s3 if "S3" in r[ix["Версия"]] else s4[f"h{h}"]["steps"]) if x["cand"] == name)
        assert r[ix["Потеря на dev, %"]] == c4(s["loss_pct"], 2) and r[ix["М17 dev"]] == c4(s["m17_simple"])
    assert {r[ix["Версия"]] for r in rows if r[ix["раздел"]] == "абляция"} >= {"Ad (S3)", "Aw (S3)", "Am (S3)", "C1 (S4)"}


def test_t3_cells_equal_sources():
    _, rows = out("OTD_HYB.csv")
    got = {(r[0], r[1], r[2]): r[3] for r in rows}
    zh = [r for r in rd("STAT/FINAL_ZH1.csv") if r["family"] == "main"]
    for r in zh:
        key = ("(в) сравнение", f"{r['window']} | {r['h']} | {r['hyp']}")
        assert got[key + ("Δ, % (плюс — лучше базы)",)] == c4(r["delta_pct"], 3)
        assert got[key + ("Резерв",)] == r["reserve"] and got[key + ("Статус",)] == r["status"]
    hyb5 = fx(5)["hybrid"]  # строка «ANC | 5» — собственный итог C7 (C7_FULL_STATS, база H = HAR-C); R8: канал h5 — P5½, его B0 = итог C7 ANC; R9: канал h5 — F5c цикла 9, B0 — P5½ (не ANC)
    hy = hyb5["numbers"]
    st7 = next(r for r in rd("T4/C7/C7_FULL_STATS.csv") if r["h"] == "5" and r["base"] == "H")
    assert got[("(б) ANC и LIN", "ANC | 5", "М17 full ступени")] == c4(st7["m17_F"])
    if hyb5["frame"]["base"]["col"] == "lanc":  # B0 блока — столбец ANC: число ступени совпадает с B0 блока (только у R8); иначе B0 — другой ряд и равенства нет по определению
        assert c4(st7["m17_F"]) == c4(hy["m17_full_b0"])
    else:
        assert "ANC" not in hyb5["frame"]["base"]["label"]  # у каналов R9 опорного ряда ANC нет ((125) Б3)
    assert got[("(б) ANC и LIN", "ANC | 5", "М17 full базы (B0)")] == c4(st7["m17_base"])
    assert got[("(б) ANC и LIN", "LIN | 1", "М17 full ступени")].startswith("не считалось")
    rf = {(r["run"], r["h"]): r for r in rd("T4/C7/C7_RFIT.csv")}
    assert got[("(б) ANC и LIN", "LIN | 1", "Доля отказов θ = 0")].startswith(c4(float(rf[("LIN", "1")]["theta0_share"]) * 100, 1) + " %")
    r1 = {(r["name"], r["h"]): r for r in rd("T4/C7/C7_R1.csv")}
    assert got[("(б) ANC и LIN", "ANC | 5", "М17 dev ступени")] == c4(r1[("ANC", "5")]["m17_alt"])
    assert got[("(б) ANC и LIN", "LIN | 1", "М17 dev ступени")] == c4(r1[("LIN", "1")]["m17_alt"])
    karta = rd("KARTA_SBER/KARTA.csv")
    assert len([k for k in got if k[0] == "(г2) карта SBER" and k[2] == "Статус на SBER"]) == len(karta)
    for k in karta:
        assert got[("(г2) карта SBER", k["id"], "Статус на SBER")] == k["статус"]
        assert got[("(г2) карта SBER", k["id"], "В главе 3")] == k["в_главе3"].strip()
    for n, files in ((1, ["C1/C1_R1.csv"]), (2, ["C2/C2H1_R1.csv", "C2/C2_R1.csv", "C2/C2H22_R1.csv"]), (4, ["C4/C4_R1.csv"])):
        total = sum(len(rd("T4/" + f)) for f in files)
        assert sum(int(v) for k, v in got.items() if k[0] == "(а) циклы" and k[1].startswith(f"C{n} |") and k[2] == "Строк правила R1") == total
    assert got[("(а) циклы", "C7 | 1 | О", "Что принято")] == "ничего" and got[("(а) циклы", "C7 | 5 | О", "Что принято")] == "ANC"


@pytest.mark.parametrize("name", ["OTD_T1", "OTD_HARJ", "OTD_HYB"])
def test_md_header_status_inputs_code(name):
    md = (G / "OTD" / f"{name}.md").read_text(encoding="utf-8")
    assert "Статус: **разработка, после аудита.**" in md and re.search(r"Код: git [0-9a-f]{40}", md)
    for rel in re.findall(r"`(docs/otchety/gl3v/[^`]+)` ([0-9a-f]{12})", md):
        import hashlib
        assert hashlib.sha256((ROOT / rel[0]).read_bytes()).hexdigest()[:12] == rel[1], rel[0]
