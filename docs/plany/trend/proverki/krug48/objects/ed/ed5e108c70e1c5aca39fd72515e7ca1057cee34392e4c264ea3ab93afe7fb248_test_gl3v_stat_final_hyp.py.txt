"""Р4-DMF: Ж5 (`final_hyp`) — десять столбцов блока, пять статусов, резерв (47) ⇒ «недостаточно данных», числа не вписаны в генератор."""
import ast
import csv
from pathlib import Path

import gl3v_fixt8_lib as L8
import pytest

from models_v2.gl3v.stat import final_hyp as FH, final_stat as FS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/otchety/gl3v/STAT"
STATUSES = set(FS.STATUS) | {FS.NO_DATA}


def row(**kw):
    base = {"data": "да", "reserve": False, "status_raw": FS.STATUS[2], "h": 1, "window": "full", "family": "main", "hybrid": "T4C4K.F", "note": "",
            "m17_base": 0.37, "m17_new": 0.36, "delta_pct": 2.7, "dm_hln": 2.1, "p1": 0.02, "p_holm": 0.03, "p_boot": 0.01, "p_boot_holm": 0.02, "ci_lo": 0.5, "ci_hi": 5.0}
    return base | kw


def test_conclusion_known_answers():
    assert FH.conclusion(row()).startswith(FS.STATUS[2]) and "Ж7" in FH.conclusion(row())  # подтверждена — с оговоркой об отложенной проверке
    assert FH.conclusion(row(status_raw=FS.STATUS[0])) == FS.STATUS[0]
    res = FH.conclusion(row(reserve=True, hybrid="резерв = HAR-C (…)"))
    assert res.startswith(FS.NO_DATA) and "резерв = HAR-C" in res  # резерв гибрида (47): статус не «подтверждена»
    assert FH.conclusion(row(data="нет", note="нет файла x")) == f"{FS.NO_DATA}: нет файла x"
    assert FH.status_row(row(reserve=True)) == FS.NO_DATA and FH.status_row(row()) == FS.STATUS[2]


def test_row5_has_ten_block_columns_first_and_formats():
    r = FH.row5(row(), "H1.4: …", 123)
    assert list(r)[:10] == ["Гипотеза", "Горизонт", "QLIKE эталона", "QLIKE новой", "Δ, %", "DM", "p", "p скорр.", "Доверительный интервал", "Вывод"]
    assert r["Горизонт"] == "h1" and r["Доверительный интервал"] == "[0.50; 5.00] % (95 %, бутстрап)" and r["n_registry"] == 123
    assert FH.pfmt(3e-6) == "<0.0001" and FH.pfmt(0.0123) == "0.0123"


def test_h1_total_rules():
    ok, no = row(), row(status_raw=FS.STATUS[0])
    res = row(reserve=True)
    assert FH.h1_total([ok, ok, ok], 1)["Вывод"].startswith(FS.STATUS[2])
    assert FH.h1_total([ok, res, res], 1)["Вывод"].startswith(FS.STATUS[1])  # на части h «недостаточно данных» — не выше «частично»
    assert FH.h1_total([no, res, res], 1)["Вывод"].startswith(FS.STATUS[0])
    assert FH.h1_total([row(status_raw=FS.STATUS[1]), no, no], 1)["Вывод"].startswith(FS.STATUS[1])


def test_ni_rows_known_answer(tmp_path):
    p = tmp_path / "ni.csv"
    cols = ["h", "model", "exact_id", "simple_id", "m17_exact", "m17_simple", "loss_pct", "upper90_pct", "accepted", "base_role", "verdict"]
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerow({"h": 1, "model": "M", "exact_id": "E", "simple_id": "S", "m17_exact": 0.4, "m17_simple": 0.4004, "loss_pct": 0.1, "upper90_pct": 0.3, "accepted": "да",
                    "base_role": "точная = наиболее точная (59)", "verdict": "принята простая (а и б)"})
        w.writerow({"h": 5, "model": "M", "verdict": "пары нет: версия одна"})
    a, b = FH.ni_rows(p, 7)
    assert a["Δ, %"] == "-0.10" and a["Вывод"].startswith(FS.STATUS[2]) and "Λ ≤ 0.30 %" in a["Доверительный интервал"]  # Δ = −Λ: простая хуже на 0,1 %
    assert b["Вывод"].startswith(FS.NO_DATA) and b["DM"] == "—"


def test_real_zh5_statuses_only_from_five_and_all_hypotheses_present():
    with open(OUT / "FINAL_ZH5.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0])[:10] == FH.COLS5[:10]
    assert all(FH.status_head(r["Вывод"]) in STATUSES for r in rows) and not any("требуется независимая оценка" in r["Вывод"].split(";")[0] for r in rows)
    for hyp in ["H1 (официальная формулировка): гибрид", "H1.1:", "H1.2:", "H1.3:", "H1.4:", "H1.5:", "H1.6:", "H1.7:", "H1.8:", "Гибрид против GJR", "Гибрид против LSTM", "Гибрид против GRU"]:
        got = [r["Горизонт"] for r in rows if r["Гипотеза"].startswith(hyp)]
        assert got == ["h1", "h5", "h22"], hyp
    reserve = [r for r in rows if r["Горизонт"] in ("h5", "h22") and r["family"] in ("main", "extended") and r["hybrid"].startswith("резерв")]
    no_block = {f"h{h}" for h in (5, 22) if not L8.hybrid(h)}  # резерв там, где в манифесте нет блока канала (R7: h22; R8: каналы на всех h, резерва нет)
    assert {r["Горизонт"] for r in reserve} == no_block and all(r["Вывод"].startswith(FS.NO_DATA) for r in reserve)  # резерв ⇒ «недостаточно данных»
    ids = {f"h{h}": L8.hybrid(h)["id"] for h in (1, 5, 22) if L8.hybrid(h)}
    got_ids = [r for r in rows if r["family"] in ("main", "extended") and r["Горизонт"] in ids]
    assert got_ids and all(r["hybrid"].startswith(ids[r["Горизонт"]]) for r in got_ids)  # канал в строке — id блока манифеста своего горизонта


def typed_numbers(src: str, values: set) -> list:
    return [n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, float) and round(n.value, 4) in values]


def test_no_result_numbers_typed_into_generator():
    with open(OUT / "FINAL_ZH1.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    vals = {round(float(r["m17_new"]), 4) for r in rows} | {round(float(r["m17_base"]), 4) for r in rows}
    assert vals
    for p in (ROOT / "models_v2/gl3v/stat").glob("final*.py"):
        assert typed_numbers(p.read_text(encoding="utf-8"), vals) == [], p.name
    mutant = f"x = {sorted(vals)[0]}\n"  # мутант: число результата вписано в генератор
    assert typed_numbers(mutant, vals) == [sorted(vals)[0]]
    with pytest.raises(AssertionError):
        assert typed_numbers(mutant, vals) == []
