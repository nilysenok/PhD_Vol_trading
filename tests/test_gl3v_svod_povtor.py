"""Р4-COV п. 3: сводка — LSTM/GRU «не воспроизведено», гибрид «резерв = …», LightGBM h=5, столбец S, гибрид h=1 по C2H1_FULL.md; мутанты."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gl3v_fixt8_lib as L8  # noqa: E402

from models_v2.gl3v.svod import build, hyb, povtor, render  # noqa: E402

NN = {"LSTM": (4284, 3910), "GRU": (4284, 3910)}
NOT_REPRO = "не воспроизведено: исходный запуск не найден, 3910 строк вместо 4284"


def s_cell(text: str, model: str, h: int) -> str:
    """Ячейка S из таблицы «Превышение цели S» (строки без «h=»; горизонт — числом)."""
    for l in text.split("\n"):
        c = [x.strip() for x in l.strip().strip("|").split(" | ")]
        if l.startswith("| ") and len(c) == 4 and c[0] == model and c[1] == str(h):
            return c[3]
    raise AssertionError(f"нет строки S для {model} h={h}")


def fix_rec(model: str, h: int) -> dict:
    """Рекомендованная версия по действующему FIX (68): независимое чтение манифеста."""
    d = json.loads((ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text(encoding="utf-8"))
    got = [v for v in d["versions"] if v["model"] == model and v["recommended"] and v["series_id"] != "T1-C3B-HARC-F"]
    assert len(got) == 1, (model, h)
    return got[0]


def goal(model: str, h: int) -> float:
    with open(ROOT / "docs/otchety/gl3v/SVOD/TSELI.csv", encoding="utf-8", newline="") as f:
        return float(next(r for r in csv.DictReader(f) if r["модель"] == model and int(r["h"]) == h)["цель Ж-312"])


def doc_rows(text: str) -> dict:
    out = {}
    for l in text.split("\n"):
        c = [x.strip() for x in l.split(" | ")]
        if l.startswith("| ") and len(c) > 3 and c[1].startswith("h="):
            out[(c[0][2:], int(c[1][2:]))] = l
    return out


_CACHE: dict = {}


def real_doc(fresh: bool = False) -> str:
    """Сборка занимает ~15 с: боевой текст — один раз на модуль; мутанты собирают заново (fresh=True)."""
    if fresh or "t" not in _CACHE:
        text, probs, _ = build.collect()
        assert text is not None, probs
        if fresh:
            return text
        _CACHE["t"] = text
    return _CACHE["t"]


def test_read_nn_real_numbers():
    nn, probs, _ = povtor.read_nn(ROOT)
    assert not probs and nn == NN


def test_read_nn_refuses_missing_file(tmp_path):
    nn, probs, _ = povtor.read_nn(tmp_path)
    assert nn == {} and probs


def test_note_known_answers():
    assert povtor.note("LSTM", 5, True, 0.435, 0.435, NN) == NOT_REPRO
    assert povtor.note("GRU", 22, True, 0.503, 0.503, NN) == NOT_REPRO
    assert povtor.note("GJR-GARCH", 1, True, 0.501, 0.501, NN) == ""
    assert povtor.note("LightGBM", 5, True, 0.821, 0.821, NN) == ""
    n = povtor.note("LightGBM", 5, False, 0.821, 1.629, NN)
    assert "0,821 не воспроизводится (1,629), причина не установлена" in n
    assert povtor.note("LSTM", 5, True, 0.435, 0.435, None) == ""  # без источника числа строк — прежний вывод


def test_real_svod_lstm_gru_not_reproduced_and_gjr_unchanged():
    r = doc_rows(real_doc())
    for m in ("LSTM", "GRU"):
        for h in (1, 5, 22):
            assert NOT_REPRO in r[(m, h)] and "(совпало с печатью)" not in r[(m, h)], (m, h)
    for h in (1, 5, 22):
        assert "(совпало с печатью)" in r[("GJR-GARCH", h)]
    assert "0,821 не воспроизводится (1,629), причина не установлена" in r[("LightGBM", 5)]


def test_mutant_without_note_leaves_soft_wording_and_is_caught(monkeypatch):
    """Мутант: пометка не выводится — в строке LSTM остаётся «совпало с печатью»; проверка выше его бы не пропустила."""
    monkeypatch.setattr(povtor, "note", lambda *a, **k: "")
    r = doc_rows(real_doc(fresh=True))
    assert "(совпало с печатью)" in r[("LSTM", 1)] and NOT_REPRO not in r[("LSTM", 1)]


def test_real_svod_hybrid_channel_from_manifest_block():
    """Гибрид в своде: число каждого горизонта — из блока `hybrid` манифеста (пересчёт из ряда), id блока назван, резерва нет; S гибрида не определена («—»)."""
    r = doc_rows(real_doc())
    t = real_doc()
    for h in (1, 5, 22):
        hb = L8.hybrid(h)
        assert f"{hb['numbers']['m17_full']:.4f}".replace(".", ",") in r[("Гибрид", h)], h  # число канала — из манифеста, не вписано
        assert "резерв = " not in r[("Гибрид", h)] and not re.search(r"резерв\s*=\s*HAR-J FINAL", r[("Гибрид", h)]), h  # «HAR-J FINAL» в описании канала (LIN = C7 над HAR-J FINAL) — не резерв
        assert s_cell(t, "Гибрид", h) == "—", h
    assert all(L8.hybrid(h)["id"] in r[("Гибрид", h)] for h in (1, 5, 22))  # канал назван id блока; справочный резерв HAR-C R8 в свод не выводит (канал вместо резерва)


def test_s_table_known_answers_and_general_table_unchanged():
    t = real_doc()
    for m, h in (("HAR-J", 1), ("XGBoost", 5), ("HAR-J", 22), ("LightGBM", 5)):  # S — по рекомендованным версиям действующего FIX (68), не вписано руками
        v = fix_rec(m, h)
        assert s_cell(t, m, h) == f"{100 * (goal(m, h) - v['m17_full_cal']) / goal(m, h):.1f}".replace(".", ","), (m, h)
    changed = 0  # мутант «S по прежним рекомендованным (68)»: по архиву c16f76d8 те версии, чей ряд сменился, дают другое S
    for m, h in (("HAR-J", 1), ("XGBoost", 5), ("HAR-J", 22), ("LightGBM", 5), ("XGBoost", 22), ("HAR-J", 5)):
        old = [v for v in json.loads((ROOT / f"docs/otchety/gl3v/FIX/arhiv/FIX_h{h}_c16f76d8.json").read_text(encoding="utf-8"))["versions"]
               if v["model"] == m and v["recommended"] and v["series_id"] != "T1-C3B-HARC-F"]
        new = fix_rec(m, h)
        fmt = lambda v: f"{100 * (goal(m, h) - v['m17_full_cal']) / goal(m, h):.1f}".replace(".", ",")  # noqa: E731
        if len(old) == 1 and old[0]["series_id"] != new["series_id"] and fmt(old[0]) != fmt(new):  # ряд сменился и округлённое S различается
            changed += 1
            assert s_cell(t, m, h) == fmt(new) != fmt(old[0]), (m, h)
    assert changed >= 1
    assert len(render.HEAD_GENERAL) == 12 and render.HEAD_GENERAL[-1] == "Статус завершения"  # старые тесты читают столбцы по индексам
    assert doc_rows(t)[("HAR-J", 1)].rstrip().rsplit(" | ", 1)[-1].startswith("зафиксирован")


def test_s_table_without_smap_gives_dash():
    from models_v2.gl3v.svod import data
    from models_v2.gl3v.svod.known import synth
    t, s, o, src = synth()
    lines, _, _ = data.assemble(t, s, o, src, lambda rel: True)
    rows = render.s_table(lines)[2:]
    assert len(rows) == len(lines) and all(r.rstrip().endswith("| — |") for r in rows)


BLOCK = {"id": "T4C8H9.F", "stage": "S", "form": "f", "special": "sp", "series": [], "frame": {},
         "numbers": {"m17_dev": 0.30, "m17_dev_b0": 0.31, "m17_full": 0.29977, "n_rows_full": 1000}}


def test_parse_block_known_answer_and_refusals():
    """Р8: канал сводки — блок `hybrid` манифеста (прежний разбор таблицы `parse_md` из итога цикла удалён, Р7-W8); `hyb.parse` — известный ответ и отказы."""
    p = []
    h = hyb.parse(9, BLOCK, "FIX_h9.json", p)
    assert p == [] and (h.id, h.m17, h.dev_f, h.dev_b0, h.keys) == ("T4C8H9.F", 0.29977, 0.30, 0.31, 1000)
    for key in ("numbers", "frame", "id"):  # нет обязательного поля — отказ с причиной
        p = []
        assert hyb.parse(9, {k: v for k, v in BLOCK.items() if k != key}, "x.json", p) is None and key in p[0]
    p = []
    assert hyb.parse(9, {**BLOCK, "numbers": {**BLOCK["numbers"], "m17_full": "abc"}}, "x.json", p) is None and "m17_full" in p[0]
    p = []
    assert hyb.parse(9, None, "x.json", p) is None and p
