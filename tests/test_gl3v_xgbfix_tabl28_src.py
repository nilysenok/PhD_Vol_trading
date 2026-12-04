"""Проект таблицы 2.8: графа «источник значения исходной спецификации» (скрипт, строка) и пометка, что `best_params.json` не используется ни одним скриптом.

Поиск упоминаний — собственный (не `spec_orig`): регулярное выражение и обход файлов независимы от генератора.
"""
from __future__ import annotations

import re

import pandas as pd

from models_v2.gl3v.xgbfix import tabl28_build as TB, tabl28_run as TR

ROOT = TB.ROOT
SRC = TB.SRC_ORIG


def table() -> pd.DataFrame:
    return pd.read_csv(TR.OUT / TR.CSV, dtype=str, keep_default_na=False)


def test_original_source_column_points_to_script_line_that_opens_params_json():
    t = table()
    lines = (ROOT / TB.WF).read_text(encoding="utf-8").splitlines()
    on_params = t[t["исходная: источник"].str.startswith("moex_volatility/models/xgboost/params_h")]
    assert len(on_params) > 0 and (t.loc[~t.index.isin(on_params.index), SRC] == "—").all()  # у остальных ячеек источник — в графе «исходная: источник»
    for _, r in on_params.iterrows():
        m = re.fullmatch(r"(\S+)#строка (\d+) \(открывает models/xgboost/params_h(\d+)\.json: (\S+)\)", r[SRC])
        assert m, r[SRC]
        path, n, h, pfile = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        assert path == TB.WF and h == r["h"] and pfile.startswith(f"moex_volatility/models/xgboost/params_h{h}.json")
        assert "params_h{h}.json" in lines[n - 1] and "open(" in lines[n - 1]  # строка скрипта действительно открывает файл (цикл по h)
        assert (ROOT / pfile.split("#")[0]).exists()
    assert (ROOT / "moex_volatility/scripts/walk_forward_full.py").read_text(encoding="utf-8").splitlines()[109] == lines[109]  # копия в scripts/ — та же строка 110


def own_scan() -> tuple:
    """Независимый поиск: строки с `best_params.json` (не `<этап>_best_params.json`) в .py под moex_volatility и scripts, разбитые на запись (`'w'`) и прочее."""
    wr, other = [], []
    rx = re.compile(r"(?<![\w])best_params\.json")
    for root in (ROOT / "moex_volatility", ROOT / "scripts"):
        for p in sorted(root.rglob("*.py")):
            for i, s in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if rx.search(s):
                    (wr if re.search(r"""['"]w['"]""", s) else other).append(f"{p.relative_to(ROOT)}:{i}")
    return wr, other


def test_best_params_json_is_never_read_by_scripts_and_note_in_md():
    wr, other = own_scan()
    assert wr == ["moex_volatility/results/final/code/03_train_boosting.py:186", "moex_volatility/results/final/code/03_train_boosting.py:236"] and other == []
    b = pd.read_csv(TR.OUT / TR.BEST, dtype=str)
    assert sorted(b["упоминание best_params.json"]) == sorted(wr) and (b["режим"].str.startswith("запись")).all()
    md = (TR.OUT / TR.MD).read_text(encoding="utf-8")
    assert "ни одним скриптом не используется (чтений нет)" in md and "walk_forward_full.py`, строка 110" in md and "совпадает 1 из 24" in md
    s = pd.read_csv(TR.OUT / TR.SVERKA, dtype=str)
    assert (s["совпадает с best_params.json"] == "да").sum() == 1 and len(s) == 24  # значения второго файла — другие


def test_note_says_used_when_a_read_is_found_mutant_caught():
    t, s = pd.read_csv(TR.OUT / TR.SVERKA, dtype=str), pd.read_csv(TR.OUT / TR.BEST, dtype=str)
    fake = pd.concat([s, pd.DataFrame([{TB.BEST_COLS[0]: "scripts/x.py:1", TB.BEST_COLS[1]: "чтение", TB.BEST_COLS[2]: "поиск"}])], ignore_index=True)
    text = "\n".join(TR.best_lines(t, fake))
    assert "ни одним скриптом не используется" not in text and "читается 1 раз(а): scripts/x.py:1" in text  # найденное чтение меняет формулировку, а не скрывается
    assert "ни одним скриптом не используется (чтений нет)" in "\n".join(TR.best_lines(t, s))


def test_source_column_path_must_exist_and_missing_caught():
    T = TB.build()
    assert TB.missing_sources(T) == []
    bad = T.copy()
    i = bad.index[bad[SRC] != "—"][0]
    bad.loc[i, SRC] = bad.loc[i, SRC].replace("walk_forward_full.py", "нет_такого_скрипта.py")
    assert any(SRC in b for b in TB.missing_sources(bad))
