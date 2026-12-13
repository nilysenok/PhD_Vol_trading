"""Р7-T9, дефект № 230 (а), (б): цикл C10 HAR-J.
(а) `--check` отчётов C10 не зависит от sha живого кода и карточки — sha берётся из снимка `decision.json` (класс № 217 (а)): правка комментария в модуле кода не делает `--check` красным;
    мутант «sha из живого кода» (копия `c10_text.py` во временном каталоге) ловится.
(б) `select.accepted` в `decision.json` не содержит имён контролей, когда у их строк флаг принятия — NaN (боевой путь `run_dev` на заглушках расчёта; мутант условия — копия `c10_run.py` во временном каталоге).
Тесты работают на копиях таблиц во временном каталоге; боевые таблицы, реестр, ряды и основное дерево не пишутся."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1c10 import c10_report as RP, c10_run as R0, c10_spec as S, c10_text as TX

SRC = S.DOCS
PKG = "models_v2.gl3v.t1c10"


def load_copy(src_file: str, tmp: Path, name: str, replacements: list):
    """Копия модуля пакета t1c10 во временном каталоге с подменой текста; относительные импорты заменяются абсолютными. Каждая подмена обязана найтись."""
    text = Path(src_file).read_text(encoding="utf-8")
    for old, new, n in replacements:
        assert text.count(old) == n, f"{old!r}: найдено {text.count(old)}, ожидалось {n} — обновить мутант"
        text = text.replace(old, new)
    f = tmp / f"{name}.py"
    f.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- (а) --check не зависит от sha живого кода

@pytest.fixture
def tabs(tmp_path, monkeypatch):
    if not (SRC / "dev_variants.csv").exists() or not (SRC / "decision.json").exists():
        pytest.skip("таблиц цикла 10 нет")
    tables = tmp_path / "tables"
    tables.mkdir()
    for f in list(SRC.glob("*.csv")) + list(SRC.glob("*.json")):
        shutil.copy(f, tables / f.name)
    monkeypatch.setattr(S, "DOCS", tables)
    assert RP.main(["--write"]) == 0
    return tables


def code_sha_with_comment_edit(tmp: Path, module: str = "c10_feat.py") -> str:
    """sha кода как у `S.code_sha`, но по копии файлов пакета, где в одном модуле дописан комментарий (имитация правки комментария после записи отчёта)."""
    d = Path(S.__file__).parent
    cp = tmp / "code_copy"
    cp.mkdir()
    for n in S.CODE_FILES:
        if (d / n).exists():
            shutil.copy(d / n, cp / n)
    with open(cp / module, "a", encoding="utf-8") as f:
        f.write("\n# правка комментария после записи отчёта\n")
    h = hashlib.sha256("".join(f"{n}:{(cp / n).read_bytes().hex()}" for n in S.CODE_FILES if (cp / n).exists()).encode())
    for n in S.EXT:
        h.update(f"{n}:".encode() + (S.G / n).read_bytes())
    return h.hexdigest()


def test_check_stays_green_after_comment_edit_in_code_module(tabs, tmp_path, monkeypatch):
    real = S.code_sha()
    edited = code_sha_with_comment_edit(tmp_path)
    assert edited != real                                                    # правка комментария действительно меняет sha кода
    dec = json.loads((tabs / "decision.json").read_text(encoding="utf-8"))
    before = {f.name: f.read_bytes() for f in tabs.iterdir()}
    monkeypatch.setattr(S, "code_sha", lambda: edited)
    assert RP.main(["--check"]) == 0                                        # отчёт сверяется со снимком, а не с живым кодом
    assert {f.name: f.read_bytes() for f in tabs.iterdir()} == before       # и ничего не пишет
    text = (tabs / "C10_DEV.md").read_text(encoding="utf-8")
    assert dec["code_sha"][:12] in text and edited[:12] not in text         # в отчёте — sha снимка расчёта


def test_check_stays_green_when_card_sha_changes(tabs, monkeypatch):
    monkeypatch.setattr(S, "card_sha", lambda: "0" * 64)
    assert RP.main(["--check"]) == 0


@pytest.mark.parametrize("what", ["code_sha", "card_sha"])
def test_mutant_report_with_live_sha_goes_red_after_code_edit(tabs, tmp_path, monkeypatch, what):
    """Мутант: генератор печатает `S.code_sha()` / `S.card_sha()` вместо снимка — после правки кода `--check` красный."""
    mut = load_copy(TX.__file__, tmp_path, f"c10_text_mut_{what}",
                    [("from . import c10_spec as S", f"from {PKG} import c10_spec as S", 1), (f'dec["{what}"][:12]', f"S.{what}()[:12]", 2)])
    monkeypatch.setattr(RP, "TX", mut)
    snap = json.loads((tabs / "decision.json").read_text(encoding="utf-8"))[what]
    monkeypatch.setattr(S, what, lambda: snap)
    assert RP.main(["--check"]) == 0                                         # пока живой sha равен снимку расчёта — мутанта от честного генератора не отличить...
    monkeypatch.setattr(S, what, lambda: "e" * 64)                           # ...правка кода (карточки) после записи отчёта
    assert RP.main(["--check"]) == 1                                         # мутант краснеет; честный генератор — нет (тест выше)


# ---------------------------------------------------------------- (б) select.accepted без контролей при NaN-флаге

CTRL_NAMES = ["CL", "CM-RS1", "CM-Q1", "CM-RSQ"]
SRC_RUN = R0.__file__
IMPORT_OLD = "from . import c10_eng as E, c10_feat as F, c10_full as FU, c10_h5 as H5, c10_spec as S, c10_tables as TB"
IMPORT_NEW = f"from {PKG} import c10_eng as E, c10_feat as F, c10_full as FU, c10_h5 as H5, c10_spec as S, c10_tables as TB"
COND = 'if r["variant"] in S.SELECT and str(r["accepted"]) == "True"]'


def variants_table() -> pd.DataFrame:
    """Строки правила: варианты — принятие True/False; контроли — флага принятия нет (NaN), как в боевой таблице."""
    rows = [{"variant": "RS1", "accepted": True, "selected": True, "M17": 0.90}, {"variant": "Q1", "accepted": False, "selected": False, "M17": 0.95},
            {"variant": "RSQ", "accepted": True, "selected": False, "M17": 0.91}]
    rows += [{"variant": n, "accepted": np.nan, "selected": False, "M17": 0.93} for n in CTRL_NAMES]
    return pd.DataFrame(rows)


def stub_dev(mod, monkeypatch, tmp: Path, accepted_override=None):
    """Заглушки расчёта: `run_dev` проходит боевой код сборки `decision.json` без счёта и без записи в боевые каталоги."""
    v = variants_table() if accepted_override is None else accepted_override
    draws = pd.DataFrame({"variant": ["RS1", "Q1", "RSQ"], "M17": [0.9, 0.9, 0.9]})
    step = lambda n: {"cand": n, "passed": False, "params": 1, "components": 1, "m17_simple": 1.0}  # noqa: E731
    monkeypatch.setattr(mod, "need_registered", lambda *a, **k: None)
    monkeypatch.setattr(mod.s_calc, "panel", lambda *a, **k: pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03"])}))
    monkeypatch.setattr(mod.F, "read_raw", lambda *a, **k: None)
    monkeypatch.setattr(mod.F, "check_inputs", lambda *a, **k: {"n": 1})
    monkeypatch.setattr(mod.TB, "nest_checks", lambda *a, **k: {"RS1": 0.0})
    monkeypatch.setattr(mod.E, "b0_frame", lambda *a, **k: None)
    monkeypatch.setattr(mod.TB, "select22", lambda *a, **k: ({"dev_variants.csv": v, "dev_draws.csv": draws}, {}))
    monkeypatch.setattr(mod.TB, "simplify22", lambda *a, **k: ([step("J1a"), step("J1b")], [], [], [], {}, {}))
    monkeypatch.setattr(mod.TB, "recommend", lambda steps: None)
    monkeypatch.setattr(mod.H5, "run_one", lambda p, n: (step(n), [], [], [], {}, {}))
    monkeypatch.setattr(mod.H5, "reference", lambda: {"cjfe": {}})
    monkeypatch.setattr(mod.H5, "recommend", lambda steps, cjfe: {"cand": "Cjfe"})
    monkeypatch.setattr(mod, "snapshot_reg", lambda scope: pd.DataFrame({"id": [], "h": [], "scope": []}))
    monkeypatch.setattr(mod, "write_tables", lambda T: None)
    monkeypatch.setattr(mod, "save_series", lambda ser, window: None)
    monkeypatch.setattr(mod, "record", lambda res, h: None)
    out = tmp / "out"
    out.mkdir(exist_ok=True)
    monkeypatch.setattr(mod, "DEC", out / "decision.json")
    monkeypatch.setattr(mod, "INP", out / "inputs.json")
    return out / "decision.json"


def test_select_accepted_has_no_control_names_when_flag_is_nan(tmp_path, monkeypatch):
    dec = stub_dev(R0, monkeypatch, tmp_path)
    assert R0.run_dev() == 0
    acc = json.loads(dec.read_text(encoding="utf-8"))["select"]["accepted"]
    assert acc == ["RS1", "RSQ"]                                             # только принятые варианты; CL, CM-* (NaN) — нет
    assert not set(acc) & set(CTRL_NAMES) and set(acc) <= set(S.SELECT)


def test_select_accepted_empty_when_no_variant_accepted_and_controls_nan(tmp_path, monkeypatch):
    v = variants_table()
    v.loc[v["variant"].isin(S.SELECT), "accepted"] = False
    dec = stub_dev(R0, monkeypatch, tmp_path, accepted_override=v)
    assert R0.run_dev() == 0
    assert json.loads(dec.read_text(encoding="utf-8"))["select"]["accepted"] == []


@pytest.mark.parametrize("cond", ['if bool(r["accepted"])]', 'if str(r["accepted"]) != "False"]', 'if r["variant"] in S.SELECT or str(r["accepted"]) == "True"]'])
def test_mutant_condition_lets_controls_into_accepted_and_is_caught(tmp_path, monkeypatch, cond):
    """Мутанты условия принятия: NaN прочитан как «истина», фильтр по SELECT снят — имена контролей попадают в `select.accepted`; тест (б) это видит."""
    mut = load_copy(SRC_RUN, tmp_path, "c10_run_mut", [(IMPORT_OLD, IMPORT_NEW, 1), (COND, cond, 1)])
    dec = stub_dev(mut, monkeypatch, tmp_path)
    assert mut.run_dev() == 0
    acc = json.loads(dec.read_text(encoding="utf-8"))["select"]["accepted"]
    assert set(acc) & set(CTRL_NAMES) or acc != ["RS1", "RSQ"]               # проверка из теста выше краснеет


def test_full_todo_ignores_control_names_even_if_present_in_old_decision():
    """Потребитель `todo` не принимает имена контролей и из старого `decision.json` (там они есть: снимок запуска до исправления)."""
    from models_v2.gl3v.t1c10 import c10_full as FU

    dec = {"select": {"accepted": ["CL", "CM-RS1", "RS1"]}, "j1": {"steps": []}, "h5": {"steps": []}}
    assert FU.todo(dec) == [("select", "RS1", S.H22, "KL0")]
