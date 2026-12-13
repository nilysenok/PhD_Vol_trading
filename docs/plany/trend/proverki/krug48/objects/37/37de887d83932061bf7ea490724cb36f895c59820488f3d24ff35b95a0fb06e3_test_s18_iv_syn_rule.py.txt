"""IV-SYN, тестировщик: правило допуска (а), (в) выведено из таблицы разд. 6 с константами спецификации; подмена порога ловится; запись `S.IV.SYN` = `S_IV_SYN.csv` (Y.G4).
Тесты ничего не пишут в data/, docs/, реестр, CHECKPOINT: запись — во временный каталог (подмена CSV и CKPT, № 145)."""
import hashlib
import json
import re
import shutil

import pandas as pd
import pytest

from models_v2.s18 import iv_syn as SY
from models_v2.s18 import r_reg as RR

SPEC = SY.SPEC.read_text(encoding="utf-8")


def table(**over) -> dict:
    """Значения ключей на границе допуска (спецификация разд. 6: сильный share 0,15, Δ < 0; нулевой ≥ −0,15 %)."""
    v = {"S.strong.IV.share": 0.29, "S.strong.IV.dq_pct": -0.53, "S.strong.IVP.dq_pct": -0.035, "S.null.IV.dq_pct": 0.233, "S.null.IVP.dq_pct": 0.032}
    v.update(over)
    return v


def test_constants_equal_the_numbers_of_the_spec_table():
    """Подмена порога в коде ловится: число берётся из строк (а), (в) таблицы разд. 6, не из кода."""
    sec = SPEC.split("## 6.")[1].split("## 7.")[0]
    a = [r for r in sec.splitlines() if r.startswith("| (а)")][0]
    v = [r for r in sec.splitlines() if r.startswith("| (в)")][0]
    assert float(re.search(r"≥ \*\*([0-9,]+)\*\*", a).group(1).replace(",", ".")) == SY.SHARE_MIN
    assert float(re.search(r"≥ \*\*−([0-9,]+) %\*\*", v).group(1).replace(",", ".")) == -SY.NULL_MIN
    assert float(re.search(r"min u\* < ([0-9,]+)", sec).group(1).replace(",", ".")) == SY.UMIN_STOP
    assert SY.REPS == 8


def test_admission_known_answer_passes_on_calibration_values():
    r = SY.admission(table())
    assert r["a"] and r["v"] and r["admitted"]


@pytest.mark.parametrize("over,key,expect", [
    ({"S.strong.IV.share": 0.1499}, "a", False), ({"S.strong.IV.share": 0.15}, "a", True),        # share ≥ 0,15 включительно
    ({"S.strong.IV.dq_pct": 0.0}, "a", False), ({"S.strong.IV.dq_pct": -1e-9, "S.strong.IVP.dq_pct": 0.0}, "a", True),   # Δ к IVC строго < 0
    ({"S.strong.IVP.dq_pct": -0.60}, "a", False),                  # IV хуже IVP: Δ(IV − IVP) = −0,53 + 0,60 > 0
    ({"S.strong.IVP.dq_pct": -0.53}, "a", False),                  # равенство — не «< 0»
    ({"S.null.IV.dq_pct": -0.1501}, "v", False), ({"S.null.IV.dq_pct": -0.15}, "v", True),        # ≥ −0,15 % включительно
    ({"S.null.IVP.dq_pct": -0.1501}, "v", False), ({"S.null.IVP.dq_pct": -0.15}, "v", True),
])
def test_admission_boundaries_follow_the_table(over, key, expect):
    assert SY.admission(table(**over))[key] is expect


def test_admission_is_conjunction_of_a_and_v():
    assert not SY.admission(table(**{"S.null.IV.dq_pct": -0.5}))["admitted"]
    assert not SY.admission(table(**{"S.strong.IV.share": 0.0}))["admitted"]


def test_mutation_substituted_threshold_is_caught(monkeypatch):
    """Подмена порога share 0,15 → 0,05 или нулевого −0,15 → −0,50: граничные тесты падают."""
    bad = table(**{"S.strong.IV.share": 0.10})
    assert not SY.admission(bad)["a"]
    monkeypatch.setattr(SY, "SHARE_MIN", 0.05)
    assert SY.admission(bad)["a"]                                  # мутант пропускает — значит честные границы выше его ловят
    monkeypatch.setattr(SY, "SHARE_MIN", 0.15)
    bad2 = table(**{"S.null.IV.dq_pct": -0.4})
    assert not SY.admission(bad2)["v"]
    monkeypatch.setattr(SY, "NULL_MIN", -0.5)
    assert SY.admission(bad2)["v"]


def test_mutation_ivp_check_dropped_or_compared_to_wrong_base_is_caught():
    """IV хуже IVP при хорошем Δ к IVC: допуск (а) обязан отказать (контроль разрушения информации)."""
    v = table(**{"S.strong.IV.dq_pct": -0.50, "S.strong.IVP.dq_pct": -0.70})
    r = SY.admission(v)
    assert r["a_vals"]["d_ivp"] > 0 and not r["a"]


def rows_for(v):
    return [(k, x, "допуск") for k, x in v.items()] + [("S.strong.umin", 0.785, "допуск"), ("S.real.umin", 0.908, "допуск")]


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    ck = tmp_path / "CHECKPOINT.json"
    shutil.copy(RR.CKPT, ck)
    monkeypatch.setattr(RR, "CKPT", ck)
    monkeypatch.setattr(SY, "CSV", tmp_path / "S_IV_SYN.csv")
    return tmp_path, ck


def test_write_merges_key_equal_to_csv_and_keeps_other_keys_bytewise(sandbox, monkeypatch):
    tmp, ck = sandbox
    before = json.loads(ck.read_text(encoding="utf-8"))
    monkeypatch.setattr(SY, "run", lambda reps=8: rows_for(table()))
    adm = SY.write(8)
    after_raw = ck.read_text(encoding="utf-8")
    after = json.loads(after_raw)
    assert after_raw == RR._dump(after)                                       # формат sort_keys / indent 1 сохранён
    assert {k: v for k, v in after.items() if k != SY.KEY} == {k: v for k, v in before.items() if k != SY.KEY}
    key, csv = after[SY.KEY], SY.CSV
    assert key["csv_sha256"] == hashlib.sha256(csv.read_bytes()).hexdigest()
    rows = pd.read_csv(csv)
    v ={k: float(x) for k, x in zip(rows["key"], rows["value"])}
    again = SY.admission(v)
    assert key["admitted"] is again["admitted"] is adm["admitted"] and key["a"] is again["a"] and key["v"] is again["v"]


def test_mutation_csv_edited_after_write_breaks_key_consistency(sandbox, monkeypatch):
    tmp, ck = sandbox
    monkeypatch.setattr(SY, "run", lambda reps=8: rows_for(table()))
    SY.write(8)
    key = json.loads(ck.read_text(encoding="utf-8"))[SY.KEY]
    assert key["csv_sha256"] == hashlib.sha256(SY.CSV.read_bytes()).hexdigest()
    SY.CSV.write_text(SY.CSV.read_text(encoding="utf-8").replace("0.29", "0.31", 1), encoding="utf-8")
    assert key["csv_sha256"] != hashlib.sha256(SY.CSV.read_bytes()).hexdigest()


def test_write_with_failed_admission_records_failure_not_silence(sandbox, monkeypatch):
    tmp, ck = sandbox
    monkeypatch.setattr(SY, "run", lambda reps=8: rows_for(table(**{"S.strong.IV.share": 0.05})))
    SY.write(8)
    key = json.loads(ck.read_text(encoding="utf-8"))[SY.KEY]
    assert key["a"] is False and key["admitted"] is False
