"""Р4-NI2, пп. 1–2: `NI_FIX.csv` по одному определению зёрен (61) и базе (59); решения (42) сверены с `T1/S/decision.json` и `U/S/S_DEV.md` (Д2).
Читает боевые `NI_FIX.csv`, манифесты FIX и отчёты; ряды не пересчитывает (кроме мутанта на базу)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from models_v2.gl3v.stat import ni_fix as N

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/otchety/gl3v"


def ni_rows() -> list:
    with open(DOCS / "STAT/NI_FIX.csv", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["exact_id"]]


def man(h: int) -> list:
    return json.loads((DOCS / f"FIX/FIX_h{h}.json").read_text(encoding="utf-8"))["versions"]


def test_pair_m17_equals_manifest_mean_of_seed_m17():
    """Среднее потерь по зёрнам даёт М17 манифеста (среднее М17 зёрен) — прежнее первое зерно не давало (T3-FULL h5: 0,4058 против 0,4036)."""
    rows = ni_rows()
    assert len(rows) == len([p for p in N.PAIRS]) > 0  # строк пар — по объявленному списку (после R5, R6 их больше 7)
    for r in rows:
        h = int(r["h"])
        ve = next(v for v in man(h) if (v["series_id"], v["kl"]) == (r["exact_id"], r["exact_kl"]))  # числа — из манифеста FIX, не из столбцов самого файла
        vs = next(v for v in man(h) if (v["series_id"], v["kl"]) == (r["simple_id"], r["simple_kl"]))
        assert abs(float(r["m17_exact"]) - ve["numbers"]["m17_dev"]) < 1e-9, (r["h"], r["model"])
        assert abs(float(r["m17_simple"]) - vs["numbers"]["m17_dev"]) < 1e-9, (r["h"], r["model"])


def test_known_values_after_seed_fix_vs_verify_r4():
    """Числа проверяющего при определении «среднее потерь зёрен» (VERIFY_R4 Д1): XGB h1 0,65 / 2,74; XGB h5 −8,03 / 0,21; LGB h5 −6,70 / −0,16."""
    by = {(r["h"], r["model"]): r for r in ni_rows()}
    for key, loss, up in ((("1", "XGBoost"), 0.65, 2.74), (("5", "XGBoost"), -8.03, 0.21), (("5", "LightGBM"), -6.70, -0.16)):
        assert float(by[key]["loss_pct"]) == pytest.approx(loss, abs=0.006), key
        assert float(by[key]["upper90_pct"]) == pytest.approx(up, abs=0.006), key


def test_base_is_most_accurate_by_dev_in_manifest():
    """(59): `base_id` — версия модели с наименьшим М17 dev по манифесту; HAR-C — отдельная модель."""
    for r in ni_rows():
        h = int(r["h"])
        ve = next(v for v in man(h) if (v["series_id"], v["kl"]) == (r["exact_id"], r["exact_kl"]))
        mine = [v for v in man(h) if v["model"] == ve["model"] and v["numbers"].get("m17_dev") is not None]
        best = min(mine, key=lambda v: v["numbers"]["m17_dev"])
        assert (r["base_id"], r["base_kl"]) == (best["series_id"], best["kl"]), (h, r["model"])
        assert r["base_role"].startswith("точная") == ((r["base_id"], r["base_kl"]) == (r["exact_id"], r["exact_kl"]))


def test_roles_where_base_is_not_exact_pair_member():
    """Роль базы выводится из манифеста: наиболее точная по dev — член пары (точная — «точная = …»; простая — «исходная полная»), иначе «пара не содержит»."""
    seen = set()
    for r in ni_rows():
        h = int(r["h"])
        ve = next(v for v in man(h) if (v["series_id"], v["kl"]) == (r["exact_id"], r["exact_kl"]))
        best = min((v for v in man(h) if v["model"] == ve["model"] and v["numbers"].get("m17_dev") is not None), key=lambda v: v["numbers"]["m17_dev"])
        b, e, s = (best["series_id"], best["kl"]), (r["exact_id"], r["exact_kl"]), (r["simple_id"], r["simple_kl"])
        want = "точная = наиболее точная" if b == e else ("справочно: исходная полная" if b == s else "справочно: пара не содержит")
        assert r["base_role"].startswith(want) and (r["base_id"], r["base_kl"]) == b, (h, r["model"])
        seen.add(want)
    assert len(seen) == 3  # встречаются все три случая; иначе тест ничего не различает


def test_decisions_equal_t1s_and_us_reports():
    """Решения по (59) не изменились: NI_FIX, `T1/S/decision.json`, `U/S/S_DEV.md` (Д2) дают те же принятия и отказы."""
    by = {(r["h"], r["model"]): r for r in ni_rows()}
    dec = json.loads((DOCS / "T1/S/decision.json").read_text(encoding="utf-8"))
    st = {(s["h"], s["cand"]): s for h in ("h1", "h5") for s in dec[h]["steps"]}
    assert st[(1, "S1")]["passed"] and not st[(1, "S3")]["passed"] and not st[(5, "S1")]["passed"]
    ctl = {h: by[(h, "HAR-RV (контроль, не замена (101)): FINAL против K6x0")] for h in ("1", "5")}  # после R6 (101) пары HAR-RV — строки «контроль»; рабочие пары HAR-J — со скачками
    assert by[("1", "HAR-J")]["accepted"] == "да" and by[("5", "HAR-J FINAL (точная) против Cjfe")]["accepted"] == "да" and ctl["5"]["accepted"] == "да"  # K6x0 принята, S1 h5 — нет
    assert float(st[(1, "S1")]["m17_exact"]) == pytest.approx(float(ctl["1"]["m17_exact"]), abs=1e-9)  # база T1/S — та же наиболее точная FINAL
    assert float(st[(5, "S1")]["m17_exact"]) == pytest.approx(float(ctl["5"]["m17_exact"]), abs=1e-9)
    us = (DOCS / "U/S/S_DEV.md").read_text(encoding="utf-8")
    assert "| US.X1 |" in us and "не принята: (б)" in next(x for x in us.splitlines() if x.startswith("| US.X1 |"))
    assert "принята (а и б)" in next(x for x in us.splitlines() if x.startswith("| US.L4 |"))
    assert "не принята" in next(x for x in us.splitlines() if x.startswith("| US.L5 |"))
    assert by[("5", "XGBoost")]["accepted"] == "да" and by[("5", "LightGBM")]["accepted"] == "да" and by[("22", "XGBoost")]["accepted"] == "да"
    assert by[("1", "XGBoost")]["accepted"] == "нет" and by[("5", "HAR-C (точная) против K6x0")]["accepted"] == "нет"


def test_mutation_base_is_first_of_pair_is_caught(monkeypatch):
    """Мутант: «база — точная версия пары» вместо наиболее точной: XGBoost h5 обязан не совпасть с T2U.Kv.r2."""
    ve = N.S.find_version(5, "T2-FULL.r2", "KL4")
    vs = N.S.find_version(5, "T2U.Kv.r2", "KL1")
    best = min((v for v in man(5) if v["model"] == "XGBoost" and v["numbers"].get("m17_dev") is not None), key=lambda v: v["numbers"]["m17_dev"])["series_id"]  # из манифеста
    assert best not in ("T2-FULL.r2",) and N.base_role(5, ve, vs)[0] == best
    monkeypatch.setattr(N, "most_accurate", lambda h, model: ve)
    assert N.base_role(5, ve, vs)[0] != best
