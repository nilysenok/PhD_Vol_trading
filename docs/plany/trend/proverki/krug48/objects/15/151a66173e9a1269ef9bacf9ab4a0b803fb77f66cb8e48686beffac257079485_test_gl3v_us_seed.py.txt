"""Р4-T2019b (U/S): справочный столбец «против исходной точной» — по одному определению зёрен (61), решения (42) не меняются (VERIFY_R4 Д2, № 222 (а))."""
import pytest

from models_v2.gl3v.stat import series as sser
from models_v2.gl3v.us import chain, spec as S

# Решения (42) в `S_DEV.md` до пересчёта справочного столбца: id -> (принята, потеря %, верхняя 90 %).
DECISIONS = {"LGB": {"L1": (True, -0.224, -0.144), "L2": (True, -0.198, -0.050), "L3": (True, -0.050, 0.255), "L4": (True, -0.172, 0.146), "L5": (False, 0.531, 1.598)},
             "XGB": {"X1": (False, 0.099, 4.412)}}
EXACT_L4 = (-7.29, -1.29)  # US.L4 против T3-FULL: среднее потерь зёрен (VERIFY_R4 Д2); по первому зерну было −7,80 / −1,37


@pytest.fixture(scope="module")
def status():
    return {f: {r["id"]: r for r in chain.status(f) if "ni" in r} for f in ("LGB", "XGB")}


def test_decisions_42_unchanged(status):
    for fam, rows in DECISIONS.items():
        assert set(rows) == set(status[fam]), fam
        for k, (ok, loss, up) in rows.items():
            n = status[fam][k]["ni"]
            assert n["accepted"] is ok and round(n["loss_pct"], 3) == loss and round(n["upper90_pct"], 3) == up, k


def test_exact_column_is_mean_of_seed_losses_known_answer(status):
    e = status["LGB"]["L4"]["ni_exact"]
    assert (round(e["loss_pct"], 2), round(e["upper90_pct"], 2)) == EXACT_L4
    eid, ekl = S.EXACT["LGB"]
    assert len(sser.version_frames(sser.find_version(S.H, eid, ekl), "dev")) == len(S.SEEDS)  # зёрна не схлопнуты


def test_mutation_first_seed_only_reproduces_old_file_and_keeps_decisions(status, monkeypatch):
    """Подложенная ошибка: исходная точная — только первое зерно. Справочный столбец возвращается к −7,80 / −1,37 (причина красного `--check`), решения те же."""
    orig = sser.version_frames
    monkeypatch.setattr(chain.sser, "version_frames", lambda v, w: orig(v, w)[:1])
    r = chain.one("L4", "L3", "KL1")
    assert (round(r["ni_exact"]["loss_pct"], 2), round(r["ni_exact"]["upper90_pct"], 2)) == (-7.80, -1.37)
    assert r["ni"] == status["LGB"]["L4"]["ni"] and r["state"] == "принята"


def _row(text, sid):
    return next(x for x in text.splitlines() if x.startswith(f"| {sid} |"))


def test_s_dev_file_has_one_definition_in_exact_column():
    text = (S.DOC / "S_DEV.md").read_text()
    assert _row(text, "US.L4").endswith("| -0.172 | +0.146 | принята (а и б) | -7.29 / -1.29 |")
    assert _row(text, "US.L5").endswith("| не принята: (а) потеря > 0,5 %, (б) верхняя граница > 1,0 % | -6.80 / -1.55 |")


def test_s_dev_names_seed_definition():
    text = (S.DOC / "S_DEV.md").read_text()
    assert "(61)" in text and "среднее потерь зёрен" in text
