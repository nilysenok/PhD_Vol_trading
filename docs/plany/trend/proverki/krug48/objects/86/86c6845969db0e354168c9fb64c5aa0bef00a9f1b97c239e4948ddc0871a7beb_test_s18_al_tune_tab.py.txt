"""AL-TUNE-T, тестировщик: записанные `S_AL_TUNE.csv` и ключ `S.AL.TUNE` против независимого пересчёта (S_AL_SPEC разд. 5.5; GATES_AL N.G1, N.G2). ТОЛЬКО ЧТЕНИЕ.
Из 16 × 3 повторов в таблице (строки `S.<scen>.r<k>.<мера>`) здесь заново: share_e = (e_AMT − e_AM)/g_s, d_r = share_new − share_old (S-mem), d̄, с. о. (ddof = 1), границы с t = 1,753,
ŝd = max(с. о. share_new на S-mem и S-int), R по правилу Н.3 — и сверка с таблицей, ключом и их sha256. Если таблицы ещё нет — тесты пропускаются (лист не записан).
Ничего не пишется (класс № 145)."""
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest

import test_s18_al_h as H
import test_s18_al_tune_h as TH

CSV, CK = H.ROOT / "docs/otchety/harj_struct/S_AL_TUNE.csv", H.ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
SPEC = H.ROOT / "docs/otchety/harj_struct/S_AL_SPEC.md"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="S_AL_TUNE.csv не записана")


@pytest.fixture(scope="module")
def tab():
    df = pd.read_csv(CSV, dtype=str)
    return df, {k: float(v) for k, v in zip(df["key"], df["value"])}, json.loads(CK.read_text(encoding="utf-8")).get("S.AL.TUNE")


def share(v, scen, proc, r, m="e"):
    p = "S.%s.r%d." % (scen, r)
    return (v[p + "%s.AMT.%s" % (m, proc)] - v[p + "%s.AM.%s" % (m, proc)]) / TH.GS[scen]


def test_table_has_16_repeats_three_scenarios_unique_keys_and_statuses(tab):
    df, v, _ = tab
    assert list(df.columns) == ["key", "value", "status"] and df["key"].is_unique
    for s in TH.SCENS:
        assert {r for r in range(40) if "S.%s.r%d.e.AM.new" % (s, r) in v} == set(range(16))
    assert set(df.loc[df["key"].str.startswith("N1."), "status"]) == {"технический"} and set(df.loc[df["key"].str.startswith("N3."), "status"]) == {"правило"}
    assert set(df.loc[df["key"].str.startswith("N2."), "status"]) == {"условие перехода"}


def test_n2_recomputed_independently_equals_table_and_key(tab):
    _, v, key = tab
    d = np.array([share(v, "mem", "new", r) - share(v, "mem", "old", r) for r in range(16)])
    db, sd = d.mean(), d.std(ddof=1)
    lo, hi = db - 1.753 * sd / math.sqrt(16), db + 1.753 * sd / math.sqrt(16)
    for k, x in (("N2.d_bar", db), ("N2.sd", sd), ("N2.lo", lo), ("N2.hi", hi)):
        assert v[k] == pytest.approx(x, rel=1e-9), k
    assert v["N2.pass"] == float(db > 0 and lo > 0)
    assert key["n2"]["passed"] is bool(db > 0 and lo > 0) and key["n2"]["lo"] == pytest.approx(lo, rel=1e-9)


def test_n3_recomputed_independently_equals_table_and_key(tab):
    _, v, key = tab
    sds = {s: np.std([share(v, s, "new", r) for r in range(16)], ddof=1) for s in ("mem", "int")}
    sh = max(sds.values())
    R, flag = next(((R, False) for R in (16, 32, 64, 96) if 1.645 * sh / math.sqrt(R) <= 0.075), (96, True))
    assert v["N3.sd_hat"] == pytest.approx(sh, rel=1e-9) and (v["N3.R"], v["N3.flag_high_spread"]) == (R, float(flag))
    assert (key["R"], key["flag_high_spread"], key["sd_hat"]) == (R, flag, pytest.approx(sh, rel=1e-9))
    assert sds["int"] != sds["mem"]                                  # max берётся не из пустого различия


def test_measure_properties_in_real_table(tab):
    _, v, _ = tab
    for s in TH.SCENS:
        for r in range(16):
            for k in TH.KINDS:
                for p in ("old", "new"):
                    assert v["S.%s.r%d.e.%s.%s" % (s, r, k, p)] >= 0.0                        # e = ℓ(F*, F) ≥ 0
    assert v["N4.mem.new.share_F"] > v["N4.mem.old.share_F"]                                   # печатаемая диагностика согласована с Н.2: новая выше старой
    d = np.mean([share(v, "mem", "new", r) - share(v, "mem", "old", r) for r in range(16)])
    assert d == pytest.approx(v["N4.mem.new.share_F"] - v["N4.mem.old.share_F"], rel=1e-9)


def test_key_hashes_and_flags_match_files(tab):
    _, v, key = tab
    assert key["csv_sha256"] == hashlib.sha256(CSV.read_bytes()).hexdigest()
    assert key["spec_sha256"] == hashlib.sha256(SPEC.read_bytes()).hexdigest()
    assert key["n1_ok"] is True and key["n1_problems"] == [] and key["seeds"] == [20261114, 270, 1] and key["reps"] == 16
    assert (key["n1_months"], key["n1_ties"], key["n1_changed"]) == (int(v["N1.months"]), int(v["N1.ties"]), int(v["N1.changed"]))
    assert 0 < key["n1_changed"] <= key["n1_ties"] <= key["n1_months"]                        # ничьи есть, λ* в них менялся, вне ничьих не менялся


def test_checkpoint_format_is_indent1_sorted():
    raw = CK.read_text(encoding="utf-8")
    assert raw == json.dumps(json.loads(raw), indent=1, sort_keys=True, ensure_ascii=False)
