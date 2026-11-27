"""Р3-T4S: ворота старта цикла 2 (запись «h5 зафиксирован» + манифест + регистрация), сборка единицы `compute` на синтетике, охранник «счёт не запущен».

Мутации (копии в scratchpad R3T4S): ворота без проверки записи в STATUS.md; без проверки регистрации; regex принимает h15 за h5.
Боевой реестр и STATUS не читаются для записи; манифест — временный (ряды KAL только читаются).
"""
import json

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from tests.gl3v_t4c2_helpers import caught, mutant, real
from tests.gl3v_t4c2_stage_helpers import channels, state_frame, thresholds_for_few_tickers

RUN, C, REG, FN = real("run"), real("chan"), real("reg"), real("final")
PROV = {"H": C.Chan("H", "HARC", "KL1", 5), "X": C.Chan("X", "XGBU", "KL1", 5), "L": C.Chan("L", "LGB", "KL4", 5)}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    man = tmp_path / "CHANNELS_h5.json"
    man.write_text(json.dumps({"h": 5, "channels": {r: {"model": c.model, "variant": c.variant, "sha256": C.sha_file(c.path)} for r, c in PROV.items()}}))
    card = tmp_path / "C2_CARD.md"
    card.write_text("карточка", encoding="utf-8")
    monkeypatch.setattr(REG, "CARD", card)
    st = tmp_path / "STATUS.md"
    st.write_text("# STATUS\nничего про горизонты\n", encoding="utf-8")
    return man, st, tmp_path / "REESTR.csv"


def test_status_regex_h5_only(tmp_path):
    p = tmp_path / "S.md"
    for text, want in (("Запись дирижёра: h5 зафиксирован 28.11", True), ("h15 зафиксирован", False), ("h22 зафиксирован, h5 нет", False),
                       ("H 5 зафиксирован", True), ("ждём: h5\nзафиксирован", False)):
        p.write_text(text, encoding="utf-8")
        assert RUN.status_frozen(5, p) is want, text


def test_gate_refuses_without_status_then_manifest_then_registration_and_passes_when_all(env):
    man, st, reg = env
    with pytest.raises(C.NotFrozen, match="зафиксирован"):
        RUN.gate(man, st, reg)
    st.write_text("запись: h5 зафиксирован", encoding="utf-8")
    with pytest.raises(C.NotFrozen, match="зарегистрировано"):
        RUN.gate(man, st, reg)
    with pytest.raises(C.NotFrozen):
        RUN.gate(man.with_name("нет.json"), st, reg)
    REG.register(man, reg, dry=False)
    assert set(RUN.gate(man, st, reg)) == {"H", "X", "L"}
    assert len([r for r in reestr.read(reg) if r["kind"] == "reg"]) == 25


def test_gate_mutations_caught(env):
    man, st, reg = env
    REG.register(man, reg, dry=False)

    def not_frozen(m):
        try:
            m.gate(man, st, reg)
        except C.NotFrozen:
            return
        raise AssertionError("ворота пропустили без записи «h5 зафиксирован»")
    not_frozen(RUN)
    m1 = mutant("run", ("    if not status_frozen(H, status):\n        raise", "    if False:\n        raise"), tag="no_status")
    assert caught(not_frozen, m1), "ворота без проверки STATUS не пойманы"
    st.write_text("h5 зафиксирован", encoding="utf-8")
    reg.write_text("", encoding="utf-8")

    m2 = mutant("run", ("    if miss:\n        raise", "    if False:\n        raise"), tag="no_reg")
    with pytest.raises(C.NotFrozen):
        RUN.gate(man, st, reg)
    assert m2.gate(man, st, reg) is not None, "мутант без проверки регистрации должен пропускать"


def test_run_unit_refuses_before_reading_anything_without_status(env, monkeypatch):
    man, st, _ = env
    called = []
    monkeypatch.setattr(RUN.M, "build", lambda *a, **k: called.append(1))
    with pytest.raises(C.NotFrozen):
        RUN.run_unit(man, st)
    assert not called, "склад M10 читался до ворот"


def test_compute_smoke_on_synthetic_all_keys_and_chain_reproduced(monkeypatch):
    thresholds_for_few_tickers(monkeypatch)
    fr = state_frame(0)
    steps = real("blend").steps_of(fr)
    ch = channels(fr)
    top = np.random.default_rng(9).random(len(fr)) < 0.33
    hist = {t: pd.Series(g["rvc"].to_numpy(), index=pd.DatetimeIndex(g["date"])) for t, g in fr.groupby("ticker")}
    u = FN.compute(fr, steps, ch, 5, "C", top, hist, strict=False, with_c2=False)
    assert {"chain", "series", "scores", "f_score", "abl", "f_min", "rows", "b0", "m17_channels", "d1_channels", "key"} <= set(u)
    assert u["chain"], "синтетика должна дать непустую цепочку"
    assert all(np.isfinite(v).all() for v in u["series"].values())
    assert set(u["f_min"]) <= set(u["chain"]) and len(u["abl"]) == min(6, len(u["chain"]))
    assert abs(u["scores"]["F"]["m17"] - u["f_score"]["m17"]) < 1e-15
    assert np.array_equal(FN.C.chain_run(fr, steps, ch["geo"], u["b0"], u["chain"], top), u["series"]["F"])
    for a in u["abl"]:
        assert a["dropped"] in u["chain"] and np.isfinite(a["delta_pct"])


def test_no_dev_run_artifacts_and_registry_untouched_by_code():
    """После счёта 27.11 (Р3-T4R): единица одна, 25 регистраций (kind=reg) без повторов."""
    assert [p.name for p in (C.ROOT / "data/regen/gl3v/T4").glob("T4C2.unit*")] == ["T4C2.unit_h5_C.pkl"]
    ids = [r["id"] for r in reestr.read() if r["id"].startswith("T4C2.") and r["kind"] == "reg"]
    assert len(ids) == len(set(ids)) == 25
