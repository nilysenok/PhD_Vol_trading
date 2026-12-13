"""T3-T: итог F (fstage.run) на заглушке расчёта: p по к2 = (1 + #{D1_перест ≤ D1_F}) / 20, плато R6 — ровно 8 соседей по одной оси,
порядок «регистрация → расчёт» для C2/C1. Реестр, ряды и JSON — в tmp; настоящий реестр и `data/regen` не трогаются."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from tests.gl3v_t3_helpers import caught, frame_of, mutant, patch_params, real, reg_ids, reg_shim, use_world, world

E, S, F, P = real("eng"), real("stage"), real("fstage"), real("post")
H = 1
K_F, K_GOOD, K_BAD, K_NB = 1.3, 1.1, 2.0, 1.5  # f = rv·k; QLIKE растёт с k > 1: «лучше F» = k ближе к 1


def _stub(monkeypatch, tmp, mod=F, better=4):
    """Подмена реестра, расчёта и путей; возвращает (журнал вызовов eng.run, путь реестра, мир)."""
    patch_params(monkeypatch, num_leaves=30, min_child_samples=10, learning_rate=0.1, colsample_bytree=0.6)
    w = world(H)
    use_world(monkeypatch, E, w)
    shim, reg = reg_shim(tmp)
    for m in (S, mod):
        monkeypatch.setattr(m, "reestr", shim)
    monkeypatch.setattr(E, "OUT", tmp)
    monkeypatch.setattr(S, "DOC", tmp)
    monkeypatch.setattr(mod, "final_spec", lambda h: (E.mk(), None, None))
    monkeypatch.setattr(S, "ensure_run", lambda *a, **k: True)
    monkeypatch.setattr(S, "load_fc", lambda cfg, h, seeds: {42: frame_of(w, K_F)})
    log = []

    def run(nm, spec, h, seed, years=None, save=True, kind=None):
        k = K_NB
        if nm.startswith("T3.C2p"):
            k = K_GOOD if int(nm.split("p")[1].split(".")[0]) <= better else K_BAD
        fr = frame_of(w, k)
        fr.to_parquet(tmp / f"{nm}.h{h}.s{seed}.parquet")
        log.append({"nm": nm, "spec": spec, "registered": reg_ids(reg)})
        return {"fc": fr}

    monkeypatch.setattr(E, "run", run)
    seen = []
    orig = P.control_c1
    monkeypatch.setattr(P, "control_c1", lambda *a, **k: (seen.append(reg_ids(reg)), orig(*a, **k))[1])
    return log, reg, seen


def check_f(mod, monkeypatch, tmp):
    log, reg, seen = _stub(monkeypatch, tmp, mod)
    mod.run(H)
    out = json.loads((tmp / f"F_h{H}.json").read_text())
    assert out["C2_p"] == pytest.approx(0.25), f"p по к2 = {out['C2_p']}, ожидалось (1 + 4)/20"
    nb = [x for x in log if x["nm"].startswith("T3.Fnb.")]
    assert sorted(x["nm"] for x in nb) == sorted(f"T3.Fnb.{a}.{s}" for a in ("num_leaves", "min_child_samples", "learning_rate", "colsample_bytree") for s in "pm"), \
        "плато R6: должно быть ровно 8 соседей (±1 шаг по 4 осям)"
    for x in nb:
        hp, base = x["spec"]["hp_by_year"]["2019"], F.hp_of(E.mk(), H, 2019)
        diff = [a for a in base if abs(hp[a] - base[a]) > 1e-12]
        assert diff == [x["nm"].split(".")[2]], f"{x['nm']}: изменены оси {diff}, должна быть одна"
    c2 = [x for x in log if x["nm"].startswith("T3.C2p")]
    assert len(c2) == 19 and all("T3.C2" in x["registered"] for x in c2), "к2: регистрация T3.C2 обязана предшествовать расчёту"
    return True


def test_fstage_p_plateau_c2_order(monkeypatch, tmp_path):
    assert check_f(F, monkeypatch, tmp_path)


F_MUT = {
    "p_without_plus_one": ("(1 + sum(1 for v in c2.values() if v <= f_d1)) / 20", "(sum(1 for v in c2.values() if v <= f_d1)) / 20"),
    "p_over_19": ("(1 + sum(1 for v in c2.values() if v <= f_d1)) / 20", "(1 + sum(1 for v in c2.values() if v <= f_d1)) / 19"),
    "p_reversed": ("if v <= f_d1)) / 20", "if v >= f_d1)) / 20"),
    "plateau_one_sided": ("for sign in (1, -1):", "for sign in (1,):"),
    "plateau_three_axes": ('("learning_rate", 1.5, "mul"), ', ""),
}


@pytest.mark.parametrize("tag", sorted(F_MUT))
def test_fstage_mutant_caught(tag, monkeypatch, tmp_path):
    mod = mutant("fstage", F_MUT[tag], tag=tag)
    assert caught(check_f, mod, monkeypatch, tmp_path), f"мутант {tag} не пойман"


def test_c2_registered_before_first_permutation_run(monkeypatch, tmp_path):
    log, reg, _ = _stub(monkeypatch, tmp_path)
    F.run(H)
    first = next(x for x in log if x["nm"].startswith("T3.C2p"))
    assert "T3.C2" in first["registered"]
    mod = mutant("fstage", ('if not stage.is_registered("T3.C2", h):\n        reestr.register("T3.C2"', 'if False:\n        reestr.register("T3.C2"'), tag="c2_not_registered")
    d = tmp_path / "x"
    d.mkdir()
    with pytest.raises((AssertionError, reestr.RegistryError)):  # реестр сам отказывает записать результат без регистрации
        check_f(mod, monkeypatch, d)


def test_c1_registered_before_calculation(monkeypatch, tmp_path):
    _, _, seen = _stub(monkeypatch, tmp_path)
    F.run(H)
    assert seen and "T3.C1" in seen[0], "T3.C1 не зарегистрирован в момент расчёта контроля к1"
