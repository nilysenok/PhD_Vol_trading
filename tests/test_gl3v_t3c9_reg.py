"""T3, цикл 9 (h22): регистрация до расчёта, ключи, отказы (во временном реестре — боевой реестр тест не пишет)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3c9 import fit, run


@pytest.fixture()
def tmp_reg(tmp_path):
    p = tmp_path / "REESTR.csv"
    return p


def test_register_dev_writes_card_and_nine_pairs_once(tmp_reg):
    fit.register("dev", tuple(fit.STEP), tmp_reg)
    fit.register("dev", tuple(fit.STEP), tmp_reg)  # повтор — не ошибка и не дубль
    rows = [r for r in reestr.read(tmp_reg) if r["kind"] == "reg"]
    got = sorted(r["id"] for r in rows)
    want = sorted(["T3c9.CARD"] + [i for i, _, _ in fit.ids("dev")])
    assert got == want and len(got) == 10 and all(r["h"] == "22" and r["scope"] == "dev" and r["code_sha"] == fit.CODE for r in rows)
    assert len({r["params_sha"] for r in rows}) == 10, "ключи всех пар различны (ступень, вид, область входят в ключ)"


def test_keys_cover_step_scope_ctrl_and_params(tmp_reg):
    k = fit.key_of
    assert len({k("AG", "dev"), k("MK", "dev"), k("LV", "dev"), k("AG", "full"), k("AG", "dev", True)}) == 5
    base = k("MK", "dev")
    fit.PARAMS["MK"]["win"][0] = 6  # мутация: параметр ступени изменён — ключ обязан смениться
    try:
        changed = k("MK", "dev")
    finally:
        fit.PARAMS["MK"]["win"][0] = 5
    assert changed != base and k("MK", "dev") == base


def test_registered_refuses_missing_wrong_key_and_wrong_code(tmp_reg):
    with pytest.raises(SystemExit):
        fit.registered("T3c9.AG", fit.key_of("AG", "dev"), tmp_reg)  # регистрации нет
    fit.register("dev", ("AG",), tmp_reg)
    fit.registered("T3c9.AG", fit.key_of("AG", "dev"), tmp_reg)
    with pytest.raises(SystemExit):
        fit.registered("T3c9.AG", fit.key_of("MK", "dev"), tmp_reg)  # ключ другой ступени
    with pytest.raises(SystemExit):
        fit.registered("T3c9.MKav", fit.key_of("MK", "dev") + "av", tmp_reg)  # другую ступень не регистрировали


def test_unknown_step_and_unknown_command_refuse_before_any_write(tmp_reg, capsys):
    with pytest.raises(SystemExit):
        fit.register("dev", ("XX",), tmp_reg)
    assert not tmp_reg.exists()
    assert run.main(["bogus"]) == 2 and run.main(["compute", "AG", "41", "dev"]) == 2 and run.main(["--help"]) == 2


def test_register_writes_only_requested_steps(tmp_reg):
    fit.register("dev", ("LV",), tmp_reg)
    ids = {r["id"] for r in reestr.read(tmp_reg)}
    assert ids == {"T3c9.CARD", "T3c9.LV", "T3c9.LVav", "T3c9.LVk"}
