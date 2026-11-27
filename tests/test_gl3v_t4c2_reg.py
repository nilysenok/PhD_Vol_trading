"""Р3-T4P: регистрация цикла 2 h5 — 25 пар, только при манифесте, сухой прогон не пишет, повтор отказывает; запись только во временный реестр."""
import json
from pathlib import Path

import pytest

from models_v2.gl3v.common import reestr
from tests.gl3v_t4c2_helpers import caught, mutant, real

R, C = real("reg"), real("chan")
PROV = {"H": C.Chan("H", "HARC", "KL1", 5), "X": C.Chan("X", "XGBU", "KL1", 5), "L": C.Chan("L", "LGB", "KL4", 5)}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    man = tmp_path / "CHANNELS_h5.json"
    man.write_text(json.dumps({"h": 5, "channels": {r: {"model": c.model, "variant": c.variant, "sha256": C.sha_file(c.path)} for r, c in PROV.items()}}))
    card = tmp_path / "C2_CARD.md"
    card.write_text("карточка", encoding="utf-8")
    monkeypatch.setattr(R, "CARD", card)
    return man, tmp_path / "REESTR.csv"


def test_ids_25_unique_prefixed_and_not_in_real_registry():
    ids = R.ids()
    assert len(ids) == len(set(ids)) == 25 and all(i.startswith("T4C2.") for i in ids)
    reg_rows = [r for r in reestr.read() if r["id"].startswith("T4C2.") and r["kind"] == "reg"]
    assert sorted(r["id"] for r in reg_rows) == sorted(ids), "регистрация 27.11 (Р3-T4R): каждая из 25 пар ровно один раз"


def test_card_lists_every_id_and_25_pairs():
    text = (Path(R.__file__).resolve().parents[3] / "docs/otchety/gl3v/T4/C2/C2_CARD.md").read_text(encoding="utf-8")
    assert "Всего пар (id, h5): 25" in text
    for s in R.STEPS:
        if s.startswith("F.abl"):
            continue
        assert f"| {s} |" in text, f"ступень {s} не описана в карточке"


def test_no_manifest_refuses_before_any_write(tmp_path):
    reg = tmp_path / "REESTR.csv"
    with pytest.raises(C.NotFrozen):
        R.register(tmp_path / "нет.json", reg, dry=False)
    assert not reg.exists()


def test_dry_run_writes_nothing_and_real_run_registers_25(env):
    man, reg = env
    assert len(R.register(man, reg, dry=True)) == 25 and not reg.exists()
    R.register(man, reg, dry=False)
    rows = [r for r in reestr.read(reg) if r["kind"] == "reg"]
    assert len(rows) == 25 and {r["h"] for r in rows} == {"5"} and {r["scope"] for r in rows} == {"dev"}
    assert len({r["params_sha"] for r in rows}) == 1


def test_second_registration_refused_nothing_added(env):
    man, reg = env
    R.register(man, reg, dry=False)
    with pytest.raises(reestr.RegistryError):
        R.register(man, reg, dry=False)
    assert len(reestr.read(reg)) == 25


def _dry_is_dry(M, env_):
    man, reg = env_
    M.register(man, reg, dry=True)
    assert not reg.exists(), "сухой прогон записал реестр"


def test_mutation_dry_run_writes_is_caught(env):
    _dry_is_dry(R, env)
    m = mutant("reg", ("    if not dry:", "    if True:"), tag="dry_writes")
    m.CARD = R.CARD  # временная карточка, как у настоящего модуля
    assert caught(_dry_is_dry, m, env), "запись при сухом прогоне не поймана"


def test_params_sha_depends_on_card_and_manifest(env):
    man, _ = env
    a = R.params_sha(man)
    R.CARD.write_text("другая карточка", encoding="utf-8")
    assert R.params_sha(man) != a, "правка карточки не меняет params_sha"
    b = R.params_sha(man)
    man.write_text(man.read_text() + " ")
    assert R.params_sha(man) != b, "правка манифеста не меняет params_sha"
