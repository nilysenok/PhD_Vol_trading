"""Р4-T2019H, гейт Y2: регистрация гибрида до счёта (одна пара h1); резерв не регистрируется; спецификация гибрида — до регистрации."""
import hashlib

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2019 import run, spec


@pytest.fixture(scope="module", autouse=True)
def _real_registry_guard():
    before = hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest()
    yield
    assert hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest() == before, "тест листа T2019H изменил боевой REESTR.csv"


def test_register_only_hybrid_h1_and_not_reserve(tmp_path):
    reg = tmp_path / "R.csv"
    run.register(reg)
    got = {(r["id"], r["h"]): r for r in reestr.read(reg) if r["kind"] == "reg"}
    assert (spec.HYB_ID, "1") in got
    assert not any(i == spec.RES_ID for i, _ in got)  # резерв — копия ряда, счёта нет, единица N не создаётся
    r = got[(spec.HYB_ID, "1")]
    assert r["code_sha"] == spec.hyb_code_sha() and r["params_sha"] == spec.hyb_params_sha() and r["scope"] == "dev"
    assert r["code_sha"] != spec.code_sha()  # в хэш кода входит модуль гибрида `t4c4/t2019h.py`
    assert run.register(reg) == 0


def test_compute_refuses_before_calculation_without_hybrid_registration(tmp_path):
    reg = tmp_path / "R.csv"
    run.register(reg)
    lines = reg.read_text(encoding="utf-8").splitlines(keepends=True)
    reg.write_text("".join(x for x in lines if spec.HYB_ID not in x), encoding="utf-8")
    with pytest.raises(SystemExit, match="не зарегистрировано до счёта"):
        run.compute(reg)
    outdoc, outdat = tmp_path / "doc", tmp_path / "dat"
    outdoc.mkdir()
    with pytest.raises(SystemExit):
        run.write(outdoc, outdat, reg)
    assert not any(outdoc.iterdir()) and not outdat.exists()  # до первой записи


def test_hybrid_spec_must_exist_before_registration(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "HYB_SPEC_MD", tmp_path / "нет.md")
    with pytest.raises(SystemExit, match="T2019_HYB_SPEC"):
        run.register(tmp_path / "R.csv")
    assert not (tmp_path / "R.csv").exists()


def test_params_sha_covers_hybrid_spec_and_code(tmp_path, monkeypatch):
    base = spec.hyb_params_sha()
    alt = tmp_path / "S.md"
    alt.write_text(spec.HYB_SPEC_MD.read_text(encoding="utf-8") + "\nправка", encoding="utf-8")
    monkeypatch.setattr(spec, "HYB_SPEC_MD", alt)
    assert spec.hyb_params_sha() != base  # мутант «спецификация гибрида не в params_sha»
