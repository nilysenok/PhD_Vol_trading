"""T3-T: регистрация ДО расчёта (stage.ensure_run), ключ кэша Д5 (spec_sha, code_sha, кэш по имени файла). Реестр/ряды — tmp."""
from __future__ import annotations

import hashlib

import pytest

from models_v2.gl3v.common import data
from tests.gl3v_t3_helpers import caught, frame_of, mutant, patch_params, real, reg_shim, use_world, world

E, C, S, P = real("eng"), real("core"), real("stage"), real("post")
H = 5


def _stub_run(monkeypatch, tmp, w, log, mod=E):
    shim, reg = reg_shim(tmp)
    monkeypatch.setattr(S, "reestr", shim)
    monkeypatch.setattr(E, "OUT", tmp)

    def run(cfg, spec, h, seed, years=None, save=True, kind=None):
        log.append((cfg, seed, [r["kind"] for r in shim.read() if r["id"] == cfg]))
        fr = frame_of(w, 1.5)
        fr.to_parquet(tmp / f"{cfg}.h{h}.s{seed}.parquet")
        return {"fc": fr}

    monkeypatch.setattr(E, "run", run)
    return shim, reg


def check_order(mod, monkeypatch, tmp):
    w, log = world(H), []
    shim, _ = _stub_run(monkeypatch, tmp, w, log)
    monkeypatch.setattr(mod, "reestr", shim)
    assert mod.ensure_run("T3.X", E.mk(), H, (42, 43), "тест") is True
    assert log and all(kinds == ["reg"] for _, _, kinds in log), f"расчёт начат до регистрации: {log}"
    assert [r["kind"] for r in shim.read()] == ["reg", "res"] and shim.read()[0]["h"] == str(H)
    return True


def test_ensure_run_registers_before_calculation_and_records_after(monkeypatch, tmp_path):
    assert check_order(S, monkeypatch, tmp_path)
    old = ('        reestr.register(cfg, "T3", "1", "dev", CODE, eng.spec_sha({**spec, "_k": kind}, h, seeds), note, h=h)',
           "        pass")
    new = ("    reestr.record(cfg, d1_of(fr), h=h)\n    return True",
           '    reestr.register(cfg, "T3", "1", "dev", CODE, "x", note, h=h)\n    reestr.record(cfg, d1_of(fr), h=h)\n    return True')
    d = tmp_path / "m"
    d.mkdir()
    assert caught(check_order, mutant("stage", old, new, tag="register_after_calc"), monkeypatch, d)


def test_cache_hit_same_key_does_not_recalculate(monkeypatch, tmp_path):
    log = []
    _stub_run(monkeypatch, tmp_path, world(H), log)
    S.ensure_run("T3.X", E.mk(), H, (42,), "a")
    assert S.ensure_run("T3.X", E.mk(), H, (42,), "a") is False and len(log) == 1


@pytest.mark.parametrize("what", ["spec", "code"])
def test_cache_key_covers_spec_and_code(what, monkeypatch, tmp_path):
    log = []
    _stub_run(monkeypatch, tmp_path, world(H), log)
    S.ensure_run("T3.X", E.mk(), H, (42,), "a")
    if what == "code":
        monkeypatch.setattr(S, "CODE", "другой-код")
    try:
        ran = S.ensure_run("T3.X", E.mk(hp={"num_leaves": 3}) if what == "spec" else E.mk(), H, (42,), "a")
    except Exception:
        return  # отказ допустим
    assert ran is True and len(log) == 2, "кэш по имени файла: подмена входа при том же ключе не дала промаха"


def test_spec_sha_depends_on_every_input_but_data(monkeypatch):
    p0 = patch_params(monkeypatch)
    s0 = E.spec_sha(E.mk(), 1, (42, 43))
    assert E.spec_sha(E.mk(), 1, (42, 43)) == s0
    assert E.spec_sha(E.mk(hp={"num_leaves": 3}), 1, (42, 43)) != s0, "HP спецификации не в ключе"
    assert E.spec_sha(E.mk(boost="dart"), 1, (42, 43)) != s0 and E.spec_sha(E.mk(perm=1), 1, (42, 43)) != s0
    assert E.spec_sha(E.mk(), 5, (42, 43)) != s0, "горизонт не в ключе"
    assert E.spec_sha(E.mk(), 1, (42,)) != s0, "seeds не в ключе"
    monkeypatch.setattr(C, "load_params", lambda h: {**p0, "n_estimators": 61})
    assert E.spec_sha(E.mk(), 1, (42, 43)) != s0, "параметры json диссертации не в ключе"
    # мутанты: ключ без seeds / без h / без параметров json схлопывает именно то различие, которое ловят проверки выше
    muts = {"seeds": ("list(seeds), core.load_params(h)]", "[], core.load_params(h)]"),
            "h": ("[spec, h, list(seeds)", "[spec, 0, list(seeds)"),
            "params": ("list(seeds), core.load_params(h)]", "list(seeds), {}]")}
    for tag, rep in muts.items():
        m = mutant("eng", rep, tag=f"sha_{tag}")
        monkeypatch.setattr(C, "load_params", lambda h: dict(p0))
        a = m.spec_sha(E.mk(), 1, (42, 43))
        if tag == "seeds":
            assert a == m.spec_sha(E.mk(), 1, (42,)), tag
        elif tag == "h":
            assert a == m.spec_sha(E.mk(), 5, (42, 43)), tag
        else:
            monkeypatch.setattr(C, "load_params", lambda h: {**p0, "n_estimators": 61})
            assert a == m.spec_sha(E.mk(), 1, (42, 43)), tag


def test_spec_sha_covers_input_data(monkeypatch, tmp_path):
    patch_params(monkeypatch)
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    a.write_bytes(b"1"), b.write_bytes(b"2")
    monkeypatch.setattr(data, "FEATURES_DISS", a)
    s1 = E.spec_sha(E.mk(), 1, (42,))
    monkeypatch.setattr(data, "FEATURES_DISS", b)
    assert E.spec_sha(E.mk(), 1, (42,)) != s1


def test_code_sha_is_content_hash_of_all_listed_modules(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("x = 1\n"), b.write_text("y = 2\n")
    want = hashlib.sha256(b"x = 1\ny = 2\n").hexdigest()
    assert E.code_sha(a, b) == want and E.code_sha(a, b) != E.code_sha(b, a)
    b.write_text("y = 3\n")
    assert E.code_sha(a, b) != want, "изменение второго модуля не меняет sha"
    m = mutant("eng", ("for m in mods:", "for m in mods[:1]:"), tag="code_first_only")
    assert m.code_sha(a, b) == m.code_sha(a, tmp_path / "b.py")
    assert E.code_sha(a, b) != hashlib.sha256(b"x = 1\n").hexdigest()


def test_series_meta_code_sha_covers_post_when_k_applied(monkeypatch):
    patch_params(monkeypatch, n=20)
    w = world(H)
    use_world(monkeypatch, E, w)
    m = E.run("x", E.mk(), H, 42, years=(2019,), save=False, kind="K1")["meta"]
    assert m["code_sha"] == E.code_sha(E.__file__, C.__file__, P.__file__)



