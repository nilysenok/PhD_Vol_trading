"""AC-CORE-T, тестировщик: проверки (`chk_*`), часть 2 — объявления сценариев и сидов (в т. ч. S-weak′, Ж-272 / AC-M27) и независимость F_d от заглушки и от Y_d (Ж-272, S_AC_SPEC_ADD разд. 5).
Функции принимают модуль `w` (боевой или мутант) и роняют AssertionError; вызываются из `test_s18_ac_world.py` (честный — обязан пройти) и `test_s18_ac_world_mut.py` (мутанты — обязаны упасть).
Проверочный набор не генерируется; ничего не пишется."""
import inspect

import numpy as np

import s18_ac_world_helpers as H
import test_s18_ac_world_chk as K


def chk_scen(w):
    """Сценарии объявлены до счёта (разд. 5.3, ADD разд. 3): θ*, вид шума; S-weak′ — тот же шум cal."""
    assert {k: (tuple(v[0]) if v[0] is not None else None) for k, v in w.SCEN.items()} == H.THETA
    assert {k: v[1] for k, v in w.SCEN.items()} == H.NOISE
    assert dict(w.SEEDS) == {"tune": H.SEED_TUNE, "valid": H.SEED_VALID} and w.KMAX == 400


def chk_z(w):
    """AC-M27: `z_of` без аргумента сценария; Z настроечного набора = `iv_syn.noise(SeedSequence([20261114, 271, 1, r]))` побитно, обоих видов; Z не зависит от сценария."""
    assert list(inspect.signature(w.z_of).parameters) == ["name", "r", "kind"]
    for kind in ("cal", "stress"):
        for r in (0, 1, 15):
            assert np.array_equal(w.z_of("tune", r, kind), H.z_tune(r, kind))
    assert np.array_equal(w.z_of("tune", 0, H.NOISE["weak"]), w.z_of("tune", 0, H.NOISE["mem"])) and H.NOISE["weak"] == w.SCEN["weak"][1]


def chk_stub(w, scen: str = "mem", days=(0, 40, 130), stubs=(1.0, 7.0)):
    """Ж-272: F^seq_d = 𝓛(Y⁽ᵈ⁾, C*).F_d не зависит от значения заглушки (1 и 7 — побитно) и от Y_d, вписанного в позицию d, и равна F*_d (Пикар) побитно. Слои — `w.layers_of`."""
    g, c = K.gen(w, scen), H.c_star(scen)
    for d in days:
        for s in stubs:
            assert H.f_day(w.layers_of, c, g["Y"], d, s) == g["F"][d], (d, s, "F_d зависит от заглушки или ≠ Пикару")
        assert H.f_day(w.layers_of, c, g["Y"], d, 1.0, own=g["Y"][d]) == g["F"][d], (d, "в F_d использован Y_d")
