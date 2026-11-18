"""W12-ME: мутанты `wme_model.scales` — копии модуля в scratchpad `w12/me/mut_scales/`, основной код не меняется.
Каждый мутант должен ронять конкретную проверку из `test_s18_wme_scales.py` (и падение должно быть AssertionError, а не сбоем загрузки).
Мутант без различимого эффекта (`key_no_n`) — эквивалентный: n входит в sha неявно (длина байт), тест фиксирует это явно."""
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("wme_scales_helpers", Path(__file__).with_name("test_s18_wme_scales.py"))
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)

MUT_DIR = H.SCR / "mut_scales"
KEY = "for x in (V.rl, V.ok, V.jl, V.lnrv, V.ln1pj, V.bw, V.bm):"
CALL = "key = (V.n, h.hexdigest(), _mem, filters, _rms_jac)"

MUTANTS = {
    # имя: (старый фрагмент, новый, проверки, которые обязаны упасть)
    **{"key_no_%s" % n: (KEY, KEY.replace("V.%s, " % n, "").replace(", V.%s" % n, ""), [("input", n)]) for n in H.INPUTS},
    "key_no_funcs": (CALL, "key = (V.n, h.hexdigest())", [("func", f) for f in H.FUNCS]),
    "rms_columns_reversed": ("return torch.sqrt((J ** 2).mean(0))", "return torch.sqrt((J ** 2).mean(0)).flip(0)", [("old",), ("ref",)]),
    "cache_returns_other_view": ("    return _S[key].clone()", "    return list(_S.values())[0].clone()", [("other",)]),
    "cache_returns_same_object": ("    return _S[key].clone()", "    return _S[key]", [("repeat",)]),
    "floor_removed": ("min=1e-6", "min=0.0", [("floor",)]),
}


def build(name: str):
    old, new, _ = MUTANTS[name]
    src = (Path(H.NEW.__file__)).read_text(encoding="utf-8")
    assert src.count(old) == 1, "фрагмент мутации не найден ровно один раз: %s" % name
    src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    p = MUT_DIR / ("wme_model_%s.py" % name)
    p.write_text(src, encoding="utf-8")
    return H.load_module(p, "wme_model_mut_%s" % name)


def run_check(M, OLD, c):
    M._S.clear()
    try:
        if c[0] == "input":
            H.chk_input_miss(M, c[1])
        elif c[0] == "func":
            H.chk_func_miss(M, c[1])
        else:
            {"old": H.chk_bitwise_vs_old, "ref": H.chk_bitwise_vs_scales, "other": H.chk_other_view,
             "repeat": H.chk_cache_repeat, "floor": H.chk_floor}[c[0]](M, OLD)
    except AssertionError:
        return True
    finally:
        M._S.clear()
    return False


@pytest.fixture(scope="module")
def OLD():
    return H.load_module(H.OLD_PATH, "wme_model_v2_old_scales_mut")


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_is_caught(name, OLD):
    M = build(name)
    checks = MUTANTS[name][2]
    caught = [c for c in checks if run_check(M, OLD, c)]
    # key_no_funcs: должны ловиться все три подмены функций; прочие — достаточно своей проверки (jl ловится по промаху, значение s не меняет)
    need = len(checks) if name == "key_no_funcs" else 1
    assert len(caught) >= need, "мутант %s не пойман: %s" % (name, [c for c in checks if c not in caught])


def test_honest_module_passes_every_check_used_on_mutants(OLD):
    """Контроль: те же проверки на настоящем модуле — все проходят (иначе «пойман» ничего не значит)."""
    for name in MUTANTS:
        for c in MUTANTS[name][2]:
            assert not run_check(H.NEW, OLD, c), "честный модуль падает на %r" % (c,)


def test_mutant_without_n_in_key_is_equivalent():
    """n не обязателен в ключе: длина входов входит в sha. Мутант `key_no_n` — эквивалентный, различающего теста нет."""
    old, new = CALL, "key = (h.hexdigest(), _mem, filters, _rms_jac)"
    src = Path(H.NEW.__file__).read_text(encoding="utf-8").replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    p = MUT_DIR / "wme_model_key_no_n.py"
    p.write_text(src, encoding="utf-8")
    M = H.load_module(p, "wme_model_mut_key_no_n")
    for chk in (H.chk_bitwise_vs_scales, H.chk_cache_repeat, H.chk_other_view):
        M._S.clear()
        chk(M, None)
    M._S.clear()
