"""Мутанты в КОПИИ модулей автора (файлы репозитория не меняются): исходник модуля правится в памяти, подставляется в sys.modules, затем в процессе
запускаются тесты автора. Использование: python3 v7_mutants.py <имя_мутанта> <набор: unit|all>.
unit = core + boot + mut (синтетика, без рядов); all = + real + sverka (на реальных рядах и csv листа)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
sys.path.insert(0, str(ROOT))
PKG = "models_v2.gl3v.xgbfix"
MUT = {  # мутант: (модуль, что заменить, на что)
    "M1_butstrap_pul_vmesto_srednego_po_bumagam": ("h22_boot", "out.append(((W @ A) / (W @ P)).mean(axis=1))", "out.append((W @ A).sum(axis=1) / (W @ P).sum(axis=1))"),
    "M2_blok_ignoriruetsya_iid": ("h22_boot", "idx = boot.stationary_indices(T, block, min(CHUNK, B - s), rng)", "idx = boot.stationary_indices(T, 1, min(CHUNK, B - s), rng)"),
    "M3_loto_bez_vyvoda_p2_v_verdikte": ("h22_verdict", '"П2": (loto_max <= GOAL, loto_max, GOAL', '"П2": (True, loto_max, GOAL'),
    "M4_zerno_p5_pervoe_a_ne_naibolshee": ("h22_verdict", "max(seeds) <= GOAL, max(seeds)", "seeds[0] <= GOAL, max(seeds)"),
    "M5_bez_vyhodnyh_tolko_subbota": ("h22_data", 'L["date"].dt.dayofweek < 5', 'L["date"].dt.dayofweek != 5'),
    "M6_gody_bez_vozvrashcheniya": ("h22_boot", "idx = np.random.default_rng(seed).integers(0, ny, size=(B, ny))", "idx = np.random.default_rng(seed).permuted(np.tile(np.arange(ny), (B, 1)), axis=1)"),
}


def load_mutant(name):
    mod, old, new = MUT[name]
    import importlib

    pkg = importlib.import_module(PKG)
    path = ROOT / "models_v2/gl3v/xgbfix" / f"{mod}.py"
    src = path.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"замена не найдена: {old!r}"
    full = f"{PKG}.{mod}"
    spec = importlib.util.spec_from_file_location(full, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[full] = m
    setattr(pkg, mod, m)
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)  # noqa: S102
    return m


if __name__ == "__main__":
    import pytest

    name, kit = sys.argv[1], sys.argv[2]
    if name != "none":
        load_mutant(name)
    files = ["core", "boot", "mut"] + (["real", "sverka"] if kit == "all" else [])
    args = ["-q", "-p", "no:cacheprovider", "-W", "ignore"] + [f"tests/test_gl3v_xgbfix_h22_{f}.py" for f in files]
    import os

    os.chdir(ROOT)
    sys.exit(pytest.main(args))
