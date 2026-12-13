"""W15-WP, тестировщик: `wwp_chk` — заморозка, замок, единственный допуск (№ 174, 192), проверки `--pre` на мутантах рабочего пути, режим «только чтение» (№ 123).
Допуск проверяется на пустых путях tmp_path с подменой `connected`, `WS.syn`, `_D` (расчёт синтетики и боевые FREEZE / ADMIT не вызываются; `_shas` и `snapshot` — настоящие, только чтение).
Мутанты (RISKS.md №): 7, 8, 9 (k_pit, k_blocks), 1/2/3/10 (k_nest, k_blocks), 18 (№ 192), 19 (замок после расчёта; исключение снимает замок; запись до отказа), 20 (`ro = True`), 22.
Seeds: 86090…86094 (передаются в `cfg`, расчёт подменён)."""
from __future__ import annotations

import json
import types

import numpy as np
import pytest

import s18_wwp_helpers as H
import test_s18_wwp_walk as TW
from models_v2.s18 import wwp_chk as CK

guard = H.guard
CFG = dict(null=(86090, 86091, 86092), eff=(86093,), het=(86094,))
FAKE_WS = types.SimpleNamespace(syn=lambda D, cfg: ([], {"null_wwp1": 1, "eff_wwp1": 1, "het": 1}))
LOCK_OLD = "    lock.write_text(json.dumps({\"v\": \"wwp-lock-1\""
LOCK_OFF = "    (lambda *a, **k: None)(json.dumps({\"v\": \"wwp-lock-1\""
CALC = "    bad = (pre or _pre)()\n    print(\"ДОПУСК"
FROZEN_OLD = "    return [\"%s: %s ≠ FREEZE\" % (g, k) for g in (\"files\", \"closure\") for k in sorted(set(fr[g]) | set(now[g])) if fr[g].get(k) != now[g].get(k)]"
FROZEN_MERGED = "    fr, now = {**fr[\"files\"], **fr[\"closure\"]}, {**now[\"files\"], **now[\"closure\"]}\n    return [\"%s ≠ FREEZE\" % k for k in sorted(set(fr) | set(now)) if fr.get(k) != now.get(k)]"


def fakes(C, connected=True):
    return H.patched_ctx(C, connected=lambda: connected, WS=FAKE_WS, _D=lambda: None)


def _no_calc(log, msg):
    def pre():
        log.append(msg)
        return {}
    return pre


def chk_admit(C, tmp):
    """Весь контракт допуска на tmp_path: порядок, отказы до замка, единственность, исключение, режим «только чтение»."""
    out, lock, frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
    with fakes(C):
        called = []
        H.expect_refuse(lambda: C.admit(CFG, out, lock, frz, pre=_no_calc(called, "без FREEZE")), "допуск без FREEZE")
        assert not called and not lock.exists() and not out.exists(), "расчёт / замок без FREEZE"
        C.freeze(frz, out, lock)
        rec = json.loads(frz.read_text(encoding="utf-8"))
        assert rec["v"] == "wwp-freeze-1" and rec["gamma"] == 0.5 and set(rec["sha256"]) == {"files", "closure"}, "содержимое FREEZE"
        for g in ("files", "closure"):      # подмена sha в одной группе при той же строке в другой (№ 192: ключ wwp_model.py есть в обеих группах)
            r2 = json.loads(json.dumps(rec))
            r2["sha256"][g]["models_v2/s18/wwp_model.py"] = "0" * 64
            f2 = tmp / ("FREEZE_bad_%s.json" % g)
            f2.write_text(json.dumps(r2), encoding="utf-8")
            H.expect_refuse(lambda: C.admit(CFG, out, lock, f2, pre=_no_calc(called, "чужой sha " + g)), "sha (%s) ≠ FREEZE" % g)
        assert not called and not lock.exists(), "расчёт / замок при подменённом sha"
        order = []
        rc = C.admit(CFG, out, lock, frz, pre=lambda: order.append(lock.exists()) or {})
        r = json.loads(out.read_text(encoding="utf-8"))
        assert rc == 0 and order == [True], "замок не существовал к началу расчёта (замок после расчёта): %s" % order
        assert r["v"] == "wwp-admit-1" and r["admitted"] is True and r["read_only"] is True and r["gamma"] == 0.5, "содержимое результата допуска"
        assert lock.exists(), "замок снят после допуска (замок не снимается)"
        assert json.loads(lock.read_text(encoding="utf-8"))["v"] == "wwp-lock-1", "содержимое замка"
        before = out.read_bytes()
        H.expect_refuse(lambda: C.admit(CFG, out, lock, frz, pre=_no_calc(called, "повтор")), "повтор при замке и результате")
        assert not called and out.read_bytes() == before, "повторный допуск: расчёт или перезапись результата (запись до отказа)"
        out.unlink()
        H.expect_refuse(lambda: C.admit(CFG, out, lock, frz, pre=_no_calc(called, "замок")), "повтор при одном замке")
        assert not called and not out.exists(), "результат записан при существующем замке"
        H.expect_refuse(lambda: C.freeze(frz, out, lock), "повторная заморозка")
        lock.unlink()
        lock2, out2 = tmp / "ADMIT2.lock", tmp / "ADMIT2.json"

        def boom():
            raise RuntimeError("исключение в середине допуска (подложено)")
        try:
            C.admit(CFG, out2, lock2, frz, pre=boom)
        except RuntimeError:
            pass
        assert lock2.exists() and not out2.exists(), "исключение в середине: замок снят или записан результат"
        H.expect_refuse(lambda: C.admit(CFG, out2, lock2, frz, pre=_no_calc(called, "после исключения")), "повтор после исключения")
        assert not called


def chk_admit_read_only_flag(C, tmp):
    """Расчёт изменил файл рядом (в охраняемых снимком) — admitted False, rc 1, read_only False (№ 123)."""
    out, lock, frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
    with fakes(C):
        C.freeze(frz, out, lock)
        rc = C.admit(CFG, out, lock, frz, pre=lambda: (tmp / "junk.txt").write_text("x") and {} or {})
        r = json.loads(out.read_text(encoding="utf-8"))
        assert rc == 1 and r["admitted"] is False and r["read_only"] is False, "запись во время допуска не снимает read_only / admitted: rc %d, %s" % (rc, {k: r[k] for k in ("admitted", "read_only")})


def chk_admit_requires_wave_table(C, tmp):
    out, lock, frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
    with fakes(C, connected=False):
        C.freeze(frz, out, lock)
        called = []
        H.expect_refuse(lambda: C.admit(CFG, out, lock, frz, pre=_no_calc(called, "нет в таблице")), "W15/WP нет в таблице волн")
        assert not called and not lock.exists(), "замок или расчёт при отсутствии волны в таблице"


def chk_freeze_single(C, tmp):
    frz, out, lock = tmp / "F.json", tmp / "A.json", tmp / "A.lock"
    C.freeze(frz, out, lock)
    H.expect_refuse(lambda: C.freeze(frz, out, lock), "повтор")
    frz.unlink()
    out.write_text("{}")
    H.expect_refuse(lambda: C.freeze(frz, out, lock), "заморозка при существующем результате допуска")


CHECKS = (chk_admit, chk_admit_read_only_flag, chk_admit_requires_wave_table, chk_freeze_single)


# ---------------------------------------------------------------- честный код
@pytest.mark.parametrize("chk", CHECKS)
def test_honest_admit_contract(chk, tmp_path):
    chk(CK, tmp_path)


def test_honest_frozen_bad_per_group_and_roles_and_files():
    """Объявленный состав замороженных файлов: модули и документы WP; ключи групп files / closure пересекаются (на этом держится № 192)."""
    sh = CK._shas()
    assert set(sh) == {"files", "closure"} and "models_v2/s18/wwp_model.py" in sh["files"] and "models_v2/s18/wwp_model.py" in sh["closure"], "состав FREEZE"
    assert all(len(v) == 64 or v == "нет" for g in sh.values() for v in g.values()), "sha в замороженных группах"
    assert CK.frozen_bad(H.ROOT / "docs/nonexistent_FREEZE.json"), "frozen_bad без файла FREEZE не отказывает"


# ---------------------------------------------------------------- мутанты допуска
MUT_ADMIT = {
    "merged_dict_192": ([(FROZEN_OLD, FROZEN_MERGED)], chk_admit),
    "lock_after_calc": ([(LOCK_OLD, LOCK_OFF), (CALC, "    bad = (pre or _pre)()\n    lock.write_text(\"{}\")\n    print(\"ДОПУСК")], chk_admit),
    "lock_removed_on_exception": ([(CALC, "    try:\n        bad = (pre or _pre)()\n    finally:\n        lock.unlink()\n    print(\"ДОПУСК")], chk_admit),
    "ro_always_true": ([("    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before", "    ro = True")], chk_admit_read_only_flag),
    "overwrite_allowed": ([("    if out.exists() or lock.exists():\n        raise SystemExit(", "    if False:\n        raise SystemExit(")], chk_admit),
    "wave_table_not_checked": ([("    if not connected():\n        raise SystemExit(\"W15/WP нет в таблице волн — допуск отказан до расчёта, замок не пишется\")\n", "")], chk_admit_requires_wave_table),
    "freeze_repeat_allowed": ([("    if path.exists() or out.exists() or lock.exists():\n        raise SystemExit(", "    if False:\n        raise SystemExit(")], chk_freeze_single),
}


@pytest.mark.parametrize("name", sorted(MUT_ADMIT))
def test_mutants_admit_caught(name, tmp_path):
    pairs, chk = MUT_ADMIT[name]
    C = H.mutant(tmp_path, "wwp_chk", pairs, tag=name)
    sub = tmp_path / "w"
    sub.mkdir()
    assert H.is_caught(chk, C, sub), "мутант допуска %s не пойман" % name


def test_mutant_admit_writes_result_before_refusal_caught(tmp_path):
    """№ 174: результат допуска записан раньше отказа/проверок — на отказе `chk_admit` не должен видеть ни замка, ни результата; мутант: `out.write_text("{}")` в начале admit."""
    C = H.mutant(tmp_path, "wwp_chk", [("    fb = frozen_bad(frz)\n", "    out.write_text(\"{}\")\n    fb = frozen_bad(frz)\n")], tag="w0")
    sub = tmp_path / "w"
    sub.mkdir()
    assert H.is_caught(chk_admit, C, sub), "запись результата до отказа не поймана"


# ---------------------------------------------------------------- «только чтение» режимов main (№ 123, мутант 20)
def chk_main_read_only(C, tmp):
    docs = tmp / "docs"
    docs.mkdir()
    with H.patched_ctx(C, nest_drr=lambda: []):
        assert C.main(["--nest-drr"]) == 0, "честный режим не rc 0"
    with H.patched_ctx(C, nest_drr=lambda: (docs / "x.txt").write_text("x") and [] or []):
        assert C.main(["--nest-drr"]) == 1, "режим записал файл в охраняемый каталог документов, rc 0 (мутант `ro = True`)"


def _copy_with_docs(tmp, pairs=()):
    docs = tmp / "docs"
    return H.mutant(tmp, "wwp_chk", [("OUTD = WFD.ROOT / \"docs/otchety/harj_struct/W15/WP\"", "OUTD = Path(%r)" % str(docs))] + list(pairs), tag="o%d" % len(pairs))


def test_honest_main_read_only_flag(tmp_path):
    chk_main_read_only(_copy_with_docs(tmp_path), tmp_path)


def test_mutant_20_main_ro_always_true_caught(tmp_path):
    C = _copy_with_docs(tmp_path, [("    ro = snapshot() == before", "    ro = True")])
    assert H.is_caught(chk_main_read_only, C, tmp_path), "`--…` пишет файл, а main возвращает 0 — не поймано"


# ---------------------------------------------------------------- проверки --pre на мутантах рабочего пути
def mut_model(tmp_path, pairs, tag):
    return H.mutant(tmp_path, "wwp_model", pairs, tag)


BL_OLD = "    lab, rest = np.zeros(n, int), n - K * size\n    for k in range(1, K):\n        lab[rest + k * size: rest + (k + 1) * size] = k\n    return lab"
FIX_POOL = ("pool = pool or (lambda a: RL.pool_of(\"CK\", None, x, a))", "pool = pool or (lambda a: np.append(RL.pool_of(\"CK\", None, x, a), a))")
FIX_GUARD = ("if len(P) and D[\"tp\"][P].max() > D[\"d\"][a]:", "if False:")


def test_honest_pre_inputs_reg_blocks_scan():
    assert CK.k_inputs() == [] and CK.k_reg() == [] and CK.k_blocks() == [] and CK.k_scan() == [], "честные --pre: inputs, reg, blocks, scan"


@pytest.mark.parametrize("tag,pair", [("from_start", (BL_OLD, "    return np.minimum(np.arange(n) // size, K - 1)")), ("small_rest", (BL_OLD, "    lab = (n - 1 - np.arange(n)) // size\n    return lab.max() - lab"))])
def test_mutants_2_3_k_blocks_catches(tag, pair, tmp_path):
    C = H.mutant(tmp_path, "wwp_chk", [], tag="b")
    C.WM = mut_model(tmp_path, [pair], tag)
    assert C.k_blocks(), "k_blocks не видит мутанта блоков %s" % tag


def test_mutant_8_block_with_future_pair_k_blocks_catches(tmp_path):
    """Блок (последний) со ссылкой на пары t⁺ > D: пул «закрыто + 1» ⇒ k_blocks видит tp.max() > D."""
    C = H.mutant(tmp_path, "wwp_chk", [], tag="b8")
    C.RL = types.SimpleNamespace(pool_of=lambda *a: np.append(CK.RL.pool_of(*a), a[3]))
    assert C.k_blocks(), "k_blocks не видит пул с парой t⁺ > D"


def test_mutant_7_closed_plus_one_k_pit_catches(tmp_path):
    C = H.mutant(tmp_path, "wwp_chk", [], tag="p")
    C.PW = H.mutant(tmp_path, "wwp_walk", [FIX_POOL, FIX_GUARD], "pw")
    C._C.clear()
    assert C.k_pit(), "k_pit не видит «закрыто + 1» без сторожа в проходе"


def test_honest_k_nest_independent_optimum_and_mutants(tmp_path):
    assert CK.k_nest() == [], "честный --pre nest"
    for tag, pairs in (("no_ubar", [("G = np.add.reduceat(q + h - U, st) / nb", "G = np.add.reduceat(q + h, st) / nb")]),
                       ("from_start", [(BL_OLD, "    return np.minimum(np.arange(n) // size, K - 1)")])):
        C = H.mutant(tmp_path, "wwp_chk", [], tag="n" + tag)
        C.PW = H.mutant(tmp_path, "wwp_walk", [], "pn" + tag)
        C.PW.WM = mut_model(tmp_path, pairs, "mn" + tag)
        C._C.clear()
        assert C.k_nest(), "k_nest не видит мутанта %s" % tag
