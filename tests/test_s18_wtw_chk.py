"""W15-TW, тестировщик: `wtw_chk` — заморозка, замок, единственность допуска (№ 174, 192), «только чтение» (№ 123), seeds, роли, замыкание (склад DR по sha), CLI (№ 187), сторож (№ 204);
проверки `--pre` на реальном складе (только чтение; реальная RV не считается: k_long не вызывается). `_shas` и `snapshot` подменены управляемыми словарями; пути FREEZE / ADMIT / LOCK — tmp_path;
расчёт допуска (`TS.syn`, `_pre`) заменён заглушками. Допуск 95900…95999 не вызывается (константы только читаются). Seeds стенда 85905…85909."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import s18_wtw_helpers as H
from models_v2.s18 import wtw_chk as C0
from models_v2.s18 import wtw_walk as BW

guard = H.guard
CAUGHT = H.CAUGHT
SHARED = "models_v2/s18/wtw_walk.py"
K249 = ('LAM_L, BETA, S0, NP, K_SHORT = 0.25, 0.10, KS.S0, 2, 250', 'LAM_L, BETA, S0, NP, K_SHORT = 0.25, 0.10, KS.S0, 2, 249')


class Env:
    def __init__(self, C, mp, tmp):
        self.C, self.tmp = C, tmp
        self.files = {f: "f" * 64 for f in C0.FILES_FIX}
        self.clos = {SHARED: "f" * 64, "models_v2/s18/wf_data.py": "c" * 64, "store_sha256": "s" * 64}
        self.snap = {"reg": "1", "rck": "2"}
        self.calls = []
        mp.setattr(C, "_shas", lambda: {"files": dict(self.files), "closure": dict(self.clos)})
        mp.setattr(C, "snapshot", lambda outd=None, skip=(): dict(self.snap))
        mp.setattr(C, "connected", lambda: True)
        mp.setattr(C, "_D", lambda: {})
        mp.setattr(C.TS, "syn", lambda cfg, D: ([], {"null_TW1": {}, "eff_TW1": {}, "eff_win": {}}))
        self.out, self.lock, self.frz = tmp / "ADMIT.json", tmp / "ADMIT.lock", tmp / "FREEZE.json"
        self.cfg = {"null": (1, 2), "eff": (3,), "stat": (4,), "flip": (5,)}

    def pre(self, ret=None):
        return lambda: self.calls.append(self.lock.exists()) or ({} if ret is None else ret)

    def admit(self, pre=None):
        return self.C.admit(self.cfg, self.out, self.lock, self.frz, pre=pre or self.pre())


def a_no_freeze(C, mp, tmp):
    e = Env(C, mp, tmp)
    H.expect_refuse(lambda: e.admit(), "допуск без FREEZE")
    assert not e.lock.exists() and e.calls == [], "замок / расчёт при отказе заморозки"


def a_tamper(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    for what, fn in (("файл", lambda: e.files.__setitem__(C0.FILES_FIX[1], "x" * 64)), ("общий ключ файлов и замыкания", lambda: e.files.__setitem__(SHARED, "x" * 64)),
                     ("замыкание", lambda: e.clos.__setitem__("models_v2/s18/wf_data.py", "x" * 64)), ("склад DR", lambda: e.clos.__setitem__("store_sha256", "x" * 64))):
        fn()
        H.expect_refuse(lambda: e.admit(), "допуск при подмене: " + what)
        assert not e.lock.exists() and e.calls == [], "замок при подмене: " + what
        e.files, e.clos = {f: "f" * 64 for f in C0.FILES_FIX}, {SHARED: "f" * 64, "models_v2/s18/wf_data.py": "c" * 64, "store_sha256": "s" * 64}
    for g in ("files", "closure"):      # подмена в самом FREEZE по ключу, общему с замыканием (№ 192), в каждой группе по отдельности
        rec = json.loads(e.frz.read_text(encoding="utf-8"))
        rec["sha256"][g][SHARED] = "0" * 64
        f2 = tmp / ("FREEZE_%s.json" % g)
        f2.write_text(json.dumps(rec), encoding="utf-8")
        H.expect_refuse(lambda: e.C.admit(e.cfg, e.out, e.lock, f2, pre=e.pre()), "допуск при подмене sha в FREEZE (%s, общий ключ)" % g)
        assert not e.lock.exists() and e.calls == [], "замок при подмене в FREEZE (%s)" % g


def a_order(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    assert e.admit() == 0 and e.calls == [True], "замок не существовал к началу расчёта: %s" % e.calls
    lk, r = json.loads(e.lock.read_text(encoding="utf-8")), json.loads(e.out.read_text(encoding="utf-8"))
    assert lk["v"] == "wtw-lock-1" and r["v"] == "wtw-admit-1" and r["admitted"] is True and r["read_only"] is True and r["fail"] == {}, "содержимое замка / результата"


def a_repeat(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    e.admit()
    n = len(e.calls)
    H.expect_refuse(lambda: e.admit(), "повтор при замке и результате")
    e.out.unlink()
    H.expect_refuse(lambda: e.admit(), "повтор при одном замке")
    assert len(e.calls) == n, "расчёт при повторе"


def a_exception(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)

    def boom():
        raise RuntimeError("подложено")
    try:
        e.admit(pre=boom)
        raise AssertionError("исключение проглочено")
    except RuntimeError:
        pass
    assert e.lock.exists() and not e.out.exists(), "исключение: замок снят или записан результат"
    H.expect_refuse(lambda: e.admit(), "повтор после исключения")


def a_not_connected(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    mp.setattr(C, "connected", lambda: False)
    H.expect_refuse(lambda: e.admit(), "допуск без строки в таблице волн")
    assert not e.lock.exists() and e.calls == [], "замок без таблицы волн"


def a_readonly_flag(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    rc = e.admit(pre=lambda: e.snap.__setitem__("reg", "изменён") or {})
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["read_only"] is False and r["admitted"] is False, "запись в охраняемые файлы не снимает read_only / допуск"


def a_fail_flag(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    rc = e.admit(pre=lambda: {"pit": ["подложено"]})
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and "pit" in r["fail"], "красная проверка не снимает допуск"


def a_syn_fail(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    mp.setattr(C.TS, "syn", lambda cfg, D: (["A-B8 подложено"], {}))
    rc = e.admit()
    r = json.loads(e.out.read_text(encoding="utf-8"))
    assert rc == 1 and r["admitted"] is False and r["fail"].get("syn"), "красное условие допуска не снимает допуск"


def a_freeze_once(C, mp, tmp):
    e = Env(C, mp, tmp)
    C.freeze(e.frz, e.out, e.lock)
    first = e.frz.read_bytes()
    H.expect_refuse(lambda: C.freeze(e.frz, e.out, e.lock), "повторная заморозка")
    e.frz.unlink()
    e.lock.write_text("{}")
    H.expect_refuse(lambda: C.freeze(e.frz, e.out, e.lock), "заморозка при существующем замке")
    assert not e.frz.exists(), "FREEZE записан при отказе"
    assert json.loads(first)["v"] == "wtw-freeze-1" and set(json.loads(first)["sha256"]) == {"files", "closure"}, "формат"


def _main_env(C, mp, tmp, touch):
    e = Env(C, mp, tmp)
    mp.setattr(C, "_pre", lambda: (e.snap.__setitem__("reg", "изменён") if touch else None) or {"a": []})
    return C.main(["--pre"])


def a_main_readonly(C, mp, tmp):
    assert _main_env(C, mp, tmp, True) == 1, "--pre, изменивший охраняемые файлы, вернул rc 0 (№ 123)"


def a_main_clean(C, mp, tmp):
    assert _main_env(C, mp, tmp, False) == 0, "честный --pre без записи вернул не 0"


def a_seeds(C, mp, tmp):
    r = lambda t: (t[0], t[-1], len(t))  # noqa: E731
    A, S, L = C.CFG["admit"], C.CFG["smoke"], C.CFG["lock"]
    ks = ("null", "eff", "stat", "flip")
    assert [r(A[k]) for k in ks] == [(95900, 95949, 50), (95950, 95969, 20), (95970, 95974, 5), (95975, 95979, 5)], "допуск: диапазоны SEEDS.md"
    assert [r(S[k]) for k in ks] == [(84910, 84959, 50), (84960, 84979, 20), (84980, 84984, 5), (84985, 84989, 5)], "smoke: диапазоны"
    assert [tuple(L[k]) for k in ks] == [(84990, 84991, 84992), (84993,), (84994,), (84995,)], "lock: seeds"
    sets = [set(c[k]) for c in (A, S, L) for k in c]
    assert sum(map(len, sets)) == len(set().union(*sets)), "seeds допуска / smoke / lock пересекаются"
    adm = set().union(*[set(A[k]) for k in A])
    assert not adm & set(range(84900, 85000)) and not adm & set(range(85900, 86000)) and not adm & set(range(89800, 90000)), "допуск пересекает разработку / тесты / проверяющих"
    assert (C.PRE_NULL, C.PRE_EFF, C.PRE_PIT, C.PRE_STAT, C.PRE_FLIP) == (84900, 84901, 84902, 84903, 84904), "seeds проверок --pre"


def a_files_fix(C, mp, tmp):
    need = {"models_v2/s18/wtw_walk.py", "models_v2/s18/wtw_syn.py", "models_v2/s18/wtw_chk.py"} | {"docs/otchety/harj_struct/W15/TW/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "SEEDS.md", "RISKS.md")}
    assert need <= set(C.FILES_FIX), "заморозка не охватывает модули / документы: %s" % sorted(need - set(C.FILES_FIX))
    assert C.ROLES == {"W15-TW1": "main", "W15-TWs": "abl"}, "роли"


def a_real_shas(C, mp, tmp):
    s = C._shas()
    assert set(s["files"]) == set(C.FILES_FIX) and all(s["files"][f] == C._sha(H.ROOT / f) and s["files"][f] != "нет" for f in C.FILES_FIX), "files: sha ≠ файлам"
    cl = s["closure"]
    assert cl.get("store_sha256") == BW.STORE_SHA and SHARED in cl, "closure: склад DR (массивы) / wtw_walk"
    for p in ("data/regen/harj_struct/W15/DR/store/wdr_store.npz", "data/regen/harj_struct/W15/DR/W15-DRr.parquet", "data/regen/harj_struct/W9/X/W9-U1n.parquet"):
        assert p in cl and cl[p] == C._sha(H.ROOT / p) != "нет", "closure без входа %s (склад DR / DRr / W9 не сверяются по sha)" % p
    assert any(k.endswith("wk_model.py") for k in cl) and any(k.endswith("ws_model.py") for k in cl), "closure без модулей процедуры (wk_model, ws_model)"


def a_real_reg(C, mp, tmp):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        assert C.k_reg() == [], "REG.json не проходит разбор / роли / card_sha256"
        d = tmp / "docs"
        d.mkdir()
        (d / "CARD.md").write_bytes((H.TWD / "CARD.md").read_bytes())
        (d / "REG.json").write_bytes((H.TWD / "REG.json").read_bytes())
        mp.setattr(C, "OUTD", d)
        assert C.k_reg() == [], "копия REG.json / CARD.md отказана"
        (d / "CARD.md").write_bytes((H.TWD / "CARD.md").read_bytes() + b"\n.")
        assert C.k_reg() != [], "card_sha256 ≠ sha CARD.md не отказан"
        (d / "CARD.md").write_bytes((H.TWD / "CARD.md").read_bytes())
        r = json.loads((H.TWD / "REG.json").read_text(encoding="utf-8"))
        r["rows"][1]["role"] = "main"
        (d / "REG.json").write_text(json.dumps(r), encoding="utf-8")
        assert C.k_reg() != [], "роль W15-TWs main (≠ abl) не отказана"


def a_inputs_store(C, mp, tmp):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        assert C.k_inputs() == [], "честные входы: k_inputs не пуст"
        mp.setattr(C.BW, "STORE_FILE_SHA", "0" * 64)
        bad = C.k_inputs()
    assert any("склад DR (файл)" in b for b in bad), "k_inputs не сверяет sha файла склада DR"


def a_real_pre(C, mp, tmp):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        for name in ("k_window", "k_nest", "k_level", "k_pit"):
            assert getattr(C, name)() == [], "честная проверка %s не пуста" % name
        assert C.connected() and C.k_scan() == [], "команда TW не в таблице волн / скан изоляции не пуст"


HONEST = [a_no_freeze, a_tamper, a_order, a_repeat, a_exception, a_not_connected, a_readonly_flag, a_fail_flag, a_syn_fail, a_freeze_once, a_main_readonly, a_main_clean, a_seeds, a_files_fix,
          a_real_shas, a_real_reg, a_inputs_store, a_real_pre]
MUT = {
    "C-m01_dopusk_bez_FREEZE": ([("    fb = frozen_bad(frz)\n    if fb:", "    fb = []\n    if fb:")], a_no_freeze),
    "C-m02_sverka_ne_vklyuchaet_files": ([('for g in ("files", "closure")', 'for g in ("closure",)')], a_tamper),
    "C-m03_sverka_obedinyonnym_slovarem_192": ([('    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()\n',
                                                 '    fr, now = json.loads(path.read_text(encoding="utf-8"))["sha256"], _shas()\n    fr, now = {"files": {**fr["files"], **fr["closure"]}, "closure": {}}, {"files": {**now["files"], **now["closure"]}, "closure": {}}\n')], a_tamper),
    "C-m04_zamok_posle_rascheta": ([('    lock.write_text(json.dumps({"v": "wtw-lock-1"', '    (lambda *a, **k: 0)(json.dumps({"v": "wtw-lock-1"'), ("    bad = (pre or _pre)()\n", '    bad = (pre or _pre)()\n    lock.write_text("{}")\n')], a_order),
    "C-m05_povtor_dopuska_razreshen": ([("    if out.exists() or lock.exists():\n        raise SystemExit(\"%s или", "    if False:\n        raise SystemExit(\"%s или")], a_repeat),
    "C-m06_isklyuchenie_snimaet_zamok": ([("    bad = (pre or _pre)()\n", "    try:\n        bad = (pre or _pre)()\n    except BaseException:\n        lock.unlink()\n        raise\n")], a_exception),
    "C-m07_bez_tablitsy_voln": ([("    if not connected():\n        raise SystemExit(\"W15/TW", "    if False:\n        raise SystemExit(\"W15/TW")], a_not_connected),
    "C-m08_read_only_vsegda": ([("    ro = snapshot(out.parent, (out.name, lock.name, frz.name)) == before", "    ro = True")], a_readonly_flag),
    "C-m09_krasnoe_ne_snimaet_dopusk": ([("    ok = ro and not any(bad.values())\n    rec", "    ok = ro\n    rec")], a_fail_flag),
    "C-m10_syn_ne_uchityvaetsya": ([('    bad["syn"] = b\n', '    bad["syn"] = []\n')], a_syn_fail),
    "C-m11_zamorozka_perezapisyvaetsya": ([("    if path.exists() or out.exists() or lock.exists():", "    if False:")], a_freeze_once),
    "C-m12_main_ro_vsegda": ([("    ro = snapshot() == before", "    ro = True")], a_main_readonly),
    "C-m13_seeds_dopuska_v_razrabotke": ([("null=tuple(range(95900, 95950))", "null=tuple(range(84910, 84960))")], a_seeds),
    "C-m14_seeds_dopuska_v_testah": ([("eff=tuple(range(95950, 95970))", "eff=tuple(range(85950, 85970))")], a_seeds),
    "C-m15_zamorozka_bez_walk": ([('"wtw_walk.py", ', "")], a_files_fix),
    "C-m16_roli_TWs_main": ([('"W15-TWs": "abl"', '"W15-TWs": "main"')], a_files_fix),
    "C-m17_zamykanie_bez_sklada": ([("for p in (WFD.RCK, BW.W9_PATH, BW.STORE_PATH, BW.DRR_PATH)", "for p in (WFD.RCK, BW.W9_PATH)")], a_real_shas),
    "C-m18_zamykanie_bez_sha_massivov": ([('    out["store_sha256"] = BW.STORE_SHA\n', "")], a_real_shas),
    "C-m19_inputs_bez_sklada": ([('"склад DR (файл)": (_sha(BW.STORE_PATH), BW.STORE_FILE_SHA),\n           ', "")], a_inputs_store),
    "C-m20_reg_bez_card_sha": ([('card = r.get("card_sha256") == _sha(OUTD / "CARD.md")', "card = True")], a_real_reg),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_chk(tmp_path, monkeypatch, c):
    c(C0, monkeypatch, tmp_path)


def test_control_copy_clean(tmp_path, monkeypatch):
    C = H.mutant(tmp_path, "wtw_chk", [], "ctl")
    for c in HONEST:
        (tmp_path / c.__name__).mkdir()
        with monkeypatch.context() as mp:
            c(C, mp, tmp_path / c.__name__)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    C = H.mutant(tmp_path, "wtw_chk", pairs)
    with pytest.raises(CAUGHT):
        check(C, monkeypatch, tmp_path)


def _blind(tmp_path, mp, name):
    W = H.mutant(tmp_path, "wtw_walk", [K249])
    C = H.mutant(tmp_path, "wtw_chk", [])
    mp.setattr(C, "BW", W)
    mp.setattr(C.TS, "BW", W)
    C._C.clear()
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return getattr(C, name)()


@pytest.mark.xfail(strict=True, reason="ДЕФЕКТ-СЛЕПОЕ МЕСТО: `wtw_chk.k_window` сверяет окно с `BW.K_SHORT` (само-согласованно): при K_SHORT = 249 `--pre window` зелёный; литерал 250 нигде не проверяется "
                   "(защита — только FREEZE sha). Ждём: k_window сообщает о K_SHORT ≠ 250.")
def test_k_window_blind_to_k_short_249(tmp_path, monkeypatch):
    assert _blind(tmp_path, monkeypatch, "k_window") != [], "k_window не заметил K_SHORT = 249"


@pytest.mark.xfail(strict=True, reason="ДЕФЕКТ-СЛЕПОЕ МЕСТО: `wtw_chk.k_pit` берёт границу окна из `BW.K_SHORT` (P[-K], P[-K-1]); при K_SHORT = 249 ожидания (True, True)/(False, True) выполняются. "
                   "Ждём: k_pit сообщает о длине окна ≠ 250.")
def test_k_pit_blind_to_k_short_249(tmp_path, monkeypatch):
    assert _blind(tmp_path, monkeypatch, "k_pit") != [], "k_pit не заметил K_SHORT = 249"


def _cli(path, *args):
    return subprocess.run([sys.executable, "-W", "ignore", str(path)] + list(args), capture_output=True, text=True, cwd=H.ROOT, env=dict(os.environ, PYTHONPATH=str(H.ROOT)), timeout=300)


def test_cli_main_guard_honest_and_mutant(tmp_path):
    r = _cli(H.S18 / "wtw_chk.py", "--bogus")
    assert r.returncode == 2 and "W15-TW" in r.stdout, "chk: честный CLI"
    C = H.mutant(tmp_path, "wtw_chk", [('if __name__ == "__main__":', "if False:")])
    assert _cli(C.__file_copy__, "--bogus").returncode == 0, "мутант без __main__ молча выходит с rc 0 (стенд; № 187)"


def test_guard_detects_change(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("1")
    a = H.guard_snapshot([f, tmp_path / "нет"])
    f.write_text("2")
    assert a != H.guard_snapshot([f, tmp_path / "нет"]), "сторож слеп к изменению файла"
    (tmp_path / "нет").mkdir()
    assert H.guard_snapshot([f, tmp_path / "нет"]) != a, "сторож слеп к появлению каталога"
