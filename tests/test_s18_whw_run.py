"""W15-HW: `run` (реестр до прогона, повторная запись отказана — № 164, 174), `--check` только читает (№ 123), CLI с `__main__` (№ 187), REG.json. Мутанты HW-R* — копии в tmp.
Выходы подменяются на tmp (`S.OUT`), боевой склад — на несуществующий путь (`S.WD.STORE`): реальные цели при прогоне мутанта не читаются.
Реестр в тесте — реальная функция `w1_reg.require` на временном файле испытаний без строк HW (не зависит от боевой регистрации координатора)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import types

import s18_whw_helpers as H

from models_v2.s18 import w1_reg as REG

CKPT_FILES = (REG.CKPT, REG.TRIALS)


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _msg(f, *a) -> str:
    try:
        f(*a)
    except SystemExit as e:
        return str(e)
    return ""


def _tree(d):
    """sha всех файлов каталога (рекурсивно): сторож сверяет неизменность, а не отсутствие (№ 204 г)."""
    return {str(p): _sha(p) for p in sorted(d.rglob("*")) if p.is_file()} if d.exists() else {}


SNAP = ({str(p): _sha(p) for p in CKPT_FILES}, _tree(H.SW.OUT))          # до тестов (при сборе)


def sandbox(S, tmp):
    tmp.mkdir(parents=True, exist_ok=True)
    S.OUT = tmp / "out"
    S.WD = types.SimpleNamespace(**{**vars(H.WD), "STORE": tmp / "нет_склада" / "x.parquet"})
    tr = tmp / "trials_bez_HW.csv"
    tr.write_text("id\nW15-DRUGOJ\n", encoding="utf-8")
    S.REG = types.SimpleNamespace(require=lambda team, cfg: REG.require(team, cfg, trials=tr))      # реальный сторож на пустом реестре
    return S


def a_run_registry(S, tmp):
    sandbox(S, tmp)
    m = _msg(S.run, "hw1")
    assert "реестр" in m, m                                  # без регистрации — отказ именно по реестру, до чтения данных
    assert not S.OUT.exists()
    assert H.caught(S.run, "hw9")                            # неизвестный вариант
    assert not S.OUT.exists()


def a_run_overwrite(S, tmp):
    sandbox(S, tmp)
    S.REG = types.SimpleNamespace(require=lambda team, cfg: None)       # реестр «пройден» — проверяем только повторную запись
    S.OUT.mkdir(parents=True)
    (S.OUT / "W15-HW1.parquet").write_bytes(b"x")
    m = _msg(S.run, "hw1")
    assert "повторная запись" in m, m
    assert (S.OUT / "W15-HW1.parquet").read_bytes() == b"x"


def a_check_readonly(S, tmp):
    sandbox(S, tmp)
    before = {str(p): _sha(p) for p in CKPT_FILES}
    bad = S.check()
    assert not bad
    assert not S.OUT.exists() or not any(S.OUT.iterdir()), "check() записал файл"          # `--check` не пишет
    assert {str(p): _sha(p) for p in CKPT_FILES} == before


def a_check_flags(S, tmp):
    sandbox(S, tmp)
    S.prop_bad = lambda parts: ["подложенное нарушение"]
    assert S.check(), "check() не видит нарушение свойства уровня (слеп)"


def a_check_sums(S, tmp):
    sandbox(S, tmp)
    S.sum_bad = lambda df: ["подложенная сумма"]
    assert S.check(), "check() не видит нарушение Fl + Fs = F (слеп)"


REQ = 'REG.require("HW", spec(var)["id"])'
CHK = "    bad = []\n    saved = {v: OUT"
MUTS = {
    "HW-R1_run_bez_reestra": ([(REQ, "pass")], (a_run_registry,)),
    "HW-R2_run_perezapisyvaet": ([("    if f.exists():", "    if False:")], (a_run_overwrite,)),
    "HW-R3_check_pishet_fajl": ([(CHK, '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "x.txt").write_text("1")\n' + CHK)], (a_check_readonly,)),
    "HW-R4_check_bez_svojstva_urovnya": ([("                b = prop_bad(parts) + sum_bad(df)", "                b = sum_bad(df)")], (a_check_flags,)),
    "HW-R5_check_bez_summy_chastej": ([("                b = prop_bad(parts) + sum_bad(df)", "                b = prop_bad(parts)")], (a_check_sums,)),
}
CHECKS = (a_run_registry, a_run_overwrite, a_check_readonly, a_check_flags, a_check_sums)


def test_control_copy_is_clean(tmp_path):
    for i, c in enumerate(CHECKS):
        S = H.walk_copy(tmp_path, [(REQ, REQ)], tag="ctl%d" % i)          # неизменённая копия проходит те же проверки
        c(S, tmp_path / ("t%d" % i))


def test_mutants_are_caught(tmp_path):
    missed = []
    for k, (mid, (pairs, checks)) in enumerate(sorted(MUTS.items())):
        S = H.walk_copy(tmp_path, pairs, tag="mm%d" % k)
        if not any(H.caught(c, S, tmp_path / ("mt%d_%d" % (k, j))) for j, c in enumerate(checks)):
            missed.append(mid)
    assert not missed, missed


def test_snapshot_files_untouched_by_real_check():
    assert _tree(H.SW.OUT) == SNAP[1], "боевой каталог выходов изменён тестами"          # неизменность относительно снимка до тестов
    assert {str(p): _sha(p) for p in CKPT_FILES} == SNAP[0], "CHECKPOINT/ALL_TRIALS изменены тестами"


def test_guard_catches_write_into_battle_dir(tmp_path):
    fake = tmp_path / "out"
    fake.mkdir()
    snap = _tree(fake)
    (fake / "x.txt").write_text("1")
    assert _tree(fake) != snap                                # проверка, которая пишет в боевой каталог, краснит сторож


# --- CLI (№ 187): модуль с командной строкой обязан иметь `if __name__ == "__main__"`; без аргументов — справка и rc 2 ---
GUARD = '\nif __name__ == "__main__":\n    sys.exit(main(sys.argv[1:]))\n'


def _cli(tmp, name, drop: bool):
    src = (H.MOD / (name + ".py")).read_text(encoding="utf-8")
    assert GUARD in src
    f = tmp / (name + ("_nm" if drop else "_ok") + ".py")
    f.write_text(src.replace(GUARD, "\n") if drop else src, encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(H.ROOT), OMP_NUM_THREADS="1")
    return subprocess.run([sys.executable, "-W", "ignore", str(f)], cwd=str(tmp), env=env, capture_output=True, text=True, timeout=300)


def test_cli_has_main_and_prints_help(tmp_path):
    for name in ("whw_data", "whw_walk", "whw_chk"):
        r = _cli(tmp_path, name, False)
        assert r.returncode == 2 and "Запуск" in r.stdout, (name, r.returncode, r.stdout[-200:], r.stderr[-300:])


def test_mutant_cli_without_main_is_caught(tmp_path):
    for name in ("whw_data", "whw_walk", "whw_chk"):
        r = _cli(tmp_path, name, True)
        assert not (r.returncode == 2 and "Запуск" in r.stdout), name          # мутант без `__main__` молча даёт rc 0 — тест различает


def test_modules_without_cli_have_no_main():
    for name in ("whw_model", "whw_syn", "whw_adm"):
        assert "__main__" not in (H.MOD / (name + ".py")).read_text(encoding="utf-8"), name


# --- REG.json ---
def test_reg_json_roles_and_card_sha():
    d = H.ROOT / "docs/otchety/harj_struct/W15/HW"
    m = json.loads((d / "REG.json").read_text(encoding="utf-8"))
    assert m["team"] == "HW" and m["card_sha256"] == _sha(d / "CARD.md")
    assert {r["id"]: r["role"] for r in m["rows"]} == {"W15-HW1": "main", "W15-HWd": "abl", "W15-HWp": "ctrl"}
    assert {r["id"]: r.get("kind") for r in m["rows"] if r["role"] != "main"} == {"W15-HWd": "retrain", "W15-HWp": "retrain"}
    assert [r["id"] for r in m["rows"]] == [v["id"] for v in H.SW.VARS.values()]
    assert H.CK.ROLES == {r["id"]: r["role"] for r in m["rows"]}


def test_files_fix_cover_modules_and_docs():
    assert set(H.CK.FILES_FIX) >= {"models_v2/s18/whw_%s.py" % m for m in ("data", "model", "walk", "syn", "chk", "adm")}
    assert all((H.ROOT / f).exists() for f in H.CK.FILES_FIX)
