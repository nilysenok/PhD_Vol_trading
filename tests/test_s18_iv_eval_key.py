"""S-IV-EVAL, тестировщик: ключ `S.IV.eval` раньше таблиц с p (№ 30), слияние ключей, подменённое число в CSV ловится `--check`, `--check` только читает (IV-M9, № 123), первая строка — пометка (разд. 7.4).
Синтетический мир (tests/iv_eval_world.py) в tmp; боевые таблицы, CHECKPOINT и IV/ не читаются и не пишутся."""
import hashlib
import json
import os
import pathlib
import time

import pytest

import iv_eval_world as W
from models_v2.s18 import iv_eval as IE
from models_v2.s18 import iv_eval_cfg as C


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("iv_key")
    cp, ivd = W.build(tmp, mp)
    k = json.loads(cp.read_text(encoding="utf-8"))
    k["S.IV.registered"]["registered_at"] = "13.11.2026 03:00:00"
    cp.write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    rep = tmp / "REP"
    rep.mkdir()
    mp.setattr(IE, "ROOT", tmp)
    mp.setattr(IE, "EXTRA", ())
    yield dict(cp=cp, ivd=ivd, rep=rep, tmp=tmp)
    mp.undo()


def snap(tmp):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp.rglob("*")) if p.is_file()}


def recorded_write(env, fn, monkeypatch):
    """Вызывает fn; при каждой записи таблицы S_IV_*.csv фиксирует, есть ли уже ключ S.IV.eval в CHECKPOINT."""
    seen, orig = [], pathlib.Path.write_text

    def wt(self, *a, **k):
        if self.name.startswith("S_IV_") and self.suffix == ".csv":
            seen.append((self.name, C.KEY in json.loads(env["cp"].read_text(encoding="utf-8"))))
        return orig(self, *a, **k)
    monkeypatch.setattr(pathlib.Path, "write_text", wt)
    fn()
    return seen


def test_write_puts_key_before_every_table_and_merge_keeps_other_keys(env, monkeypatch):     # № 30
    before = json.loads(env["cp"].read_text(encoding="utf-8"))
    seen = recorded_write(env, lambda: IE.write(env["rep"], env["cp"], env["ivd"]), monkeypatch)
    monkeypatch.undo()
    assert [n for n, _ in seen] == list(IE.OUTS) and all(ok for _, ok in seen)
    after = json.loads(env["cp"].read_text(encoding="utf-8"))
    assert {k: v for k, v in after.items() if k != C.KEY} == before and (after[C.KEY]["n_holm"], after[C.KEY]["n_holm_wide"]) == (873, 3451)
    assert set(after[C.KEY]["outputs"]) == set(IE.OUTS) and after[C.KEY]["decision"].startswith("IV-DEC-")


def test_mut_tables_before_key_is_caught(env, monkeypatch):     # № 30: мутант пишет таблицы раньше ключа
    inp = IE.load_inputs(env["cp"], env["ivd"])
    t = IE.compute(inp)
    tx = IE.texts(t, inp["tp"])

    def bad_write():
        for k, v in tx.items():
            (env["rep"] / k).write_text(v, encoding="utf-8")
        IE.merge_checkpoint(env["cp"], t, tx, inp, ivdir=env["ivd"])
    k0 = json.loads(env["cp"].read_text(encoding="utf-8"))
    k1 = {a: b for a, b in k0.items() if a != C.KEY}
    env["cp"].write_text(json.dumps(k1, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    seen = recorded_write(env, bad_write, monkeypatch)
    monkeypatch.undo()
    assert not all(ok for _, ok in seen)
    IE.write(env["rep"], env["cp"], env["ivd"])     # восстановить честное состояние для остальных тестов


def test_honest_check_is_clean_and_read_only(env):     # IV-M9
    before = snap(env["tmp"])
    assert IE.check(env["rep"], env["cp"], env["ivd"]) == []
    assert snap(env["tmp"]) == before


def test_first_line_of_every_table_is_the_mark_and_no_equivalent_word(env):     # разд. 7.4
    for n in IE.OUTS:
        txt = (env["rep"] / n).read_text(encoding="utf-8")
        assert txt.startswith("# " + IE.MARK + "\n") and "эквивалентно" not in txt


@pytest.mark.parametrize("name,col", [("S_IV_TABLE.csv", "qlike"), ("S_IV_STATS.csv", "p_holm_N")])
def test_substituted_number_in_csv_is_caught_by_check(env, name, col):
    p = env["rep"] / name
    orig = p.read_text(encoding="utf-8")
    lines = orig.splitlines(True)
    hdr = next(i for i, ln in enumerate(lines) if not ln.startswith("#"))
    ci = lines[hdr].rstrip("\n").split(",").index(col)
    for i in range(hdr + 1, len(lines)):
        cells = lines[i].rstrip("\n").split(",")
        try:
            float(cells[ci])
        except (ValueError, IndexError):
            continue
        cells[ci] = repr(float(cells[ci]) + 1e-3)
        lines[i] = ",".join(cells) + "\n"
        break
    else:
        pytest.fail("в %s нет числа в колонке %s" % (name, col))
    p.write_text("".join(lines), encoding="utf-8")
    try:
        assert IE.check(env["rep"], env["cp"], env["ivd"]) != []
    finally:
        p.write_text(orig, encoding="utf-8")
    assert IE.check(env["rep"], env["cp"], env["ivd"]) == []


def test_check_catches_table_older_than_key_and_missing_key(env):     # порядок: ключ раньше таблиц
    p = env["rep"] / "S_IV_SPA.csv"
    k = json.loads(env["cp"].read_text(encoding="utf-8"))
    t0 = time.time() - 3600
    os.utime(p, (t0, t0))
    try:
        assert IE.check(env["rep"], env["cp"], env["ivd"]) != []
    finally:
        now = time.time()
        os.utime(p, (now, now))
    k.pop(C.KEY)
    env["cp"].write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    try:
        assert IE.check(env["rep"], env["cp"], env["ivd"]) != []
    finally:
        IE.write(env["rep"], env["cp"], env["ivd"])     # вернуть честное состояние


def readonly_problems(check_fn, env) -> list:
    before = snap(env["tmp"])
    check_fn()
    return ["check изменил файлы: %s" % sorted(set(snap(env["tmp"]).items()) ^ set(before.items()))] * (snap(env["tmp"]) != before)


def test_readonly_detector_is_clean_on_real_check_and_catches_writers(env):     # IV-M9, № 123
    assert readonly_problems(lambda: IE.check(env["rep"], env["cp"], env["ivd"]), env) == []
    saved = {p: p.read_bytes() for p in (env["rep"] / "S_IV_MCS.csv", env["cp"])}
    writers = {
        "новый файл": lambda: (env["tmp"] / "check.log").write_text("ok", encoding="utf-8"),
        "перезапись таблицы": lambda: (env["rep"] / "S_IV_MCS.csv").write_text(saved[env["rep"] / "S_IV_MCS.csv"].decode("utf-8") + "\n", encoding="utf-8"),
        "перезапись CHECKPOINT": lambda: env["cp"].write_text(saved[env["cp"]].decode("utf-8") + " ", encoding="utf-8"),
    }
    try:
        for name, w in writers.items():
            assert readonly_problems(w, env) != [], name
            for p, b in saved.items():
                p.write_bytes(b)
            (env["tmp"] / "check.log").unlink(missing_ok=True)
    finally:
        for p, b in saved.items():
            p.write_bytes(b)
