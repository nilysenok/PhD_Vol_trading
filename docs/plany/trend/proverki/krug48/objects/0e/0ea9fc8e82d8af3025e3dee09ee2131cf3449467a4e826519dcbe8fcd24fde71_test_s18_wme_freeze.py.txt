"""W12-ME, `wme_chk --freeze` и сверка с эталоном в `admit` (класс № 192): нет `FREEZE.json` — отказ до замка; расхождение sha одного файла `FILES_FIX` или одного модуля замыкания — отказ до замка
(каждый файл отдельно, без слияния словарей); совпадение — к замку; повторный `--freeze` и `--freeze` при `ADMIT.*` — отказ.
Всё во временном каталоге: подменены `ADMIT`, `LOCK`, `FREEZE` модуля, тяжёлый расчёт (`snapshot`, `syn`, проверки) — заглушки; боевые `W12/ME/FREEZE.json` и `ADMIT.*` не создаются и не читаются.
Расхождение — подмена `_sha` для одного пути или правка копии эталона. Мутанты — копии `wme_chk` (scratchpad `w12/me/mut_code/`). Seeds не используются."""
import importlib.util
import json
from pathlib import Path

import pytest

_s = importlib.util.spec_from_file_location("wme_h_freeze", Path(__file__).with_name("test_s18_wme_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
from models_v2.s18 import wme_chk as CK  # noqa: E402

CARD = "docs/otchety/harj_struct/W12/ME/CARD.md"      # только FILES_FIX
CM = "models_v2/s18/cm_model.py"                       # только замыкание
SHARED = "models_v2/s18/wme_walk.py"                   # и там и там


class Boom(Exception):
    pass


def _paths(C, d, monkeypatch):
    d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(C, "ADMIT", d / "ADMIT.json")
    monkeypatch.setattr(C, "LOCK", d / "ADMIT.lock")
    monkeypatch.setattr(C, "FREEZE", d / "FREEZE.json")
    monkeypatch.setattr(C, "snapshot", lambda *a, **k: {"x": "1"})
    monkeypatch.setattr(C, "syn", lambda cfg: ([], {}))
    return C.ADMIT, C.LOCK, C.FREEZE


def _diverge(C, rel, monkeypatch, orig):
    """`_sha` одного пути (и в `files`, и в `closure`) возвращает другое значение."""
    monkeypatch.setattr(C, "_sha", lambda p: "f" * 64 if str(p).endswith(rel) else orig(p))


def _refused(C, out, lock, called):
    try:
        C.admit(C.CFG["lock"], out, lock, pre=lambda: called.append(1) or {})
    except SystemExit as e:
        return str(e)
    raise AssertionError("допуск не отказан (расчёт начат: %s)" % bool(called))


def _no_files(d):
    return sorted(p.name for p in d.iterdir() if p.name.startswith("ADMIT"))


def chk_gate(C, tmp_path, monkeypatch):
    """Все свойства сверки с эталоном одним прогоном (честный модуль проходит, мутант — AssertionError)."""
    orig = C._sha
    # (а) нет FREEZE.json
    out, lock, fr = _paths(C, tmp_path / "a", monkeypatch)
    called = []
    msg = _refused(C, out, lock, called)
    assert "FREEZE" in msg and not called and _no_files(tmp_path / "a") == [] and not fr.exists(), "нет эталона: не отказано до замка"
    # эталон при совпадении sha (пишет честный модуль)
    out, lock, fr = _paths(C, tmp_path / "b", monkeypatch)
    CK.freeze(fr)
    good = fr.read_bytes()
    # (г) совпадение — к замку
    order = []
    rc = C.admit(C.CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {})
    assert rc == 0 and order == [True] and lock.exists() and out.exists() and fr.read_bytes() == good, "совпадение не проходит к замку"
    # (б) расхождение одного файла FILES_FIX; (в) одного модуля замыкания (только в замыкании)
    for k, (rel, part) in enumerate(((CARD, "files"), (CM, "closure"))):
        out, lock, fr = _paths(C, tmp_path / ("m%d" % k), monkeypatch)
        fr.write_bytes(good)
        _diverge(C, rel, monkeypatch, orig)
        called = []
        msg = _refused(C, out, lock, called)
        assert "(1: %s: %s sha изменён)" % (part, rel) in msg, "расхождение %s не названо ровно одним: %s" % (rel, msg)
        assert not called and _no_files(tmp_path / ("m%d" % k)) == [] and fr.read_bytes() == good, "расхождение %s: замок создан или записано" % rel
        monkeypatch.setattr(C, "_sha", orig)
    # (в2) модуль в обоих списках: эталон-замыкание расходится при равных `files` — слияние словарей это прячет (№ 192)
    out, lock, fr = _paths(C, tmp_path / "s", monkeypatch)
    rec = json.loads(good)
    rec["sha256"]["closure"][SHARED] = "0" * 64
    fr.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    called = []
    msg = _refused(C, out, lock, called)
    assert "closure: %s sha изменён" % SHARED in msg and not called and _no_files(tmp_path / "s") == [], "расхождение замыкания при общем ключе пропущено"
    # (б2) эталон: одна запись files убрана (формат) — отказ
    out, lock, fr = _paths(C, tmp_path / "f", monkeypatch)
    rec = json.loads(good)
    del rec["sha256"]["files"][CARD]
    fr.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    _refused(C, out, lock, [])
    assert _no_files(tmp_path / "f") == []


def test_gate_honest(tmp_path, monkeypatch):
    chk_gate(CK, tmp_path, monkeypatch)


_GATE = ("    moved = freeze_diff(out.with_name(FREEZE.name)) if out == ADMIT else []\n"
         "    if moved:\n"
         "        raise SystemExit(\"sha кода/файлов ≠ эталону FREEZE.json (%d: %s) — допуск отказан до замка, ничего не записано\" % (len(moved), \"; \".join(moved[:10])))\n")
_LOCKED = "    print(\"замок %s записан до расчёта\" % lock.name)\n"
_LOOP = "    for part in (\"files\", \"closure\"):\n        old, new = fr[\"sha256\"][part], cur[part]\n"
_NOFILE = "        return [\"нет %s (эталон пишет `--freeze` при фиксации)\" % path.name]\n"
_VAL = "bad += [\"%s: %s %s\" % (part, k, \"нет в текущем дереве\" if k not in new else \"sha изменён\") for k in old if new.get(k) != old[k]]"


@pytest.mark.parametrize("tag,pairs", [
    ("frz_merged_dicts", [(_LOOP, "    for part in (\"merged\",):\n        old, new = {**fr[\"sha256\"][\"closure\"], **fr[\"sha256\"][\"files\"]}, {**cur[\"closure\"], **cur[\"files\"]}\n")]),
    ("frz_check_after_lock", [(_GATE, ""), (_LOCKED, _LOCKED + _GATE)]),
    ("frz_missing_skipped", [(_NOFILE, "        return []\n")]),
    ("frz_keys_only", [(_VAL, "bad += [\"%s: %s нет в текущем дереве\" % (part, k) for k in old if k not in new]")]),
])
def test_gate_mutants_are_caught(tag, pairs, tmp_path, monkeypatch):
    C = H.mutant_multi("wme_chk", pairs, tag)
    with pytest.raises(AssertionError):
        chk_gate(C, tmp_path, monkeypatch)


# ---------- --freeze: повтор и ADMIT.* ----------

def _must_refuse(C, path, what):
    try:
        C.freeze(path)
    except SystemExit:
        return
    raise AssertionError(what)


def chk_freeze_once(C, tmp_path, monkeypatch):
    out, lock, fr = _paths(C, tmp_path / "w", monkeypatch)
    assert C.freeze(fr) == 0 and fr.exists()
    rec = json.loads(fr.read_text(encoding="utf-8"))
    assert rec["v"] == "wme-freeze-1" and set(rec["sha256"]) == {"files", "closure"} and list(rec["sha256"]["files"]) == C.FILES_FIX and "models_v2/s18/cm_model.py" in rec["sha256"]["closure"]
    assert all(len(v) == 64 for v in rec["sha256"]["files"].values()), "sha файла фиксации не посчитан"
    before = fr.read_bytes()
    # (д) повторный --freeze
    _must_refuse(C, fr, "повторный --freeze не отказан")
    assert fr.read_bytes() == before, "повторный --freeze изменил эталон"
    # (е) --freeze при существующих ADMIT.json / ADMIT.lock
    for name in ("ADMIT.json", "ADMIT.lock"):
        d = tmp_path / ("e_" + name)
        out, lock, fr2 = _paths(C, d, monkeypatch)
        (d / name).write_text("x")
        _must_refuse(C, fr2, "--freeze при существующем %s не отказан" % name)
        assert not fr2.exists(), "эталон записан при существующем %s" % name


def test_freeze_honest(tmp_path, monkeypatch):
    chk_freeze_once(CK, tmp_path, monkeypatch)


_COND = "    if path.exists() or (path.parent / ADMIT.name).exists() or (path.parent / LOCK.name).exists():\n"


@pytest.mark.parametrize("tag,new", [
    ("frz_repeat_allowed", "    if (path.parent / ADMIT.name).exists() or (path.parent / LOCK.name).exists():\n"),
    ("frz_ignores_admit_json", "    if path.exists() or (path.parent / LOCK.name).exists():\n"),
    ("frz_ignores_admit_lock", "    if path.exists() or (path.parent / ADMIT.name).exists():\n"),
])
def test_freeze_mutants_are_caught(tag, new, tmp_path, monkeypatch):
    C = H.mutant("wme_chk", _COND, new, tag)
    with pytest.raises((AssertionError, FileExistsError)):
        chk_freeze_once(C, tmp_path, monkeypatch)


def test_freeze_cli_flag_calls_freeze_and_battle_paths_untouched(monkeypatch):
    got = []
    monkeypatch.setattr(CK, "freeze", lambda *a: got.append(a) or 0)
    assert CK.main(["--freeze"]) == 0 and got == [()]
    assert CK.FREEZE.name == "FREEZE.json" and CK.FREEZE.parent == CK.OUTD
