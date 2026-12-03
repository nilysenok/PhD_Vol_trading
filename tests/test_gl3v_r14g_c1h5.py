"""Л11 (143): строка `UPR11.HJ5.C1` h5 в таблице HAR-J отчёта R14 и стык `harj._fp` — `sloz` (класс № 172/189).

Оракул — собственное чтение `FIX_h5.json` и `UPR11/decisions_HJ5.json` (не через `otd/harj.py`). Подмены — monkeypatch или копия Src;
боевые файлы и реестр тест не пишет (№ 222 г, № 43/52/224 в). Тест в сеть не ходит.
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import harj, otchet, sloz  # noqa: E402
from models_v2.gl3v.otd.src import P, OtdError, Src  # noqa: E402

G = ROOT / P
C1, S1 = "UPR11.HJ5.C1", "UPR11.HJ5.S1"
ROLE_C1 = "минимальная, коэффициенты фиксированы"
BASE = "24e99fa41"


@pytest.fixture(scope="module", autouse=True)
def _live():
    if not (G / "UPR11/decisions_HJ5.json").is_file() or not (G / "FIX/FIX_h5.json").is_file():
        pytest.skip("выпуск R14 не заморожен")


def _j(rel: str):
    return json.loads((G / rel).read_text(encoding="utf-8"))


def _f4(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def _oracle() -> dict:
    ver = {v["series_id"]: v for v in _j("FIX/FIX_h5.json")["versions"]}
    cx = {s["id"]: s["cx"] for s in _j("UPR11/decisions_HJ5.json")["steps"]}
    rec = [v["series_id"] for v in ver.values() if v["model"] == "HAR-J" and v["role"] == "simple" and v["recommended"]]
    return {"ver": ver, "cx": cx, "rec": rec}


def _rows(src: Src | None = None) -> list:
    return harj.build(src or Src(ROOT)).sections[0].rows  # раздел «версии»; индексы: 0 версия, 1 h, 2 фаза, 3 роль, 5 признаков, 6 параметров, 7 dev, 8 full


def problems(rows: list, o: dict) -> list:
    """Нарушения (143) в строках таблицы HAR-J; пусто — честная таблица."""
    out = []
    c1 = [r for r in rows if r[0] == C1]
    if len(c1) != 1:
        out.append(f"строк C1: {len(c1)}, нужна одна")
    out += [f"C1 на h={r[1]}" for r in c1 if r[1] != "5"]
    for r in c1:
        v, cx = o["ver"][C1], o["cx"][C1]
        if r[3] != ROLE_C1 or "рекомендованная" in r[3]:
            out.append(f"роль C1: {r[3]!r}")
        if "не заменяет рекомендованную" not in r[2]:
            out.append("нет пометки «не заменяет рекомендованную»")
        if (r[7], r[8]) != (_f4(v["numbers"]["m17_dev"]), _f4(v["m17_full_cal"])):
            out.append(f"числа C1 {r[7]}/{r[8]} не равны манифесту")
        if r[5] != str(cx["slopes"] + cx["sig"]) or r[6] != str(cx["params"]) or cx["params"] != int(v["n_inputs"]):
            out.append(f"признаки/параметры C1 {r[5]}/{r[6]}")
    rec = [r[0] for r in rows if r[1] == "5" and r[3] == "простая и рекомендованная" and r[2].startswith("после исправления (текущий FIX")]  # строки архива до исправления — не текущие
    if rec != o["rec"]:
        out.append(f"рекомендованная на h5: {rec}, в манифесте {o['rec']}")
    return out


def test_oracle_sanity():
    o = _oracle()
    assert o["rec"] == [S1]  # рекомендованная на h5 — версия роли simple манифеста
    assert o["ver"][C1]["role"].startswith("extra:") and o["ver"][C1]["recommended"] is False
    assert (o["ver"][C1]["m17_full_cal"], o["cx"][C1]["params"]) == (pytest.approx(0.68900992648), 3)


def test_c1_row_once_with_manifest_numbers():
    rows, o = _rows(), _oracle()
    assert problems(rows, o) == []
    r = next(r for r in rows if r[0] == C1)
    assert (r[7], r[8], r[5], r[6]) == ("0,3847", "0,6890", "2", "3")  # числа из задания (143)


def test_other_rows_and_targets_unchanged_against_base():
    git = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE}:{P}OTD/OTD_HARJ.csv"], capture_output=True)
    if git.returncode != 0:
        pytest.skip(f"нет коммита {BASE}")
    old = list(csv.reader(io.StringIO(git.stdout.decode("utf-8"))))
    new = list(csv.reader(io.StringIO((G / "OTD/OTD_HARJ.csv").read_text(encoding="utf-8"))))
    assert [r for r in new if r[1] != C1] == old
    assert len(new) == len(old) + 1


def test_sloz_row_c1_same_definition_not_recommended():
    src, o = Src(ROOT), _oracle()
    sec = sloz.build(src, harj.release(src))
    r = [x for x in sec.rows if x[0] == "HAR-J" and x[2] == C1]
    assert len(r) == 1 and r[0][1] == "5"
    hr = next(x for x in _rows() if x[0] == C1)
    assert (r[0][6], r[0][7]) == (hr[5], hr[6]) == (str(o["cx"][C1]["slopes"] + o["cx"][C1]["sig"]), str(o["cx"][C1]["params"]))
    assert r[0][13] == "нет"  # не рекомендована
    assert [x[2] for x in sec.rows if x[0] == "HAR-J" and x[1] == "5" and x[13].startswith("да")] == [S1]


# ---------------- мутанты (2): строки таблицы ----------------
def _mut(kind: str, rows: list) -> list:
    rows = [list(r) for r in rows]
    i = next(k for k, r in enumerate(rows) if r[0] == C1)
    s = next(r for r in rows if r[0] == S1)
    if kind == "lost":
        del rows[i]
    elif kind == "recommended":
        rows[i][3] = "простая и рекомендованная"
    elif kind == "s1_numbers":
        rows[i][7], rows[i][8] = s[7], s[8]
    elif kind == "on_h1":
        rows[i][1] = "1"
    elif kind == "on_h22":
        rows.append(list(rows[i][:1]) + ["22"] + list(rows[i][2:]))
    elif kind == "no_note":
        rows[i][2] = "после исправления (текущий FIX)"
    return rows


@pytest.mark.parametrize("kind", ["lost", "recommended", "s1_numbers", "on_h1", "on_h22", "no_note"])
def test_row_mutants_caught(kind):
    o = _oracle()
    base = _rows()
    assert problems(base, o) == []
    assert problems(_mut(kind, base), o), f"мутант {kind} не пойман"


# ---------------- мутанты на уровне манифеста: реальный путь build ----------------
class _MutSrc(Src):
    def __init__(self, fn):
        super().__init__(ROOT)
        self.fn = fn

    def json(self, rel):
        return self.fn(rel, super().json(rel))


def _caught(fn) -> bool:
    try:
        rows = _rows(_MutSrc(fn))
    except OtdError:
        return True  # сборка отказала — тоже поимка
    return bool(problems(rows, _oracle()))


def _edit(h: int, f):
    def fn(rel, d):
        if rel == P + f"FIX/FIX_h{h}.json":
            f(d)
        return d
    return fn


def _c1(d):
    return next(v for v in d["versions"] if v["series_id"] == C1)


def test_source_mutants_caught():
    s1 = lambda d: next(v for v in d["versions"] if v["series_id"] == S1)  # noqa: E731
    assert not _caught(lambda rel, d: d)  # честный источник проходит
    assert _caught(_edit(5, lambda d: d["versions"].remove(_c1(d))))
    assert _caught(_edit(5, lambda d: _c1(d).update(role="simple", recommended=True)))

    def swap(d):
        _c1(d)["m17_full_cal"] = s1(d)["m17_full_cal"]
    assert _caught(_edit(5, swap))

    def to_h1(h):
        def f(d):
            d["versions"].append(dict(_oracle()["ver"][C1]))
        return _edit(h, f)
    assert _caught(to_h1(1)) and _caught(to_h1(22))


# ---------------- (3) стык harj._fp — sloz ----------------
class _Proxy:
    """Модуль harj, у которого `decisions` отдаёт прежний короткий кортеж (мутант «sloz передаёт короткий кортеж»)."""

    def __getattr__(self, name):
        return getattr(harj, name)

    @staticmethod
    def decisions(src):
        return harj.decisions(src)[:6]


def _compositions(monkeypatch, sloz_harj=None) -> dict:
    seen: dict = {"harj": [], "sloz": []}
    orig = harj._fp

    def spy(sid, h, v2, dec, n_inputs=None):
        who = sys._getframe(1).f_globals["__name__"].rsplit(".", 1)[-1]
        seen[who].append((len(dec), tuple(callable(x) for x in dec)))
        return orig(sid, h, v2, dec, n_inputs)

    monkeypatch.setattr(harj, "_fp", spy)
    if sloz_harj is not None:
        monkeypatch.setattr(sloz, "harj", sloz_harj)
    src = Src(ROOT)
    harj.build(src)
    try:
        sloz.build(src, harj.release(src))
    except IndexError:
        pass  # короткий кортеж: падение — следствие, поимка — по составу
    return seen


def test_both_callers_get_same_dec_composition(monkeypatch):
    seen = _compositions(monkeypatch)
    assert seen["harj"] and seen["sloz"]
    assert set(seen["harj"]) == set(seen["sloz"]) == {(7, tuple(callable(x) for x in harj.decisions(Src(ROOT))))}
    assert len(harj.decisions(Src(ROOT))) == 7


def test_short_tuple_mutant_caught_by_composition_not_only_crash(monkeypatch):
    seen = _compositions(monkeypatch, _Proxy())
    assert seen["sloz"], "sloz не вызвал _fp"
    assert set(seen["harj"]) != set(seen["sloz"])  # состав разошёлся — тест ловит мутант до падения


def test_short_tuple_mutant_breaks_otchet_check(monkeypatch):
    monkeypatch.setattr(sloz, "harj", _Proxy())
    try:
        rc = otchet.cmd_check()
    except IndexError:
        rc = 1
    assert rc != 0


# ---------------- (4) боевое дерево ----------------
def test_otchet_check_live_tree_rc0(capsys):
    assert otchet.cmd_check() == 0
    assert "сверка ок" in capsys.readouterr().out


def test_modules_use_single_dec_source():
    """Одно место строит состав `dec`: `sloz` не собирает кортеж сам."""
    text = (ROOT / "models_v2/gl3v/otd/sloz.py").read_text(encoding="utf-8")
    assert "harj.decisions(src)" in text
    assert "upr8_steps" not in text and "upr11_steps" not in text and "S5_DEC" not in text
    assert types.ModuleType  # (не пусто для линтера)


# ---------------- (5) статус цели HAR-J по h: HEAD равен базе, h5 выводится из рекомендованной версии ----------------
STATUS_FILES = ["OTCHET_R14.md", "OTD/OTD_T1.md", "SVOD/SVOD.md", "SVOD/STATUSY.csv"]
_PHRASE = r"горизонт завершён, цель (?:не )?достигнута|таргет достигнут|результат получен"


def _status_map(text: str, csv_mode: bool) -> dict:
    """{(модель, h): [фразы статуса]} по строкам HAR-J / HAR-J (простая) в таблицах."""
    import re
    out: dict = {}
    if csv_mode:
        for r in csv.reader(io.StringIO(text)):
            if r and r[0] == "HAR-J" and r[1] in ("1", "5", "22"):
                out[(r[0], r[1])] = [r[2]]
        return out
    for ln in text.split("\n"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if ln.startswith("|") and c[0] in ("HAR-J", "HAR-J (простая)") and len(c) > 2:
            h = re.sub(r"\D", "", c[1])
            found = re.findall(_PHRASE, ln)
            if h in ("1", "5", "22") and found:  # строки других таблиц без статуса пропускаются
                out.setdefault((c[0], h), []).extend(found)
    return out


def _git_base(rel: str) -> str:
    g = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE}:{P}{rel}"], capture_output=True)
    if g.returncode != 0:
        pytest.skip(f"нет коммита {BASE} или файла {rel}")
    return g.stdout.decode("utf-8")


@pytest.mark.parametrize("rel", STATUS_FILES)
def test_harj_goal_status_unchanged_against_base(rel):
    csv_mode = rel.endswith(".csv")
    new = _status_map((G / rel).read_text(encoding="utf-8"), csv_mode)
    old = _status_map(_git_base(rel), csv_mode)
    assert {h for _, h in new} == {"1", "5", "22"} and all(new.values()), f"статусы HAR-J не найдены в {rel}"
    assert new == old


def test_status_text_mutant_caught_by_base_comparison():
    rel = "OTCHET_R14.md"
    t = (G / rel).read_text(encoding="utf-8")
    old = _status_map(_git_base(rel), False)
    mut = "\n".join(ln.replace("цель достигнута", "цель не достигнута") if ln.startswith("| HAR-J | 5 |") and "горизонт завершён" in ln else ln for ln in t.split("\n"))
    assert mut != t and _status_map(mut, False) != old


def _target_h5() -> float:
    rows = list(csv.reader((G / "SVOD/TSELI.csv").read_text(encoding="utf-8").splitlines()))
    return float(next(r for r in rows if r[0] == "HAR-J" and r[1] == "5")[3])


def _status_h5(manifest: dict, by: str = "recommended") -> str:
    """Оракул: статус h5 — по числу рекомендованной (simple, recommended) версии против цели; by='c1' — мутант."""
    ver = {v["series_id"]: v for v in manifest["versions"]}
    sid = C1 if by == "c1" else next(k for k, v in ver.items() if v["model"] == "HAR-J" and v["role"] == "simple" and v["recommended"])
    return "цель достигнута" if ver[sid]["m17_full_cal"] <= _target_h5() else "цель не достигнута"


def test_h5_status_derived_from_recommended_not_from_c1():
    import copy
    m = _j("FIX/FIX_h5.json")
    assert _target_h5() == 0.740
    exp = _status_h5(m)
    assert exp == "цель достигнута"
    for rel in ("OTCHET_R14.md", "OTD/OTD_T1.md"):  # статус в материалах = оракулу
        row = next(ln for ln in (G / rel).read_text(encoding="utf-8").split("\n") if ln.startswith("| HAR-J | 5 |") and "горизонт завершён" in ln)
        assert f"горизонт завершён, {exp}" in row
    hi = copy.deepcopy(m)
    next(v for v in hi["versions"] if v["series_id"] == C1)["m17_full_cal"] = 0.90  # C1 выше цели
    assert _status_h5(hi) == exp  # статус от C1 не зависит
    assert _status_h5(hi, by="c1") != exp  # мутант «по C1» различим
    assert _status_h5(m, by="c1") == exp  # на боевом числе он бы не отличался — поэтому подмена нужна
