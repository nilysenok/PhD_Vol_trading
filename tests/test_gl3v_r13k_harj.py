"""Р12-K13: простая / рекомендованная HAR-J h1 `UPR11.HJ1.R9` и h5 `UPR11.HJ5.C1` (толкование (138), Ж-327): роли, числа, окна файлов, мера сложности из файлов, условие заморозки."""
import copy
import json

import pytest

from models_v2.gl3v.common import fix_h, fix_h_r4 as R4, fix_h_s12 as S12, fix_h_s13 as S13, fix_h_s14 as S14, fix_h_src as S, fix_h_ver as V

OLD = {1: ("T1S5.h1.Z.K1E1", "KL0"), 5: ("T1S7.h5.Z.E2P6", "KL1")}
NEW = {1: "UPR11.HJ1.R9", 5: "UPR11.HJ5.C1"}  # версии R13; в R14 у h5 C1 — отдельная строка «минимальная», не простая
SIMPLE = {1: "UPR11.HJ1.R9", 5: "UPR11.HJ5.S1"}  # простая и рекомендованная с R14 (141, Ж-329)
EXACT = {1: "T1-FULL-FINAL", 5: "T1c10.E1"}


def _verdicts(monkeypatch, status="воспроизведено"):
    """Реестр с вердиктом проверки UPR11 (его пишет координатор после независимой проверки)."""
    rows = V.read_registry() + [(i, status, status, "t") for i in set(NEW.values()) | set(SIMPLE.values())]
    monkeypatch.setattr(V, "read_registry", lambda path=V.REGISTRY: rows)


def _t1(pl):
    return {(v["series_id"], v["kl"]): v for v in pl["teams"]["T1"]["versions"]}


@pytest.mark.parametrize("h", [1, 5])
def test_roles_and_exact_unchanged(monkeypatch, h):
    _verdicts(monkeypatch)
    pl = fix_h.plan(h)
    vs = _t1(pl)
    """R14: простая у h5 — S1 (роли из плана, не литералом версии R13); C1 h5 — отдельная строка «минимальная», не рекомендованная."""
    new, old, ex = vs[(SIMPLE[h], "KL0")], vs[OLD[h]], next(v for v in vs.values() if v["series_id"] == EXACT[h])
    assert (new["role"], new["recommended"]) == ("simple", True)
    if h == 5:
        c1 = vs[(NEW[5], "KL0")]
        assert c1["role"].startswith("extra:минимальная") and c1["recommended"] is False
    assert old["role"].startswith("extra:прежняя простая и рекомендованная") and old["recommended"] is False
    assert (ex["role"], ex["recommended"]) == ("exact", False)  # точная HAR-J не меняется (Ж-327)
    assert sum(v["recommended"] for v in vs.values() if v["model"] == "HAR-J") == 1  # HAR-C — отдельная модель со своей рекомендованной
    assert pl["teams"]["T1"]["blockers"] == [] and fix_h.blockers(pl) == []


@pytest.mark.parametrize("h", [1, 5])
def test_without_verdict_freeze_is_refused_only_for_that(monkeypatch, h):
    """Заморозка только после вердикта «воспроизведено» по UPR11: нет строки в реестре — единственное препятствие.
    Боевой реестр уже содержит вердикт (01.12), поэтому строки версии UPR11 из него убираются подменой читателя (класс № 224 г)."""
    rows = [r for r in V.read_registry() if not str(r[0]).startswith(SIMPLE[h])]  # R14: у h5 вердикт нужен S1
    monkeypatch.setattr(V, "read_registry", lambda path=V.REGISTRY: rows)
    pl = fix_h.plan(h)
    bl = fix_h.blockers(pl)
    assert len(bl) == 1 and SIMPLE[h] in bl[0] and "нет вердикта" in bl[0]


def test_unreproduced_verdict_blocks(monkeypatch):
    _verdicts(monkeypatch, "не воспроизведено")
    assert fix_h.blockers(fix_h.plan(1))


@pytest.mark.parametrize("h", [1, 5])
def test_numbers_equal_decisions_and_files_by_window(monkeypatch, h):
    _verdicts(monkeypatch)
    sid = NEW[h]
    v = _t1(fix_h.plan(h))[(sid, "KL0")]
    assert v["numbers"]["m17_dev"] == pytest.approx(S14.step(sid)["m17_dev"], abs=1e-9)
    assert v["numbers"]["m17_full"] == pytest.approx(S14.decisions(sid)["full"][sid]["m17_cand"], abs=1e-9)
    fbw = v["files_by_window"]  # класс № 223 (а): по файлу на окно
    assert set(fbw) == {"dev", "full"} and len(fbw["dev"]) == len(fbw["full"]) == 1
    assert ".dev." in fbw["dev"][0][0] and ".full." in fbw["full"][0][0]
    assert set(p for g in fbw["dev"] + fbw["full"] for p in g) == set(v["series"]) and v["problems"] == []


KNOWN = {1: {"new": (5, 1, 5, 1, "один раз на старте", 22), "base": (5, 1, 15, 3, "раз в 2 года", 22)},
         5: {"new": (3, 1, 3, 1, "один раз на старте", 22), "base": (9, 6, 45, 5, "раз в год", 22)}}


@pytest.mark.parametrize("h", [1, 5])
def test_complexity_block_in_manifest_known_answer(monkeypatch, h):
    _verdicts(monkeypatch)
    cx = _t1(fix_h.plan(h))[(NEW[h], "KL0")]["complexity"]
    for k in ("new", "base"):
        assert (cx[k]["params"], cx[k]["per_ticker"], cx[k]["estimates"], cx[k]["reest"], cx[k]["reest_freq"], cx[k]["window"]) == KNOWN[h][k]
    assert "decisions_" in cx["source"]


def test_complexity_is_read_from_files_not_literals(tmp_path):
    """Мутант «литералы в коде»: подмена `cx` в файле решения обязана менять блок."""
    docs = tmp_path / "docs"
    (docs / "UPR11").mkdir(parents=True)
    d = S14.decisions(NEW[1])
    (docs / "UPR11/decisions_HJ1.json").write_text(json.dumps(d), encoding="utf-8")
    assert S14.complexity(NEW[1], docs) == S14.complexity(NEW[1])
    bad = copy.deepcopy(d)
    next(s for s in bad["steps"] if s["id"] == NEW[1])["cx"]["estimates"] = 99
    bad["base"]["cx"]["window"] = 7
    (docs / "UPR11/decisions_HJ1.json").write_text(json.dumps(bad), encoding="utf-8")
    cx = S14.complexity(NEW[1], docs)
    assert cx["new"]["estimates"] == 99 and cx["base"]["window"] == 7


def test_accepted_requires_winner_passed_step_and_full_gate(tmp_path):
    docs = tmp_path / "docs"
    (docs / "UPR11").mkdir(parents=True)
    sid = NEW[5]
    d = S14.decisions(sid)
    p = docs / "UPR11/decisions_HJ5.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    assert S14.accepted(docs, 5, sid) and R4.accepted_42(docs, 5, sid, "KL0")
    assert not S14.accepted(docs, 1, sid)  # чужой горизонт
    for mut in ("winner", "passed", "ok"):
        bad = copy.deepcopy(d)
        if mut == "winner":
            bad["choice"]["winner"] = "UPR11.HJ5.R9"
        elif mut == "passed":
            next(s for s in bad["steps"] if s["id"] == sid)["verdict"]["passed"] = False
        else:
            bad["choice"]["tried"][0]["ok"] = False
        p.write_text(json.dumps(bad), encoding="utf-8")
        assert not S14.accepted(docs, 5, sid), mut
    assert not S14.accepted(tmp_path / "нет", 5, sid)


def test_h22_untouched_and_overlay_known_answer(tmp_path):
    pl = fix_h.plan(22)
    assert all(not v["series_id"].startswith("UPR11.") for t in pl["teams"].values() for v in t["versions"])
    rows = R4._read(S.DOCS / R4.SPEC)
    assert not (S.DOCS / S13.SPEC13).exists()  # слито в FIX_R4_SPEC.csv: читаем слитую спецификацию
    got = {r["series_id"]: (r["role"][:6], r["rec"]) for r in rows}
    for h in (1, 5):  # выпуск R14: простая и рекомендованная — SIMPLE (h5 — S1); прежняя — extra
        assert got[OLD[h][0]] == ("extra:", "нет") and got[SIMPLE[h]] == ("simple", "да")
    # Ж-332: C1 h5 — отдельная строка «минимальная, коэффициенты фиксированы», не простая и не рекомендованная
    role = next(r["role"] for r in rows if r["series_id"] == NEW[5])
    assert role.startswith("extra:минимальная") and got[NEW[5]][1] == "нет"


def test_plan_note_states_freeze_condition():
    t = (S.DOCS / "FIX/FIX_R13_PLAN.md").read_text(encoding="utf-8")
    assert "UPR11" in t and "воспроизведено" in t and "VERIFY_STATUS_ITOG.csv" in t and "Заморозка только после" in t
