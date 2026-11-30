"""Р4-NI2, п. 4: роли FIX по толкованию (59) — «точная» = наиболее точная версия по М17 dev; исходная полная — «справочно: исходная полная».
Читает боевые манифесты и архив прежнего переиздания (`FIX/arhiv/*_c16f76d8.json`), ряды не пересчитывает."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import test_gl3v_fixt_lib as FL

from models_v2.gl3v.common import fix_h_r4 as R4

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "docs/otchety/gl3v/FIX"
REF = "extra:справочно: исходная полная"
ARH_R4 = {1: "2481d0ded4d08d0b0b8f5936f54822a649698419d2f1ca5de835d5d02b39f5c4", 5: "9f04be5fa4452d6bb2b7bda6db4fab19fec4d9fbaccabe15f22d353d8f2481e1",
          22: "d4e6e08e30d32b13793e883a3af5fb2f2338e8ab993e3d68f90a2f8fb6e42c4a"}  # sha манифестов переиздания Р4-FIX (коммит c16f76d8) до Р4-NI2


def man(h: int) -> list:
    return json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))["versions"]


def v(model, sid, kl, dev, role="exact", rec=False):
    return {"model": model, "series_id": sid, "kl": kl, "role": role, "recommended": rec, "numbers": {"m17_dev": dev}, "problems": []}


def test_gate_refuses_exact_role_on_less_accurate_version():
    bad = [v("M", "FULL", "KL4", 0.41), v("M", "SIMPLE", "KL1", 0.38, "simple", True)]
    assert R4._most_accurate_gate("T", 5, bad) and "SIMPLE" in R4._most_accurate_gate("T", 5, bad)[0]
    ok = [v("M", "FULL", "KL4", 0.41, REF), v("M", "SIMPLE", "KL1", 0.38, "exact", True)]
    assert R4._most_accurate_gate("T", 5, ok) == []


def test_gate_separate_models_and_missing_numbers():
    """HAR-C — отдельная модель (более точная версия другой модели не отнимает роль); версия без числа dev не сравнивается."""
    vs = [v("HAR-J", "FINAL", "KL1", 0.374), v("HAR-C", "HARC", "KL1", 0.371, "exact", True), v("HAR-J", "U5", "KL4", None, "extra:x")]
    assert R4._most_accurate_gate("T1", 5, vs) == []


def test_validate_refuses_and_mutation_gate_off_is_caught(monkeypatch):
    """Переиздание (`_validate`) отказывает при «точной» у менее точной версии; при выключенных воротах (мутант) отказа нет — значит проверка ловит мутанта."""
    bad = [v("M", "FULL", "KL4", 0.41), v("M", "SIMPLE", "KL1", 0.38, "simple", True)]
    docs = ROOT / "docs/otchety/gl3v"
    assert any("(59)" in b for b in R4._validate("T", 5, bad, docs))
    monkeypatch.setattr(R4, "_most_accurate_gate", lambda *a: [])
    assert not any("(59)" in b for b in R4._validate("T", 5, bad, docs))


def prev_exact_ids(h: int, model: str) -> list:
    """Точная версия модели в прежнем выпуске (архив с именем коммита действующего манифеста)."""
    return [x["series_id"] for x in FL.prev(h)["versions"] if x["model"] == model and "exact" in x["r4"]["roles"]]


def test_real_manifests_exact_is_most_accurate_by_dev():
    """Точная = наиболее точная по М17 dev среди версий модели с числом dev. Исключение — только объявленное в решении версии «(92) п. 3» и совпадающее с прежней точной
    по архиву (читается из манифеста и архива, а не зашито под пару); сам манифест при этом проверен независимо (`test_gl3v_fixt_manifest.py`)."""
    exceptions = []
    for h in (1, 5, 22):
        vs = man(h)
        for m in {x["model"] for x in vs}:
            mine = [x for x in vs if x["model"] == m and x["numbers"].get("m17_dev") is not None]
            ex = [x for x in mine if x["role"] == "exact"]
            assert len(ex) == 1, (h, m)
            if ex[0]["numbers"]["m17_dev"] > min(x["numbers"]["m17_dev"] for x in mine) + 1e-12:
                assert FL.EXC_92 in ex[0]["r4"]["decision"] and ex[0]["series_id"] in prev_exact_ids(h, m), (h, m, ex[0]["series_id"])
                exceptions.append((h, m))
    # исключения два (R9, толкование (125) Б1: HAR-J h5 — точная остаётся FINAL + КЛ1 (0,3740 < 0,3744 рекомендованной); XGBoost h5 — прежняя точная `T2U.Kv.r2`); не более точная точная без объявления была бы красной
    assert sorted(exceptions) == [(5, "HAR-J"), (5, "XGBoost")]  # порядок моделей в множестве не фиксирован


def test_mutation_exact_less_accurate_without_declared_exception_is_caught():
    """Мутант: число dev точной версии HAR-J h1 завышено — проверка из `FL.role_problems` ловит; исключение (92) п. 3 без записи в решении — тоже."""
    d = json.loads((FIX / "FIX_h1.json").read_text(encoding="utf-8"))
    next(x for x in d["versions"] if x["role"] == "exact" and x["model"] == "HAR-J")["numbers"]["m17_dev"] = 0.9
    assert FL.role_problems(d["versions"], FL.prev(1)["versions"])


def test_roles_table_by_59_known_answer():
    """Таблица ролей: точная — версия с `role == exact`; простейшая и рекомендованная — версия с `recommended` (одна на модель); если у модели одна версия с ролями — она держит все три.
    Читается из манифеста, сверяется с архивом прежнего выпуска только там, где роль не менялась по решению (строка роли ушла — осталась `extra:` и без `recommended`)."""
    for h in (1, 5, 22):
        vs = man(h)
        got = FL.roles_table(vs)
        for m, t in got.items():
            mine = [x for x in vs if x["model"] == m and not FL.is_control(x)]
            assert t["exact"] == next((x["series_id"], x["kl"]) for x in mine if x["role"] == "exact"), (h, m)
            assert t["recommended"] == t["simplest"] == next((x["series_id"], x["kl"]) for x in mine if x["recommended"]), (h, m)
            assert set(t) == set(FL.ORDER), (h, m)
        assert FL.moved_out_problems(FL.prev(h)["versions"], vs) == []
    har = {(h, FL.roles_table(man(h))["HAR-J"]["recommended"][0]) for h in (1, 5)}
    assert not any(FL.is_control(x) and (h, x["series_id"]) in har for h in (1, 5) for x in man(h))  # роль HAR-J не на HAR-RV (101)


def test_original_full_is_reference_line():
    """Исходная полная, если она не наиболее точная, — справочная строка; не рекомендована и без ролей r4."""
    ref = {(h, x["series_id"], x["kl"]) for h in (1, 5, 22) for x in man(h) if x["role"] == REF}
    assert ref == {(1, "T3-FULL", "KL0"), (5, "T2-FULL.r2", "KL4"), (5, "T3-FULL", "KL4"), (22, "T2-FULL", "KL0")}
    for h in (1, 5, 22):
        for x in man(h):
            if x["role"] == REF:
                assert not x["recommended"] and x["r4"]["roles"] == [] and "(59)" in x["r4"]["decision"]


def test_previous_manifests_archived_and_series_numbers_unchanged():
    for h, sha in ARH_R4.items():
        p = FIX / "arhiv" / f"FIX_h{h}_c16f76d8.json"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
        old_vs = json.loads(p.read_text(encoding="utf-8"))["versions"]
        old = {FL.key(x): x for x in old_vs}
        new = {FL.key(x): x for x in man(h)}
        assert set(old) <= set(new)  # строка прежнего выпуска не исчезла; добавленные строки разрешены (новые версии выпуска)
        assert FL.reissue_problems(old_vs, man(h), strict=False) == [], h  # ряды и числа прежних строк те же
        for k, o in old.items():  # `recommended` менялся только выпуском с решением: снятая рекомендация оставляет extra-строку
            if o["recommended"] != new[k]["recommended"]:
                assert not new[k]["recommended"] and new[k]["role"].startswith(("extra:", "exact")), (h, k)  # точная прежняя (92) п. 3 остаётся точной
    mutated = man(5)
    mutated[0]["series"] = {f: "0" * 64 for f in mutated[0]["series"]}
    assert FL.reissue_problems(json.loads((FIX / "arhiv" / "FIX_h5_c16f76d8.json").read_text(encoding="utf-8"))["versions"], mutated, strict=False)  # мутант: sha ряда прежней версии подменён
