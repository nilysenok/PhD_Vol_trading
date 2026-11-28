"""Р4-NI2, п. 4: роли FIX по толкованию (59) — «точная» = наиболее точная версия по М17 dev; исходная полная — «справочно: исходная полная».
Читает боевые манифесты и архив прежнего переиздания (`FIX/arhiv/*_c16f76d8.json`), ряды не пересчитывает."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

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


def test_real_manifests_exact_is_most_accurate_by_dev():
    for h in (1, 5, 22):
        vs = man(h)
        for m in {x["model"] for x in vs}:
            mine = [x for x in vs if x["model"] == m and x["numbers"].get("m17_dev") is not None]
            ex = [x for x in mine if x["role"] == "exact"]
            assert len(ex) == 1, (h, m)
            assert ex[0]["numbers"]["m17_dev"] <= min(x["numbers"]["m17_dev"] for x in mine) + 1e-12, (h, m, ex[0]["series_id"])


def test_roles_table_by_59_known_answer():
    one = lambda x: {"exact": x, "simplest": x, "recommended": x}  # noqa: E731
    want = {(1, "HAR-J"): {"exact": ("T1-FULL-FINAL", "KL1"), "simplest": ("T1S.S1", "KL1"), "recommended": ("T1S.S1", "KL1")},
            (1, "XGBoost"): one(("T2-FULL", "KL2")), (1, "LightGBM"): one(("T3c5.F2f", "KL0")),
            (5, "HAR-J"): {"exact": ("T1-FULL-FINAL", "KL1"), "simplest": ("T1-U5-K6x0", "KL1"), "recommended": ("T1-U5-K6x0", "KL1")},
            (5, "HAR-C"): one(("T1-C3B-HARC-F", "KL1")), (5, "XGBoost"): one(("T2U.Kv.r2", "KL1")), (5, "LightGBM"): one(("US.L4", "KL1")),
            (22, "HAR-J"): one(("T1-FULL-FINAL", "KL0")), (22, "XGBoost"): one(("T2U.Kv", "KL0")), (22, "LightGBM"): one(("T3c3.F3", "KL0"))}
    got = {}
    for h in (1, 5, 22):
        for x in man(h):
            for r in x["r4"]["roles"]:
                assert got.setdefault((h, x["model"]), {}).setdefault(r, (x["series_id"], x["kl"])) == (x["series_id"], x["kl"])
    assert got == want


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
        old = {(x["team"], x["series_id"], x["kl"]): x for x in json.loads(p.read_text(encoding="utf-8"))["versions"]}
        new = {(x["team"], x["series_id"], x["kl"]): x for x in man(h)}
        assert set(old) == set(new)
        for k, o in old.items():
            assert new[k]["series"] == o["series"] and new[k]["numbers"] == o["numbers"] and new[k]["recommended"] == o["recommended"], (h, k)
