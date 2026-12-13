"""Р7-SVOD10: журнал агентов в сводке; значимость на слайдах против точной / сильнейшей версии; слова «потолок» и «после просмотра»; номер выпуска из снимка манифестов."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svod10_helpers as H  # noqa: E402

from models_v2.gl3v.cov import cur, src  # noqa: E402
from models_v2.gl3v.pres import claims  # noqa: E402
from models_v2.gl3v.pres.src import BuildError  # noqa: E402
from models_v2.gl3v.svod import build as svod_build  # noqa: E402
from models_v2.gl3v.svod import sections  # noqa: E402


def test_svod_takes_coders_from_agenty_not_from_hardcoded_task_file():
    text, probs, _ = svod_build.collect()
    assert probs == [] and "OTD/AGENTY.csv" in text and "2026-11-27_gl3v_k3.md" not in text.split("## Чем заняты кодеры")[1].split("## Таблица управления")[0]
    assert not hasattr(svod_build, "K3")  # зашитого пути нет
    assert sections.snapshot_of(text) is not None  # `--check` читает снимок волны


def test_real_slide13_states_significance_basis_and_unconfirmed_against_strongest():
    t = H.base_pres_texts()["SLAJD_13.md"]
    assert "база сравнения (версия)" in t and "точная версия манифеста" in t and "сильнейшая по М17 dev" in t
    for (m, h), o in cur.read(src.ROOT).items():
        if not o.best_is_strongest:  # против сильнейшей значимость не посчитана и так сказано
            assert f"(`{o.strongest.label}`) значимость не посчитана" in t, (m, h)
    assert "не подтверждена" in t  # LightGBM h5 / XGBoost h22: гибрид не подтверждён против сильнейшей версии — так и написано


def test_every_slide_with_hybrid_numbers_has_ceiling_and_after_viewing_words():
    for name, text in H.base_pres_texts().items():
        if name.startswith("SLAJD_"):
            assert claims.check_ceiling(text) == [], name
            if "ибрид" in claims.strip_original(text):
                assert "потолок" in text and "после просмотра" in text, name


def test_ceiling_check_catches_text_without_the_words():
    assert claims.check_ceiling("# Слайд\n\n- Гибрид h1 лучше") and claims.check_ceiling("- гибрид: потолок") and claims.check_ceiling("- гибрид: после просмотра")
    assert claims.check_ceiling("- гибрид: потолок, после просмотра") == [] and claims.check_ceiling("- про HAR-J") == []


def test_release_on_slides_is_from_snapshot_and_missing_release_is_refused():
    snap = copy.deepcopy(H.snapshot_memory())
    for h in H.HS:
        snap["fix"][str(h)]["release"] = 10
    t = H.pres_texts(snap)["SLAJD_13.md"]
    assert "FIX R10" in t and "FIX R9" not in t and "FIX R8" not in t
    for h in H.HS:
        snap["fix"][str(h)].pop("release")
    with pytest.raises(BuildError):
        H.pres_texts(snap)


def test_snapshot_carries_manifest_release_and_dev_numbers():
    s = H.snapshot_memory()
    assert {s["fix"][str(h)]["release"] for h in H.HS} == {H.release()}
    assert any(v["numbers"]["m17_dev"] is not None for v in s["fix"]["5"]["versions"])
    assert json.loads(json.dumps(s))["fix"]["1"]["release"] == H.release()
