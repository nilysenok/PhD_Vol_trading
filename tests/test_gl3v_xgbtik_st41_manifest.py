"""st41_manifest (лист ИТ-Л5): манифест sha256 файлов версии. Известный ответ на синтетическом каталоге данных: состав (цепочка источников, опоры, ряды, gains, period2), sha256 «abc»;
подмена одного байта, недостающий и лишний файл — отказ с перечнем; `--check` ничего не пишет. Мутанты: «цепочка source не прослежена», «сверка только по размеру» — пойманы.
Боевая сверка (нет файлов — пропуск): манифест совпадает с диском, sha256 рядов опоры в нём равны записанным рядом.
"""
from __future__ import annotations

import hashlib
import json

import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import st41_manifest as M

VER = "h;status;stupen;forma\n1;допущена;T28o1v100;T2v\n5;допущена;T28o1v25;T2a\n22;допущена;T28o1v25;T2a\n"
CHAIN = {"T28o1v100": "T12_28o1vt", "T28o1v25": "T12_28o1vt", "T12_28o1vt": "T28o1vt_5", "T28o1vt_5": None, "T28o1_0": None, "T28o1v50": "T12_28o1vt"}
ABC = hashlib.sha256(b"abc").hexdigest()


def put(p, data=b"x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


@pytest.fixture
def world(tmp_path):
    base = tmp_path / "XGBTIK"
    for st, src in CHAIN.items():
        put(base / "cells" / st / "AAA_h1_2017.json", json.dumps({"opora": "o1", "source": src}).encode())
        put(base / "cells" / st / "AAA_h1_2017.parquet", st.encode())
        put(base / "ostatki" / st / "AAA_h1_2017.parquet", b"o" + st.encode())
    for h in (1, 5, 22):
        put(base / "opora_k14" / f"opora_o1_h{h}.parquet", b"op%d" % h)
        put(base / "opora_k14" / f"opora_o1_h{h}.sha256", b"s%d" % h)
        put(base / "opora_k14" / f"opora_o2_h{h}.parquet", b"other")  # чужая опора — не входит
    put(base / "matrica_234.parquet", b"abc")
    put(base / "gains" / "AAA_h1_2017.json")
    put(base / "ryady_x026" / "XGB_X026_h1.csv")
    put(base / "period2" / "cells" / "T28o1v100" / "AAA_h1_2025.json")
    vy = tmp_path / "VYBOR_K11.csv"
    vy.write_text(VER, encoding="utf-8")
    out = tmp_path / "MANIFEST.csv"
    return base, vy, out


def test_known_composition_and_sha(world):
    base, vy, out = world
    paths = M.collect(base, vy)
    for st in ("T28o1v100", "T28o1v25", "T12_28o1vt", "T28o1vt_5", "T28o1_0"):  # версия, источник, цепочка, опора без деревьев
        assert f"cells/{st}/AAA_h1_2017.json" in paths and f"ostatki/{st}/AAA_h1_2017.parquet" in paths
    assert "cells/T28o1v50/AAA_h1_2017.json" not in paths  # доля, не входящая в версию, — не зависимость
    assert {f"opora_k14/opora_o1_h{h}.{e}" for h in (1, 5, 22) for e in ("parquet", "sha256")} <= set(paths)
    assert not [p for p in paths if "opora_o2" in p]
    assert {"matrica_234.parquet", "gains/AAA_h1_2017.json", "ryady_x026/XGB_X026_h1.csv", "period2/cells/T28o1v100/AAA_h1_2025.json"} <= set(paths)
    rows = {r[0]: r for r in M.build(base, vy)}
    assert rows["matrica_234.parquet"] == ("matrica_234.parquet", 3, ABC)
    M.write_csv(list(rows.values()), out)
    assert M.read_csv(out) == sorted(rows.values()) and M.check(base, vy, out) == []


def test_one_byte_flip_is_refused_with_list(world):
    base, vy, out = world
    M.write_csv(M.build(base, vy), out)
    f = base / "cells" / "T28o1v100" / "AAA_h1_2017.parquet"
    f.write_bytes(bytes([f.read_bytes()[0] ^ 1]) + f.read_bytes()[1:])  # тот же размер, другой байт
    bad = M.check(base, vy, out)
    assert len(bad) == 1 and bad[0].startswith("изменён: cells/T28o1v100/AAA_h1_2017.parquet")
    f.write_bytes(f.read_bytes()[:-1])  # меньше размер
    assert "размер" in M.check(base, vy, out)[0]


def test_missing_and_extra_files_are_refused(world):
    base, vy, out = world
    M.write_csv(M.build(base, vy), out)
    (base / "ostatki" / "T12_28o1vt" / "AAA_h1_2017.parquet").unlink()
    put(base / "cells" / "T28o1v25" / "BBB_h1_2017.json", b'{"opora": "o1"}')
    put(base / "period2" / "extra.txt")
    (base / "opora_k14" / "opora_o1_h5.sha256").unlink()
    bad = M.check(base, vy, out)
    assert any(b.startswith("состав не собрать") for b in bad) and len(bad) == 1  # недостающий файл состава — отказ целиком
    put(base / "opora_k14" / "opora_o1_h5.sha256", b"s5")
    put(base / "ostatki" / "T12_28o1vt" / "AAA_h1_2017.parquet", b"oT12_28o1vt")
    bad = M.check(base, vy, out)
    assert sorted(b.split(":")[0] for b in bad) == ["лишний файл (нет в манифесте)"] * 2
    (base / "gains" / "AAA_h1_2017.json").unlink()
    assert any("нет файлов в gains/" in b for b in M.check(base, vy, out))


def test_missing_cells_of_a_version_stage_refuses(world):
    base, vy, out = world
    vy.write_text(VER + "22;допущена;T28o9v25;T2a\n", encoding="utf-8")
    with pytest.raises(M.ManifestError):
        M.collect(base, vy)


def test_check_writes_nothing(world):
    base, vy, out = world
    M.write_csv(M.build(base, vy), out)
    before = {p: p.stat().st_mtime_ns for p in base.parent.rglob("*") if p.is_file()}
    put(base / "period2" / "z.txt")
    M.check(base, vy, out)
    after = {p: p.stat().st_mtime_ns for p in base.parent.rglob("*") if p.is_file()}
    assert set(after) - set(before) == {base / "period2" / "z.txt"} and all(after[p] == v for p, v in before.items())


def test_mutant_source_chain_not_followed_is_caught(world, tmp_path):
    base, vy, out = world
    mut = H.mod(H.mutant(tmp_path, "st41_manifest.py", 'todo.append(m["source"])', "pass"), "st41_manifest")
    got = set(mut.collect(base, vy))
    assert "cells/T12_28o1vt/AAA_h1_2017.json" not in got  # мутант теряет источник и всю цепочку
    assert "cells/T12_28o1vt/AAA_h1_2017.json" in set(M.collect(base, vy))  # тест состава выше его ловит


def test_mutant_size_only_comparison_is_caught(world, tmp_path):
    base, vy, out = world
    mut = H.mod(H.mutant(tmp_path, "st41_manifest.py", "elif w[p] != n[p]:", "elif w[p][0] != n[p][0]:"), "st41_manifest")
    M.write_csv(M.build(base, vy), out)
    f = base / "matrica_234.parquet"
    f.write_bytes(b"abd")  # один байт, размер тот же
    assert mut.check(base, vy, out) == [] and len(M.check(base, vy, out)) == 1  # мутант молчит, оригинал отказывает


REAL = M.DIR / "opora_k14" / "opora_lxc62g_h1.parquet"


@pytest.mark.skipif(not (REAL.exists() and M.OUT.exists() and M.VYBOR.exists()), reason="нет боевых файлов или манифеста")
def test_real_manifest_matches_disk_and_opora_sha_files():
    assert M.check() == []
    rows = {p: h for p, _, h in M.read_csv()}
    for h in (1, 5, 22):
        rec = (M.DIR / "opora_k14" / f"opora_lxc62g_h{h}.sha256").read_text().split()[0]
        assert rows[f"opora_k14/opora_lxc62g_h{h}.parquet"] == rec
    assert "matrica_234.parquet" in rows and any(p.startswith("period2/") for p in rows) and any(p.startswith("ryady_x026/") for p in rows)
