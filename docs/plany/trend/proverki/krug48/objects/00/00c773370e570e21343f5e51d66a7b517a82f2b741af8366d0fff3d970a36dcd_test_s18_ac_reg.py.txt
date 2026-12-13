"""S-AC-REG (S_AC_SPEC разд. 8.1; гейт R.G1), тестировщик: известные ответы регистрации 4 строк и трёх веток.
Ветка ok (допуск пройден): N = n_base + 4 = 881, N_wide = n_wide_base + 8 = 3467 (база — максимум по `S.*.registered` кроме своего: 877 / 3459).
Ветки syn (AC-DEC-0д) и or (AC-DEC-0п): те же 4 строки со статусом «не запускалось: …», N и N_wide НЕ растут, ключ с n = n_base.
Общие: одна `registered_at`; реестр только дописывается (префикс побайтно); ключ — слиянием; формат indent 1 + sort_keys; `check` по id, а не по позиции (№ 164); S-ACOT не регистрируется (угол — S-RCK)."""
import json

import pandas as pd
import pytest

import test_s18_ac_reg_h as H
from test_s18_ac_reg_h import G, untouched  # noqa: F401


def rows(t):
    r = pd.read_csv(t, comment="#", dtype=str)
    return r[r["id"].isin(H.IDS)].reset_index(drop=True)


def test_constants_four_rows_no_acot():
    assert G.KEY == "S.AC.registered" and G.SYN == "S.AC.SYN" and G.OR == "S.AC.OR" and tuple(G.IDS) == H.IDS and len(G.ROWS) == 4
    assert (G.ADD, G.ADD_WIDE) == (4, 8) and G.NOTE == H.NOTE and "S-ACOT" not in G.IDS
    assert {r[4] for r in G.rows_for("syn")} == {H.NOT_RUN["syn"]} and {r[4] for r in G.rows_for("or")} == {H.NOT_RUN["or"]}
    assert H.NOTE.split(" (")[0] in G.rows_for("ok")[0][4] and G.rows_for("ok") == G.ROWS


def test_ok_branch_n_881_nwide_3467_base_is_max(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    r = rows(t)
    assert list(r["id"]) == list(H.IDS) and not set(r["status"]) & set(H.NOT_RUN.values()) and set(r["registered_at"]) == {H.NOW}
    assert all(H.NOTE in st for st in r["status"]) and r["status"][0].startswith("кандидат на проверку") and all(st.startswith("контроль (не кандидат)") for st in r["status"][1:])
    k = H.key(c)
    assert (k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], k["rows"], k["branch"]) == (881, 877, 3467, 3459, 4, "ok")
    assert k["note"] == H.NOTE and k["registered_at"] == H.NOW and k["syn"] is True and k["tune"] is True and k["or"] is True and k["freeze"] == "abc123"
    assert H.chk(G, t, c, d, s) == []


@pytest.mark.parametrize("br,kw,tune,syn,fr", [("syn", dict(syn=H.SYN_NO), False, False, "abc123"), ("or", dict(orr=H.OR_NO, tune=None, freeze=None, syn=None), False, False, None)])
def test_not_run_branches_n_does_not_grow(tmp_path, br, kw, tune, syn, fr):
    t, c, s, d = H.reg(tmp_path, **kw)
    r = rows(t)
    assert list(r["id"]) == list(H.IDS) and set(r["status"]) == {H.NOT_RUN[br]} and set(r["registered_at"]) == {H.NOW}
    k = H.key(c)
    assert (k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], k["rows"], k["branch"]) == (877, 877, 3459, 3459, 4, br)
    assert k["note"] == H.NOTE and k["tune"] is (br == "ok") and k["syn"] is syn and k["freeze"] == fr
    assert H.chk(G, t, c, d, s) == []


def test_branch_function_known_answers():
    ok = {G.OR: H.OR_OK, G.TUNE: H.TUNE, G.FREEZE: H.FREEZE, G.SYN: H.SYN_OK}
    assert G.branch(ok) == "ok" and G.branch({**ok, G.SYN: H.SYN_NO}) == "syn" and G.branch({G.OR: H.OR_NO}) == "or"
    for bad in ({}, {**ok, G.SYN: {"admitted": 1}}, {k: v for k, v in ok.items() if k != G.TUNE}, {**ok, G.TUNE: dict(H.TUNE, n1_ok=False)}):
        with pytest.raises(SystemExit):
            G.branch(bad)


def test_base_is_max_over_keys_not_min_and_not_own(tmp_path):
    t, c, s, d = H.reg(tmp_path, n=900, nw=3500)
    assert (H.key(c)["n"], H.key(c)["n_wide"]) == (904, 3508)                      # «текущее + 4 / + 8»
    t, c, s, d = H.setup(tmp_path / "own")
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY] = dict(n=99999, n_wide=99999)                                          # свой ключ в базу не входит (но регистрация отказана — ключ уже есть)
    assert G.base_n(k) == (877, 3459)


def test_registry_only_appended_prefix_and_prior_sha(tmp_path):
    t, c, s, d = H.setup(tmp_path)
    before = t.read_bytes()
    H.call(G, "register", t, c, d, s, now=H.NOW)
    after = t.read_bytes()
    assert after.startswith(before) and len(after) > len(before)
    k = H.key(c)
    assert k["prior_bytes"] == len(before) and k["prior_sha256"] == H.hashlib.sha256(before).hexdigest() and k["spec_sha256"] == H.sha(s)
    t.write_bytes(before.replace("имя".encode(), "ИМЯ".encode()) + after[len(before):])
    assert any("прежняя часть" in b for b in H.chk(G, t, c, d, s))


def test_registry_without_trailing_newline_is_appended_cleanly(tmp_path):
    t, c, s, d = H.setup(tmp_path, head=H.HEAD.rstrip("\n"))
    H.call(G, "register", t, c, d, s, now=H.NOW)
    assert list(rows(t)["id"]) == list(H.IDS) and H.chk(G, t, c, d, s) == []


def test_checkpoint_merge_other_keys_bytewise_and_format(tmp_path):
    t, c, s, d = H.setup(tmp_path)
    old = json.loads(c.read_text(encoding="utf-8"))
    H.call(G, "register", t, c, d, s, now=H.NOW)
    raw = c.read_text(encoding="utf-8")
    new = json.loads(raw)
    assert raw == json.dumps(new, indent=1, sort_keys=True, ensure_ascii=False)
    assert {k: v for k, v in new.items() if k != G.KEY} == old and G.KEY in new


def test_check_by_id_not_by_position(tmp_path):                                    # № 164
    t, c, s, d = H.reg(tmp_path)
    t.write_text(t.read_text(encoding="utf-8") + "Z9,чужая,ф,п,с,14.11.2026 15:00:00\n", encoding="utf-8")
    assert not any("S-AC" in b and "строк" in b for b in H.chk(G, t, c, d, s))


def test_check_detects_missing_extra_and_duplicate_id(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    full = t.read_text(encoding="utf-8")
    t.write_text("\n".join(ln for ln in full.splitlines() if not ln.startswith("S-ACP,")) + "\n", encoding="utf-8")
    assert H.chk(G, t, c, d, s) != []
    t.write_text(full + "S-ACO,имя,ф,п,с," + H.NOW + "\n", encoding="utf-8")
    assert H.chk(G, t, c, d, s) != []
    t.write_text(full + "S-ACOT,имя,ф,п,с," + H.NOW + "\n", encoding="utf-8")      # S-ACOT не регистрируется: лишняя строка не должна ломать проверку по id (она чужая)
    assert not any("строк" in b for b in H.chk(G, t, c, d, s))


@pytest.mark.parametrize("br", ["ok", "syn"])
def test_check_status_must_match_branch(tmp_path, br):
    t, c, s, d = H.reg(tmp_path, syn=H.SYN_OK if br == "ok" else H.SYN_NO)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.SYN]["admitted"] = br != "ok"                                               # допуск перевёрнут после регистрации
    H.dump(c, k)
    assert H.chk(G, t, c, d, s) != []


def test_check_key_time_and_outputs(tmp_path):
    t, c, s, d = H.reg(tmp_path, syn=H.SYN_NO)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.SYN]["written_at"] = "15.11.2026 16:00:00"                                  # допуск позже реестра
    H.dump(c, k)
    assert any("S.AC.SYN" in b for b in H.chk(G, t, c, d, s))
    k[G.SYN]["written_at"] = H.SYN_NO["written_at"]
    H.dump(c, k)
    d.mkdir()
    (d / "ac.parquet").write_bytes(b"x")
    old = 946684800
    H.os.utime(d / "ac.parquet", (old, old))                                        # прогноз записан раньше метки реестра
    assert any("mtime" in b for b in H.chk(G, t, c, d, s))
    (d / "ac.parquet").unlink()
    k[G.KEY + "x"] = 1
    k["S.AC.eval"] = dict(written_at="01.01.2026 00:00:00")                         # ключ оценки раньше реестра
    H.dump(c, k)
    assert any("S.AC.eval" in b for b in H.chk(G, t, c, d, s))


def test_check_ok_branch_wrong_n_is_caught(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY]["n"], k[G.KEY]["n_wide"] = 877, 3459                                   # допуск пройден, а N не вырос
    H.dump(c, k)
    assert any("ключ" in b for b in H.chk(G, t, c, d, s))
    k[G.KEY]["n"], k[G.KEY]["n_wide"] = 881, 3459                                   # N_wide не вырос
    H.dump(c, k)
    assert H.chk(G, t, c, d, s) != []


def test_check_cli_reads_only(tmp_path):
    t, c, s, d = H.reg(tmp_path, syn=H.SYN_NO)
    before = H.snap(tmp_path)
    p = H.cli(["--check"], t, c, d)
    assert H.snap(tmp_path) == before and p.returncode in (0, 1) and "check" in p.stdout
