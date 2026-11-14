"""S-AL-REG (S_AL_SPEC разд. 7; гейт R.G1), тестировщик: известные ответы регистрации 5 строк.
Допуск не пройден (AL-DEC-0д — боевой исход 14.11): строки со статусом «не запускалось: допуск AL-SYN не пройден (Ж-270)», N и N_wide НЕ растут, ключ с n = n_base.
Допуск пройден: N = n_base + 5, N_wide = n_wide_base + 10 (база — максимум по `S.*.registered` кроме своего: `S.TA.registered` 877 / 3459 → 882 / 3469).
Общие: одна `registered_at`; реестр только дописывается (префикс побайтно, prior_sha256); ключ — слиянием (прочие ключи побайтно), формат indent 1 + sort_keys; `check` по id, а не по позиции (№ 164)."""
import json

import pandas as pd
import pytest

import test_s18_al_reg_h as H
from test_s18_al_reg_h import G, untouched  # noqa: F401


def rows(t):
    r = pd.read_csv(t, comment="#", dtype=str)
    return r[r["id"].isin(H.IDS)].reset_index(drop=True)


def test_constants_and_five_rows():
    assert G.KEY == "S.AL.registered" and G.SYN == "S.AL.SYN" and tuple(G.IDS) == H.IDS and len(G.ROWS) == 5
    assert (G.ADD, G.ADD_WIDE) == (5, 10) and G.NOTE == H.NOTE
    assert {r[4] for r in G.rows_for("syn")} == {H.NOT_RUN} and {r[4] for r in G.rows_for("tune")} == {"не запускалось: настройка AL-TUNE не пройден (Ж-270)"}


def test_tune_branch_not_run_n_does_not_grow_syn_not_required(tmp_path):         # AL-DEC-0н: Н.1/Н.2 не выполнены — допуск AL-SYN не требуется
    t, c, s, d = H.reg(tmp_path, syn=None, tune=dict(H.TUNE, n2=dict(passed=False)))
    assert set(rows(t)["status"]) == {"не запускалось: настройка AL-TUNE не пройден (Ж-270)"}
    k = H.key(c)
    assert (k["n"], k["n_wide"], k["tune"], k["syn"]) == (877, 3459, False, False) and H.chk(G, t, c, d, s) == []


def test_not_admitted_status_and_n_does_not_grow(tmp_path):
    t, c, s, d = H.reg(tmp_path, syn=H.SYN_NO)
    r = rows(t)
    assert list(r["id"]) == list(H.IDS) and set(r["status"]) == {H.NOT_RUN} and set(r["registered_at"]) == {H.NOW}
    k = H.key(c)
    assert (k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], k["rows"]) == (877, 877, 3459, 3459, 5)
    assert k["note"] == H.NOTE and "tune" in k and "syn" in k and k["registered_at"] == H.NOW
    assert H.chk(G, t, c, d, s) == []


def test_admitted_n_882_nwide_3469_base_is_ta_max(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    r = rows(t)
    assert list(r["id"]) == list(H.IDS) and H.NOT_RUN not in set(r["status"]) and set(r["registered_at"]) == {H.NOW}
    assert all(H.NOTE.split(" (")[0] in st for st in r["status"])                   # «предложено после диагностики AMD …»
    k = H.key(c)
    assert (k["n"], k["n_base"], k["n_wide"], k["n_wide_base"], k["rows"]) == (882, 877, 3469, 3459, 5) and k["note"] == H.NOTE
    assert H.chk(G, t, c, d, s) == []


def test_base_is_max_over_keys_not_min_and_not_own(tmp_path):
    t, c, s, d = H.reg(tmp_path, n=900, nw=3500)
    assert (H.key(c)["n"], H.key(c)["n_wide"]) == (905, 3510)                      # «текущее + 5 / + 10»


def test_registry_only_appended_prefix_and_prior_sha(tmp_path):
    t, c, s, d = H.setup(tmp_path)
    before = t.read_bytes()
    H.call(G, "register", t, c, d, s, now=H.NOW)
    after = t.read_bytes()
    assert after.startswith(before) and len(after) > len(before)
    k = H.key(c)
    assert k["prior_bytes"] == len(before) and k["prior_sha256"] == H.hashlib.sha256(before).hexdigest()
    assert k["spec_sha256"] == H.sha(s)
    t.write_bytes(before.replace("имя".encode(), "ИМЯ".encode()) + after[len(before):])          # старая часть изменена
    assert any("прежняя часть" in b or "prior" in b for b in H.chk(G, t, c, d, s))


def test_checkpoint_merge_other_keys_bytewise_and_format(tmp_path):
    t, c, s, d = H.setup(tmp_path)
    old = json.loads(c.read_text(encoding="utf-8"))
    H.call(G, "register", t, c, d, s, now=H.NOW)
    raw = c.read_text(encoding="utf-8")
    new = json.loads(raw)
    assert raw == json.dumps(new, indent=1, sort_keys=True, ensure_ascii=False)     # формат писателей проекта
    assert {k: v for k, v in new.items() if k != G.KEY} == old and G.KEY in new


def test_check_by_id_not_by_position(tmp_path):                                    # № 164: чужая строка ПОСЛЕ наших не ломает проверку
    t, c, s, d = H.reg(tmp_path)
    t.write_text(t.read_text(encoding="utf-8") + "Z9,чужая,ф,п,с,14.11.2026 15:00:00\n", encoding="utf-8")
    assert not any("S-AL" in b and "строк" in b for b in H.chk(G, t, c, d, s))


def test_check_detects_missing_extra_and_duplicate_id(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    full = t.read_text(encoding="utf-8")
    t.write_text("\n".join(ln for ln in full.splitlines() if not ln.startswith("S-ALP,")) + "\n", encoding="utf-8")
    assert H.chk(G, t, c, d, s) != []
    t.write_text(full + "S-ALO,имя,ф,п,с," + H.NOW + "\n", encoding="utf-8")
    assert H.chk(G, t, c, d, s) != []


def test_check_status_must_match_admission(tmp_path):
    t, c, s, d = H.reg(tmp_path, syn=H.SYN_NO)
    k = json.loads(c.read_text(encoding="utf-8"))
    k["S.AL.SYN"]["admitted"] = True                                                # допуск «пройден» после регистрации «не пройден»
    H.dump(c, k)
    assert H.chk(G, t, c, d, s) != []


def test_check_registered_before_syn_and_after_outputs(tmp_path):
    t, c, s, d = H.reg(tmp_path, syn=H.SYN_NO)
    k = json.loads(c.read_text(encoding="utf-8"))
    k["S.AL.SYN"]["written_at"] = "14.11.2026 16:00:00"                            # допуск позже реестра
    H.dump(c, k)
    assert any("S.AL.SYN" in b for b in H.chk(G, t, c, d, s))
    k["S.AL.SYN"]["written_at"] = H.SYN_NO["written_at"]
    H.dump(c, k)
    d.mkdir()
    (d / "al.parquet").write_bytes(b"x")                                            # прогноз записан раньше метки реестра
    old = 946684800
    H.os.utime(d / "al.parquet", (old, old))
    assert any("mtime" in b for b in H.chk(G, t, c, d, s))


def test_check_cli_reads_only(tmp_path):
    t, c, s, d = H.reg(tmp_path, syn=H.SYN_NO)
    before = H.snap(tmp_path)
    p = H.cli(["--check"], t, c, d)
    assert H.snap(tmp_path) == before and p.returncode in (0, 1) and "check" in p.stdout
