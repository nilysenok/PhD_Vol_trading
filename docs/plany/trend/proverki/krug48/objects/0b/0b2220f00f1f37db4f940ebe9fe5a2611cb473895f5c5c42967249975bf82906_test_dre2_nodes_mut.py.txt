"""E3T: мутанты `dre2_nodes` (копии модуля в scratchpad e3t, `DRE2_MUT_DIR`). Каждая проверка проходит на боевом модуле и падает на мутанте.
Мутанты: закрыто + 1 в X1 и в cfg8 (№ 164, 170); бар после 18:40 (№ 168); год 2027 пропущен (второй и первый рубеж); версия пакета не сверяется; дыра в nodes/k23 и nodes/cfg8 не ловится;
запись на диск; строка выпуска с rv (k23, cfg8); правило rv пары сдвинуто; строка d = cut берётся из сохранённых (будущий rv)."""
import pandas as pd
import pytest

from dre2_helpers import SLOW, guard  # noqa: F401

pytestmark = SLOW      # ≈ 5 мин: мутанты гоняют полный nodes_at (DRE2_SLOW=1)
from dre2_nodes_helpers import ND, SRC, caught, clean, diff_fields, eq, nodes, saved
import test_dre2_nodes_otk as OTK
import test_dre2_nodes_pit as PIT

C = "2026-11-02"       # первый торговый день месяца: переоценка cfg8 на этом d


def chk_equal_clean(cut):
    def f(mod):
        bad = diff_fields(nodes(cut, mod=mod), clean(cut))
        assert not bad, bad
    return f


def test_mut_closed_plus_one_in_x1():
    caught(chk_equal_clean(C), "dre2_nodes", [(
        "    with sec(\"x1\"):\n        x1 = FX.run_x1(cfg8, tab, states)[0]\n",
        "    with sec(\"x1\"):\n        c2 = cfg8.copy()\n        c2.loc[c2.index[-1], \"t_plus\"] = cut\n        c2.loc[c2.index[-1], \"rv\"] = 7.0\n"
        "        x1 = FX.run_x1(c2, tab, states)[0]\n        x1.loc[x1.index[-1], \"t_plus\"] = t_exp\n        x1.loc[x1.index[-1], \"rv\"] = float(\"nan\")\n")], "x1_closed_plus_1")


def test_mut_closed_plus_one_in_cfg8_block():
    caught(chk_equal_clean(C), "dre2_nodes", [(
        "    blk = F8.build_cfg8(cut, src, inp=dict(tab=tab, zmap=zmap))\n",
        "    t2 = tab.copy()\n    t2.loc[t2.index[-1], \"t_plus\"] = cut\n    t2.loc[t2.index[-1], \"rv_next\"] = 7.0\n    blk = F8.build_cfg8(cut, src, inp=dict(tab=t2, zmap=zmap))\n")], "cfg8_closed_plus_1")


def test_mut_bar_after_1840_enters_store():
    caught(PIT.chk_pit, "dre2_nodes", [("        store = FS.build_store(cut, src)\n", "        store = FS.build_store(cut + pd.Timedelta(days=3), src)\n")], "bar_after_1840")


def test_mut_bar_after_1840_enters_daily():
    caught(PIT.chk_pit, "dre2_nodes", [("fwd_k1.build_daily_sber(cut, src)", "fwd_k1.build_daily_sber(cut + pd.Timedelta(days=3), src)")], "daily_after_1840")


def test_mut_year_check_skipped():
    caught(OTK.chk_year_2027, "dre2_nodes", [("    check_years(t_exp)\n", "    pass\n")], "year_skipped")


def test_mut_year_check_without_encoder_rule():
    caught(OTK.chk_year_check_direct, "dre2_nodes", [("    if t_exp >= pd.Timestamp(FZ.YEAR + 1, 1, 1):", "    if False:")], "year_encoder_rule")


def test_mut_versions_not_compared():
    caught(OTK.chk_versions, "dre2_nodes", [("    check_versions()\n", "    pass\n")], "versions_skipped")


def test_mut_version_diff_ignored():
    caught(OTK.chk_versions, "dre2_nodes", [("    if diff or not want:", "    if False:")], "versions_diff_ignored")


def test_mut_hole_not_caught_k23(tmp_path):
    caught(lambda m: OTK.chk_hole(m, tmp_path / m.__name__, "k23"), "dre2_nodes", [("    if miss:\n        raise IO.Refusal(\"%s: нет строк", "    if False:\n        raise IO.Refusal(\"%s: нет строк")], "hole_off_k23")


def test_mut_hole_check_removed_for_cfg8_only(tmp_path):
    caught(lambda m: OTK.chk_hole(m, tmp_path / m.__name__, "cfg8"), "dre2_nodes", [(
        "    _no_holes(\"cfg8\", have, tab.index[(tab.index > end_d) & (tab.index < cut)], \"дыра между сохранёнными строками и nodes/cfg8.parquet\")\n", "")], "hole_off_cfg8")


def test_mut_write_to_disk(tmp_path):
    caught(lambda m: OTK.chk_writes_nothing(m, tmp_path / m.__name__), "dre2_nodes", [(
        "    return Nodes(cal, daily, k1,", "    k23.tail(1).drop(columns=\"rv\").to_parquet(Path(nodes_dir) / \"mut.parquet\")\n    return Nodes(cal, daily, k1,")], "write_disk")


def test_mut_issue_row_with_rv_k23():
    def f(mod):
        n = nodes("2026-11-10", mod=mod)
        assert n.k23["rv"].isna().iloc[-1] and n.cfg8["rv"].isna().iloc[-1] and n.x1["rv"].isna().iloc[-1]
    caught(f, "dre2_nodes", [("    fresh = K23.build_k23(cut, src, dates=[cut], t_next=t_exp)\n", "    fresh = K23.build_k23(cut, src, dates=[cut], t_next=t_exp).assign(rv=7.0)\n"), (
        "or pd.Timestamp(fresh[\"t_plus\"].iloc[0]) != t_exp or fresh[\"rv\"].notna().any():\n        raise IO.Refusal(\"k23", "or pd.Timestamp(fresh[\"t_plus\"].iloc[0]) != t_exp:\n        raise IO.Refusal(\"k23")], "rv_issue_k23")


def test_mut_rv_rule_shifted():
    def f(mod):
        n = clean("2026-11-10")
        ref = saved("k23")
        got = mod.rv_of_pairs(ref.drop(columns="rv"), n.k1, "date")
        assert eq(got["rv"].to_numpy(), ref["rv"].to_numpy())
    caught(f, "dre2_nodes", [("out.insert(2, \"rv\", p[\"rv\"].reindex(out[key]).to_numpy(float))", "out.insert(2, \"rv\", p[\"rv\"].shift(1).reindex(out[key]).to_numpy(float))")], "rv_rule_shift")


def test_mut_saved_row_of_day_cut_used():
    """arch_end_d = 2026-11-09 > cut: строки сохранённых файлов d ≥ cut (с будущим rv) не должны входить; при arch_end = d−1 мутант эквивалентен."""
    def f(mod):
        bad = diff_fields(nodes("2026-11-06", mod=mod, arch_end="2026-11-09"), clean("2026-11-06"))
        assert not bad, bad
    caught(f, "dre2_nodes", [("return df[(d <= end_d) & (d < cut)]", "return df[(d <= end_d) & (d <= cut)]")], "saved_le_cut")
