"""Тестировщик HT, G5/G7: раздел «проверки допуска для DRe» (`dre_hist_adm.section`) — числа из ADMIT.json дословно (своё форматирование), отказ при пропавшей строке источника, только чтение.
Мутанты: число из другого ключа (DR1 вместо DRe, мир u вместо E/RV), подменённый знак/формат, пропавший отказ `_find`."""
import json
import shutil

import pytest

import s18_dre_helpers as X

AD, R = X.AD, X.ROOT
SRC = R / "docs/otchety/harj_struct/W15"
pytestmark = pytest.mark.skipif(not (SRC / "DR/ADMIT.json").exists(), reason="нет файлов допуска")


def f(x, d=3):
    return ("%.*f" % (d, x)).replace(".", ",").replace("-", "−")


@pytest.fixture(scope="module")
def sec():
    watch = [SRC / n for n in ("DR/ADMIT.json", "DR/GATES.md", "DR/REG.json", "VERIFY_STATUS.csv", "W15_MAIN.csv")]
    before = X.snap(watch)
    out = AD.section(R)
    assert X.snap(watch) == before
    return "\n".join(out)


def test_numbers_come_from_admit_json_for_dre_not_dr1(sec):
    a = json.loads((SRC / "DR/ADMIT.json").read_text(encoding="utf-8"))["result"]
    n, u, e = a["null_wdre"], a["eff_wdre"], a["effe_wdre"]
    for frag in ("по первым 5 реализациям %s %%" % f(n["b8"]), "по всем %d — %s %% (sd %s)" % (n["n_all"], f(n["mean_all"]), f(n["sd"])),
                 "доля оракула %s, R²_shape %s, к W9 %s %%" % (f(u["share_oracle"]), f(u["r2_shape"]), f(u["vs_W9_pct"])), "у DR1 в том же мире доля %s" % f(a["eff_wdr1"]["share_oracle"]),
                 "доля оракула %s, R²_shape %s (min %s), к W9 %s %%" % (f(e["share_oracle"]), f(e["r2_shape"]), f(e["r2_shape_min"]), f(e["vs_W9_pct"])),
                 "у DRr %s, у DR1 %s" % (f(a["effe_wdrr"]["share_oracle"]), f(a["effe_wdr1"]["share_oracle"])), "(доля оракула %s < 0,40" % f(u["share_oracle"])):
        assert frag in sec, frag
    assert f(a["eff_wdr1"]["share_oracle"]) != f(u["share_oracle"]) and f(a["effe_wdr1"]["share_oracle"]) != f(e["share_oracle"])    # ключи различимы


def test_admit_header_values_and_three_headings(sec):
    a = json.loads((SRC / "DR/ADMIT.json").read_text(encoding="utf-8"))
    assert "admitted = %s; fail = %s" % (a["admitted"], a["fail"] or "пусто") in sec and a["time_local"] in sec
    s = a["seeds"]
    assert "seeds нуля %d…%d, эффекта по u %d…%d, по E/RV %d…%d" % (s["null"][0], s["null"][1], s["eff"][0], s["eff"][1], s["effe"][0], s["effe"][1]) in sec
    assert [sec.index(h) for h in ("### Выполнено на DRe", "### Только для DR1", "### Для DRe не делалось")] == sorted(sec.index(h) for h in ("### Выполнено на DRe", "### Только для DR1", "### Для DRe не делалось"))


def test_verification_status_row_is_from_registry_last_row_of_team_dr(sec):
    import pandas as pd
    v = pd.read_csv(SRC / "VERIFY_STATUS.csv", comment="#")
    v = v[v["team"] == "DR"].iloc[-1]
    assert "«%s»" % v["verdict"] in sec and v["note"] in sec


def test_counts_of_dre_rows_in_w15_tables_and_reg_role(sec):
    import pandas as pd
    mn = pd.read_csv(SRC / "W15_MAIN.csv", comment="#")
    reg = json.loads((SRC / "DR/REG.json").read_text(encoding="utf-8"))["rows"]
    role = [x for x in reg if x["id"] == "W15-DRe"][0]
    assert "Строк с DRe как оцениваемым рядом в `W15_MAIN.csv`: %d (6а: %d)" % ((mn["series"] == "W15-DRe").sum(), ((mn["series"] == "W15-DRe") & (mn["block"] == "6а")).sum()) in sec
    assert "роль в REG — `%s`" % role["role"] in sec and "(строк: %d)" % (mn["base"] == "W15-DRe").sum() in sec


def test_missing_source_line_is_refused_and_source_not_touched(tmp_path):
    for rel in AD.FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(R / rel, tmp_path / rel)
    assert len(AD.section(tmp_path)) > 10
    for name in ("DR/GATES.md", "DR/CARD.md", "VERIFY_DR_BD_SV.md"):
        p = tmp_path / "docs/otchety/harj_struct/W15" / name
        keep = p.read_text(encoding="utf-8")
        p.write_text("пусто\n", encoding="utf-8")
        with pytest.raises(SystemExit):
            AD.section(tmp_path)
        p.write_text(keep, encoding="utf-8")
