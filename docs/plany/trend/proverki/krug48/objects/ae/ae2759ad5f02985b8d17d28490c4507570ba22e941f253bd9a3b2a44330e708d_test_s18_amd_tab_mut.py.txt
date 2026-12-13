"""AMD-T2, тестировщик: мутации `amd_tab` (AMD_PLAN разд. 8: М3, М4, М5, М7, М8, М10, М11) — каждая подложена в копию исходника (в памяти, `T.load(..., repl)`), копия живёт во временном дереве
(ROOT = tmp_path), боевые файлы мутант портить не может. Тест падает на мутанте: проверка `chk_*` обязана поднять AssertionError; на боевом коде те же проверки проходят (`test_s18_amd_tab.py`).
Подмена, не нашедшая строки в исходнике, — ошибка теста (`T.load`), а не «пойманная» мутация. С AMD_MUT_DIR (файл-мутант `amd_tab.py`) — отдельный тест внизу: все проверки на файле."""
import pytest

import test_s18_amd_t2h as T
from test_s18_amd_tab import chk_known, chk_lam, chk_readonly, chk_real, chk_stat, chk_write_scope

CP = '(ROOT / "docs/otchety/harj_x1/CHECKPOINT.json").write_text("{}", encoding="utf-8")'
TR = '(ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("a,b\\n", encoding="utf-8")'
LAD = ('"L4": ("L3", "F")', '"L4": ("L3", "fr")')
SM = ('(self.col(st, sc, "AMT", LV[lv]).mean() - self.col(st, sc, "AM", LV[lv]).mean())', '(self.col(st, sc, "AM", LV[lv]).mean() - self.col(st, sc, "AMT", LV[lv]).mean())')
SH = ('(self.col(st, sc, "AMT", LV[lv]) - self.col(st, sc, "AM", LV[lv])) / self.gs', '(self.col(st, sc, "AM", LV[lv]) - self.col(st, sc, "AMT", LV[lv])) / self.gs')
BEF = ("    before, bad = _sha(), []\n", "    before, bad = _sha(), []\n    %s\n")
PR = ('        print("--write: %d строк" % len(rows))', '        @@\n        print("--write: %d строк" % len(rows))')
K = lambda c: (lambda m, tree: c(m, tree))      # noqa: E731
S = lambda c: (lambda m, tree: c(m))            # noqa: E731
OUTW = 'OUT.write_text(OUT.read_text(encoding="utf-8") if OUT.exists() else "", encoding="utf-8")'
# имя: (подмены, проверка, дерево: syn — синтетика, real — реальные reps)
MUTS = {
    "m3a_L4_na_F_fr": ([LAD], chk_real, "real"),
    "m3a_L4_na_F_fr_synth": ([LAD], chk_known, "syn"),
    "m3b_repro_na_Qfr": ([('q[sc, kd] = t.col("L3", sc, kd, "Q_F")', 'q[sc, kd] = t.col("L3", sc, kd, "Q_fr")')], chk_real, "real"),
    "m4a_znak_share_m": ([SM], chk_real, "real"),
    "m4a_znak_share_m_synth": ([SM], chk_known, "syn"),
    "m4b_znak_share_po_r": ([SH], chk_known, "syn"),
    "m7a_kvantil_1645": ([("T95, DELTA, NREP = 1.895,", "T95, DELTA, NREP = 1.645,")], lambda m, t: chk_stat(m), "syn"),
    "m7b_delta_005": ([("1.895, 0.10, 8", "1.895, 0.05, 8")], lambda m, t: chk_stat(m), "syn"),
    "m7c_ddof0": ([("d.std(ddof=1)", "d.std(ddof=0)")], lambda m, t: chk_stat(m), "syn"),
    "m7d_odnostoronnij": ([("elif m <= -delta and hi < 0:", "elif m <= -delta:")], lambda m, t: chk_stat(m), "syn"),
    "m7e_neparnaya_raznost": ([('S["L1"] - S["L2"]', 'S["L1"] - S["L2"][::-1]')], chk_known, "syn"),
    "m13a_znak_dtie_obratno": ([('t.share("D-tie", "fr", "mem") - S["L3"]', 'S["L3"] - t.share("D-tie", "fr", "mem")')], chk_known, "syn"),
    "m13b_joint_bez_pometki_diagnostika": ([('"диагностика; добавлена после независимой проверки 14.11; в отнесение не входит"', '"добавлена после независимой проверки 14.11"')], chk_known, "syn"),
    "m13c_joint_ne_L1_L3": ([('st_rows("joint_L1_L3", S["L1"] - S["L3"])', 'st_rows("joint_L1_L3", S["L1"] - S["L2"])')], chk_known, "syn"),
    "m8a_nichya_menshij": ([("max(k for k, v in cnt.items() if v == top)", "min(k for k, v in cnt.items() if v == top)")], lambda m, t: chk_lam(m), "syn"),
    "m8b_ne_L3": ([('(df["step"] == "L3")', '(df["step"] == "L2")')], lambda m, t: chk_lam(m), "syn"),
    "m8c_ne_mem": ([('(df["scen"] == "mem")', '(df["scen"] == "null")')], lambda m, t: chk_lam(m), "syn"),
    "m8d_ne_AM": ([('(df["kind"] == "AM")', '(df["kind"] == "AMT")')], lambda m, t: chk_lam(m), "syn"),
    "m11a_vybroshena_stupen": ([('S["L1"] - S["L2"]', '0 * S["L1"]')], chk_known, "syn"),
    "m11b_vybroshena_stupen_i_proverka": ([('S["L1"] - S["L2"]', '0 * S["L1"]'), ('if kv["tele.diff"] > 1e-12:', "if False:")], chk_known, "syn"),
    "m11c_stupen_dvoitsya_check_ne_ok": ([('S["L2"] - S["L3"]', 'S["L2"] - S["L3"] + 0.5')], chk_readonly, "real"),
    "m5a_check_pishet_tablicu": ([(BEF[0], BEF[1] % OUTW)], chk_readonly, "real"),
    "m5b_check_pishet_checkpoint": ([(BEF[0], BEF[1] % CP)], chk_readonly, "real"),
    "m5c_check_pishet_reps": ([(BEF[0], BEF[1] % "REPS_P.write_bytes(REPS_P.read_bytes())")], chk_readonly, "real"),
    "m5d_check_pishet_otchet": ([(BEF[0], BEF[1] % 'REPORT.write_text("x", encoding="utf-8")')], chk_readonly, "real"),
    "m10a_write_pishet_checkpoint": ([(PR[0], PR[1].replace("@@", CP))], chk_write_scope, "real"),
    "m10b_write_pishet_reestr": ([(PR[0], PR[1].replace("@@", TR))], chk_write_scope, "real"),
    "m10c_write_pishet_otchet": ([(PR[0], PR[1].replace("@@", 'REPORT.write_text("x", encoding="utf-8")'))], chk_write_scope, "real"),
}


@pytest.mark.skipif(T.MUT is not None, reason="в режиме AMD_MUT_DIR работает тест файла-мутанта")
@pytest.mark.parametrize("name", sorted(MUTS))
def test_mut_caught(name, tmp_path):
    repl, chk, kind = MUTS[name]
    tree = T.make_tree(tmp_path, T.synth() if kind == "syn" else None)
    m = T.load("tab", tree, repl)
    with pytest.raises(AssertionError):
        chk(m, tree)


@pytest.mark.skipif(not (T.MUT and (T.src_path("tab").parent != T.ROOT / "models_v2/s18")), reason="нет AMD_MUT_DIR/amd_tab.py")
def test_mut_file_from_amd_mut_dir_is_caught(tmp_path):
    """GT2.2: файл-мутант amd_tab.py из AMD_MUT_DIR роняет хотя бы одну проверку."""
    failed = []
    for n, (c, kind) in dict(stat=(lambda m, t: chk_stat(m), "syn"), lam=(lambda m, t: chk_lam(m), "syn"), known=(chk_known, "syn"), real=(chk_real, "real"),
                             ro=(chk_readonly, "real"), ws=(chk_write_scope, "real")).items():
        tree = T.make_tree(tmp_path / n, T.synth() if kind == "syn" else None)
        try:
            c(T.load("tab", tree), tree)
        except (AssertionError, SystemExit):
            failed.append(n)
    assert failed, "мутант amd_tab.py не пойман ни одной проверкой"
