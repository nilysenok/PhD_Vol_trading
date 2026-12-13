"""AMD-T2, тестировщик: мутации `amd_doc` (AMD_PLAN разд. 8: М12 — подменённое число / «подавляет» ↔ «компенсирует» в отчёте; М5 и М10 для отчёта) — копия исходника в памяти, живёт в tmp-дереве
(`T.load`, подмена обязана найтись, иначе ошибка теста). Тест падает на мутанте: проверка `chk_*` из `test_s18_amd_doc.py` обязана поднять AssertionError; на боевом коде они проходят.
С AMD_MUT_DIR (файл-мутант `amd_doc.py`) — отдельный тест внизу."""
import pytest

import test_s18_amd_t2h as T
from test_s18_amd_doc import ALL

BEF = ("    before, bad = _sha(), []\n", "    before, bad = _sha(), []\n    @@\n")
WR = ('        REPORT.write_text(render(load()), encoding="utf-8")\n', '        REPORT.write_text(render(load()), encoding="utf-8")\n        @@\n')
# пути WATCH в `amd_doc` ошибочны (H.parents[1] = docs/, см. test_doc_watch_paths_exist) — мутанты пишут по верному пути от корня дерева
HC = '(H.parents[2] / "docs/otchety/harj_x1/CHECKPOINT.json").write_text("{}", encoding="utf-8")'
TRR = '(H.parents[2] / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("a,b\\n", encoding="utf-8")'
SHOW = ('Ожидалось, что правило «компенсирует»; факт:', 'Ожидалось, что правило «компенсирует» на 40 процентов; факт:')
VERD = ('v[pre + ".verdict"], part)', '{"подавляет": "компенсирует", "компенсирует": "подавляет"}.get(v[pre + ".verdict"], v[pre + ".verdict"]), part)')
NREP = ('r.n("in.n_rep", 0)', '"8"')


def ins(pair, code):
    return (pair[0], pair[1].replace("@@", code))


MUTS = {
    "m12a_numbers_ok_vsegda_pusto": ([('return sorted({m for m in NUM.findall(text) if m not in ok})', "return []")], "numbers"),
    "m12b_verdikt_podavlyaet_kompensiruet": ([VERD], "report"),
    "m12c_chislo_podmeneno_v_otchete": ([('return fm(100 * self.kv[k], nd) + " %"', 'return fm(100 * self.kv[k] + 1, nd) + " %"')], "report"),
    "m12d_chislo_vpisano_n_rep": ([NREP, NREP], "follows"),
    "m12d_chislo_vpisano_share_pop": ([('r.pc("in.share_pop")', '"96 %"')], "follows"),
    "m12e_chislo_v_tekste_generatora": ([SHOW], "numbers"),
    "m12g_otvet_ne_po_main": ([('ks = [c for c in CAUSES if c in main.split(" (")[0].split("+")]', 'ks = ["priznaki"]')], "answer"),
    "m12h_otvet_slovo_kompensirovala": ([('a = "эффект подавляла ступень «%s»"', 'a = "эффект компенсировала ступень «%s»"')], "answer"),
    "m12i_perva_stroka_ne_otvet": ([('L += ["**Ответ: в прежней К2 %s. %s', 'L += ["# Отчёт", "", "**Ответ: в прежней К2 %s. %s')], "report"),
    "m14a_znak_dtie_obratno_v_tekste": ([('D = share(D-tie) − share(L3) = %s g_s', 'D = share(L3) − share(D-tie) = %s g_s')], "report"),
    "m14b_joint_bez_pometki_diagnostika": ([('v["joint_L1_L3.verdict"], v["joint_L1_L3.note"])', 'v["joint_L1_L3.verdict"], "")')], "report"),
    "m12j_check_ne_sravnivaet_otchet": ([('if not REPORT.exists() or REPORT.read_text(encoding="utf-8") != text:', "if False:")], "tamper"),
    "m5a_check_pishet_otchet": ([ins(BEF, 'REPORT.write_text(REPORT.read_text(encoding="utf-8") if REPORT.exists() else "", encoding="utf-8")')], "readonly"),
    "m5b_check_pishet_tablicu": ([ins(BEF, 'TAB.write_bytes(TAB.read_bytes())')], "readonly"),
    "m5c_check_pishet_checkpoint": ([ins(BEF, HC)], "readonly"),
    "m10a_write_pishet_checkpoint": ([ins(WR, HC)], "scope"),
    "m10b_write_pishet_reestr": ([ins(WR, TRR)], "scope"),
    "m10c_write_pishet_tablicu": ([ins(WR, 'TAB.write_bytes(TAB.read_bytes())')], "scope"),
}


@pytest.mark.skipif(T.MUT is not None, reason="в режиме AMD_MUT_DIR работает тест файла-мутанта")
@pytest.mark.parametrize("name", sorted(MUTS))
def test_mut_caught(name, tmp_path):
    repl, chk = MUTS[name]
    tree = T.make_tree(tmp_path, ladder=True)
    m = T.load("doc", tree, repl)
    with pytest.raises(AssertionError):
        ALL[chk](m, tree)


@pytest.mark.skipif(not (T.MUT and T.src_path("doc").parent != T.ROOT / "models_v2/s18"), reason="нет AMD_MUT_DIR/amd_doc.py")
def test_mut_file_from_amd_mut_dir_is_caught(tmp_path):
    """GT2.2: файл-мутант amd_doc.py из AMD_MUT_DIR роняет хотя бы одну проверку."""
    failed = []
    for n, c in ALL.items():
        tree = T.make_tree(tmp_path / n, ladder=True)
        try:
            c(T.load("doc", tree), tree)
        except (AssertionError, SystemExit):
            failed.append(n)
    assert failed, "мутант amd_doc.py не пойман ни одной проверкой"
