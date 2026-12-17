"""Deterministic839 descriptive report renderer; no readers or fixed outcomes."""

def render(tables, decisions):
    summary = tables['summary']
    text = '# Круг 839: фиксированный разбор личного NF отклика\n\n'
    text += f"Ранний допуск {int(decisions.passed.sum())}/6. Цели Г-006 этим не доказаны.\n\n"
    for name in ('L_J', 'C', 'I', 'K'):
        text += f"S лучше {name}: {int((summary.S+1.e-12 < summary[name]).sum())}/6 внешних срезов.\n\n"
    text += '''S/I — refit сверх matched личных уровней/calendar: вместе изменяются
и другие коэффициенты. I/C также включает общий refit. Это не чистые
причинные эффекты NF. S/K использует один S fit, заменяя только private
query q на прежний q0, при фактическом shared q. K не random placebo.

Private delta имеет сумму0 на active именах. При полном uncapped query
это geometric mean ratio1, но НЕ zero ordinary QLIKE scale: среднее Y/F
зависит от экспонент личных сдвигов. Разные маски/веса и cap могут добавить
изменения, однако scale эффект возможен и без них. Clipped contrast равен
clip(bS)−clip(bK), а не clip(bS−bK). Rank failure использует I_ONLY;
нулевой delta там — правило fallback, не найденный unrestricted S optimum.

Компоненты показывают только линейные gains. Общий convex cost относится
к целому выданному направлению и не распределяется по частям. Нет новой
модели без компонента, нового шага, alpha, смены знака или source выбора.
Profile/scale вычислены отдельно по origin и actual personal target-date
с исходными M17 весами: веса не перенормированы внутри группировки.

Удаления лучшего1/5 origin — описательная концентрация фиксированных
выдач, не новая прогнозная маска. daily_extremes сохраняет target mode,
число имён и различных target dates; target_extremes сохраняет все17
точных ticker/target, включая NaT. Cross-h совпадение проверяется по
личному ticker+target, а не только модальной дате. Одинаковые цели разных h относятся
к одному эпизоду, а не независимым подтверждениям. Новые episode-deletion
метрики не рассчитывались. Общие кварталы двух ветвей также не независимы.

Numerical full rank, delta нормы и ridge certificate не доказывают
экономическую идентификацию/мощность. Source updates не умножаются на17.
Borrowed/common-only группы известны утром; вклады сохраняют все17
знаменателей и не подменяют private breadth. H152_P22 не менялась.
Final/full/test2019/OOS/R22/DM не открывались. HYBRID_COMPATIBILITY_PENDING
сохраняется независимо от раннего допуска и состава этого разбора.

'''
    for name in ('summary', 'direction_cost', 'component_gain', 'profile_totals', 'source_coverage'):
        text += '\n## '+name+'\n\n```text\n'+tables[name].to_string(index=False)+'\n```\n'
    return text
