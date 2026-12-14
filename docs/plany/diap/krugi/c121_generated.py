from c112_generated import enrich, synthetic_provenance as previous


def markets(cash=False):
    from c121_independent_fixtures import markets as generate
    full, standard, original, sources = generate(cash=cash)
    return full, enrich(standard), enrich(original), sources


def synthetic_provenance(full):
    return dict(previous(full),round='C121')
