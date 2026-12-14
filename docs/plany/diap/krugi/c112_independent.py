"""Own deterministic112 callbacks; common lifecycle infrastructure only."""
from c112_independent_book import SourceCache, central_result, control_result, score_result
from c112_independent_spec import CENTRES, CONTROLS


def callbacks(full, standard, original, descriptors):
    cache = SourceCache()
    result = {name:lambda n=name:central_result(full,n,years=range(2015,2022),cache=cache) for name in CENTRES}
    for name in CONTROLS:
        strategy = name[-2:]
        result[name] = lambda s=strategy:control_result(full,standard,original,descriptors[s])
    return result
