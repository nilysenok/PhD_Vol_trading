"""Only top nodes of parameters fixed before the current query block."""
import mpmath as mp
from real import real, evaluate
from s_digest import expression, digest


class FrozenPrefix:
    def __init__(self, expressions):
        self.roots = tuple(dict.fromkeys(map(real, expressions)))
        self.by_precision, self.top_hashes = {}, None

    def intervals(self, precision):
        mp.iv.dps = precision
        if precision not in self.by_precision:
            transient = {}
            for value in self.roots:
                evaluate(value, transient)
            self.by_precision[precision] = {value: transient[value] for value in self.roots}
        # Caller copies this mapping; query-specific nodes cannot persist.
        return self.by_precision[precision]

    def digest(self, values):
        if self.top_hashes is None:
            transient = {}
            for value in self.roots:
                expression(value, transient)
            self.top_hashes = {value: transient[value] for value in self.roots}
        ephemeral = dict(self.top_hashes)
        return digest([expression(value, ephemeral) for value in values])
