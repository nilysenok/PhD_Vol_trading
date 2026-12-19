"""40 frozen rules on previously issued forecasts. Current outcomes never enter issue()."""
import numpy as np

EXPERTS = "L_J XP C_J D R F835 V837 N838 S839 S840 S841".split()


def state(data):
    u = np.log(data["L_J"])
    a = {key: np.log(v/data["L_J"]) for key, v in data.items()}
    g = np.stack([a[key] for key in EXPERTS[1:]], axis=-1)
    m = np.median(g, axis=-1)
    lo, hi = g.min(-1), g.max(-1)

    def market(x):
        return x.sum(1)[:, None]/17

    def residual(x):
        return x-market(x)

    def change(x):
        return np.vstack([np.zeros_like(x[:1]), x[1:]-x[:-1]])

    opt = a["S841"]-a["K841"]
    level = a["L841"]-a["A841"]
    age = a["S840"]-a["K840"]
    nf = a["S839"]-a["K839"]
    fields = [
        m, lo+hi, np.sign(g).mean(-1), residual(m), m-np.median(m, axis=1)[:, None],
        lo+hi-2*m, g.mean(-1)-m, (a["XP"]-a["C_J"])*np.sign(m), a["R"]-a["D"], a["T0"]-a["XP"],
        change(u), market(change(u)), residual(change(u)), change(change(u)), change(u)*change(m),
        change(hi-lo), change(abs(residual(u))), change(market(u))*residual(u),
        change(m)*np.sign(m), change(market(abs(residual(u)))),
        opt, level, age, nf, a["V838"]-a["K838"], opt*age, opt*residual(u), nf*residual(a["R"]),
        market(a["F835"])*residual(a["D"]), (a["V837"]-a["F835"])*level,
    ]
    z = np.stack(np.broadcast_arrays(*fields), axis=2)
    return np.where(abs(z) <= 1e-10, 0, np.sign(z))


def issue(x, history):
    base = x["L_J"]
    result = np.repeat(base[None], 40, axis=0)
    prior = np.ones(40)
    if not history:
        return result, prior
    current = state(x)
    past = np.concatenate([state(block) for block, _, _ in history])
    y = np.vstack([v for _, _, v in history])
    valid = y > 0
    f = np.stack([np.vstack([b[k] for b, _, _ in history]) for k in EXPERTS], axis=2)
    ratio = np.divide(y[..., None], f, out=np.ones_like(f), where=valid[..., None])
    r = ratio[..., 0]
    cost = ratio-np.log(ratio)-1
    exposure = np.zeros_like(current)
    for sign in (-1, 1):
        mask = (past == sign) & valid[..., None]
        n = mask.sum(0)
        sums = np.einsum("ti,tij->ij", r, mask)
        pool = (sums.sum(0)+170)/(n.sum(0)+170)
        scale = (sums+22*pool)/(22+n)
        result[:30] *= np.where(current == sign, scale, 1.).transpose(2, 0, 1)
        exposure += np.where(current == sign, 22/(22+n), 0.)
    prior[:30] = exposure.sum((0, 1))/np.maximum(1, (current != 0).sum((0, 1)))
    prior[30:39] = np.nan
    total = cost.sum(0)
    stress = valid & (r > 2)
    ordinary = valid & ~stress
    ranks = np.stack([(cost < cost[:, :, j, None]).sum(2) for j in range(len(EXPERTS))], axis=2)
    regrets = []
    pos = 0
    for _, _, target in history:
        part = slice(pos, pos+len(target))
        avg = cost[part].sum(0)/np.maximum(1, valid[part].sum(0))[:, None]
        regrets.append(avg-avg.min(1, keepdims=True))
        pos += len(target)
    criteria = [total, total, total, np.broadcast_to(total.mean(0), total.shape),
                ranks.sum(0)/10, np.max(regrets, axis=0),
                (cost*stress[..., None]).sum(0),
                (cost*ordinary[..., None]).sum(0), (total.sum(0)-total)/16]
    bank = np.stack([x[k] for k in EXPERTS], axis=-1)
    for j, criterion in enumerate(criteria):
        gap = criterion-criterion.min(1, keepdims=True)
        if j in (0, 5):
            weight = np.eye(len(EXPERTS))[(gap <= 1e-12).argmax(1)]
        else:
            weight = np.exp(-gap)
            weight /= weight.sum(1, keepdims=True)
        result[30+j] = 1/(weight/bank).sum(2) if j == 2 else (weight*bank).sum(2)
    p = (stress.sum()+17)/(valid.sum()+340)
    high = ((stress*r).sum(0)+3)/(stress.sum(0)+1)
    low = ((ordinary*r).sum(0)+17)/(ordinary.sum(0)+19)
    result[39] = base*(p*high+(1-p)*low)
    prior[39] = 340/(valid.sum()+340)
    return result, prior
