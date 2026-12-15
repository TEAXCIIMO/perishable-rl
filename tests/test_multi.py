import numpy as np
import torch

from perish.config import INSTANCES
from perish.env import step as step1
from perish.heuristics import DualIndex
from perish.multi.model import MILK, MultiInstance, sample_paths, step
from perish.multi.policy import MultiDIP


def _single_as_multi():
    """Instance B (m=4, Lr=2, delta=1, same costs as MILK) without capacity."""
    b = INSTANCES["B"].with_(C=10_000)
    mi = MultiInstance("B1", (MILK,), Lr=2, C=1e9, Kt=1e9)
    return b, mi


def _states(n, rng):
    x = rng.integers(0, 6, size=(n, 3))
    pipe = rng.integers(0, 9, size=(n, 1))
    dow = rng.integers(0, 7, size=(n, 1))
    return np.concatenate([x, pipe, dow], 1).astype(float)


def test_one_product_matches_single_model():
    b, mi = _single_as_multi()
    rng = np.random.default_rng(0)
    s = _states(4000, rng)
    r = rng.integers(0, 9, 4000).astype(float)
    e = rng.integers(0, 5, 4000).astype(float)
    d = rng.poisson(4, 4000).astype(float)
    z = rng.random(4000) < 0.5
    ns1, c1, _ = step1(b, s, r, e, d, z)
    T = torch.as_tensor
    ns2, c2, _ = step(mi, T(s), T(r)[:, None], T(e)[:, None], T(d)[:, None], T(z)[:, None])
    assert np.array_equal(ns1, ns2.numpy()) and np.array_equal(c1, c2.numpy())


def test_one_product_dip_ew_matches():
    b, mi = _single_as_multi()
    s = _states(4000, np.random.default_rng(1))
    for ae, ar in [(0, 2), (1, 1), (-1, 3)]:
        r1, e1 = DualIndex(b, ae, ar, waste_aware=True)(s)
        with torch.no_grad():
            r2, e2 = MultiDIP(mi, [ae], [ar])(torch.as_tensor(s))
        assert np.array_equal(r1, r2[:, 0].numpy()) and np.array_equal(e1, e2[:, 0].numpy())


def test_truck_limit_and_common_damage():
    from perish.multi.model import MULTI
    inst = MULTI["M3"]
    s = torch.zeros(5, inst.dim, dtype=torch.float64)
    r = torch.tensor([[8., 6., 8.]] * 5, dtype=torch.float64)
    e = torch.zeros(5, 3, dtype=torch.float64)
    ns, _, info = step(inst, s, r, e, torch.zeros(5, 3, dtype=torch.float64),
                       torch.zeros(5, 3, dtype=torch.bool))
    assert (info["reg"].sum(1) <= inst.Kt).all()
    _, Z = sample_paths(inst, 50, 10, seed=0)
    assert (Z == Z[:, :, :1]).all()            # whole truck damaged together
