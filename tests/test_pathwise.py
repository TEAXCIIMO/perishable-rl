import numpy as np
import torch

from perish.config import INSTANCES
from perish.dp import StateSpace
from perish.env import step
from perish.heuristics import DualIndex
from perish.pathwise import StructuredPolicy, t_step


def _random_states(inst, n, rng):
    x = rng.integers(0, inst.C // (inst.m - 1) + 1, size=(n, inst.m - 1))
    pipe = rng.integers(0, inst.Qr + 1, size=(n, inst.Lr - 1))
    dow = rng.integers(0, 7, size=(n, 1))
    return np.concatenate([x, pipe, dow], 1).astype(float)


def test_torch_step_matches_numpy():
    rng = np.random.default_rng(1)
    for inst in INSTANCES.values():
        s = _random_states(inst, 3000, rng)
        r = rng.integers(0, inst.Qr + 1, 3000).astype(float)
        e = rng.integers(0, inst.Qe + 1, 3000).astype(float)
        d = rng.poisson(4, 3000).astype(float)
        z = rng.random(3000) < 0.5
        ns, cost, _ = step(inst, s, r, e, d, z)
        T = lambda a: torch.as_tensor(a)
        ns_t, cost_t, _ = t_step(inst, T(s), T(r), T(e), T(d), T(z))
        assert np.array_equal(ns, ns_t.numpy())
        assert np.array_equal(cost, cost_t.numpy())


def test_untrained_policy_is_dip_ew():
    for name in ["A", "B"]:
        inst = INSTANCES[name]
        states = StateSpace(inst).states
        for ae, ar in [(0, 1), (0, 2), (-1, 3), (2, 0)]:
            r0, e0 = DualIndex(inst, ae, ar, waste_aware=True)(states)
            with torch.no_grad():
                r1, e1 = StructuredPolicy(inst, ae, ar)(torch.as_tensor(states))
            assert np.array_equal(r0, r1.numpy()) and np.array_equal(e0, e1.numpy())


def test_gradient_flows():
    inst = INSTANCES["A"]
    torch.manual_seed(0)
    pol = StructuredPolicy(inst, 0, 1)
    s = torch.as_tensor(_random_states(inst, 64, np.random.default_rng(0)))
    total = 0.0
    for t in range(20):
        r, e = pol(s)
        s, c, _ = t_step(inst, s, r, e, torch.full((64,), 3.0), torch.zeros(64, dtype=torch.bool))
        total = total + c.mean()
    total.backward()
    g = pol.net[-1].weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
