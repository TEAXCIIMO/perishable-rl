import numpy as np

from perish.config import INSTANCES
from perish.dp import StateSpace, TablePolicy, build_tables, outcome_probs, solve
from perish.env import sample_paths, simulate, step
from perish.heuristics import DualIndex


def _random_states(inst, n, rng):
    x = rng.integers(0, inst.C // (inst.m - 1) + 1, size=(n, inst.m - 1))
    pipe = rng.integers(0, inst.Qr + 1, size=(n, inst.Lr - 1))
    dow = rng.integers(0, 7, size=(n, 1))
    return np.concatenate([x, pipe, dow], 1).astype(float)


def test_flow_conservation_and_bounds():
    rng = np.random.default_rng(0)
    for inst in INSTANCES.values():
        s = _random_states(inst, 2000, rng)
        r = rng.integers(0, inst.Qr + 1, 2000)
        e = rng.integers(0, inst.Qe + 1, 2000)
        d = rng.poisson(4, 2000)
        z = rng.random(2000) < 0.5
        ns, cost, info = step(inst, s, r, e, d, z)
        before = s[:, : inst.m - 1].sum(1) + info["arrived"]
        after = ns[:, : inst.m - 1].sum(1)
        assert np.allclose(before, info["sold"] + info["waste"] + after)
        assert np.allclose(info["sold"] + info["lost"], d)
        assert (ns[:, : inst.m - 1].sum(1) <= inst.C).all() and (ns >= 0).all()
        assert np.allclose(ns[:, -1], (s[:, -1] + 1) % 7)
        assert np.allclose(ns[:, inst.m - 1 + inst.Lr - 2], r)      # newest pipeline slot


def test_damage_shortens_life():
    inst = INSTANCES["A"]  # m=3, Lr=2, delta=1; state (x1, x2, o1, dow)
    s = np.array([[0.0, 0.0, 5.0, 0.0]])
    ns, _, info = step(inst, s, 0, 0, 0, False)
    assert np.allclose(ns[0, :2], [0, 5])          # healthy batch: 2 days left tonight
    ns, _, info = step(inst, s, 0, 0, 0, True)
    assert np.allclose(ns[0, :2], [5, 0])          # damaged batch: 1 day left tonight


def test_state_space_roundtrip_and_probs():
    inst = INSTANCES["A"]
    sp = StateSpace(inst)
    assert np.array_equal(sp.index(sp.states), np.arange(sp.n))
    _, _, PD = outcome_probs(inst)
    assert np.allclose(PD.sum(1), 1)


def test_dp_value_matches_simulation_and_beats_heuristics():
    inst = INSTANCES["A"]
    tb = build_tables(inst)
    sol = solve(inst, tb)
    dp_pol = TablePolicy(inst, tb["space"], sol["policy"])
    # discounted cost from the empty Monday state: DP value vs. Monte Carlo
    D, Z = sample_paths(inst, 1200, 400, seed=11)
    s = np.zeros((400, inst.dim))
    disc = np.zeros(400)
    for t in range(1200):
        r, e = dp_pol(s)
        s, cost, _ = step(inst, s, r, e, D[t], Z[t])
        disc += inst.gamma ** t * cost
    v0 = sol["V"][tb["space"].index(np.zeros((1, inst.dim)))[0]]
    assert abs(disc.mean() - v0) < 3 * disc.std() / np.sqrt(400) + 0.5
    long_dp = simulate(inst, dp_pol, seed=3)["cost"]
    for ae in range(-2, 4):
        for ar in range(-2, 7):
            assert long_dp <= simulate(inst, DualIndex(inst, ae, ar, True), seed=3)["cost"] + 0.05
