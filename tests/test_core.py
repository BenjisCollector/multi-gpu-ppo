"""
Pure-numpy unit tests for the rank-agnostic PPO core (ppo_core.py).

These tests import only numpy + the project's ppo_core module. They deliberately
do NOT import torch, so they exercise the algorithm math on any machine and run
green in CI without the (heavy, GPU-oriented) torch dependency.

Run with:  pytest -q
"""

import os
import sys

import numpy as np
import pytest

# Make ppo_core importable when pytest is run from the repo root or elsewhere.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ppo_core import discounted_returns, gae_advantages, normalize  # noqa: E402


# --------------------------------------------------------------------------- #
# discounted_returns
# --------------------------------------------------------------------------- #
def test_discounted_returns_no_done():
    rewards = [1.0, 1.0, 1.0]
    dones = [False, False, False]
    gamma = 0.9
    got = discounted_returns(rewards, dones, gamma)
    # Closed form from the back:
    # r2 = 1
    # r1 = 1 + 0.9*1     = 1.9
    # r0 = 1 + 0.9*1.9   = 2.71
    expected = [2.71, 1.9, 1.0]
    np.testing.assert_allclose(got, expected, rtol=1e-7)


def test_discounted_returns_done_resets_bootstrap():
    # A done at t=1 must stop the discounted sum bleeding past the boundary.
    rewards = [1.0, 1.0, 1.0]
    dones = [False, True, False]
    gamma = 0.9
    got = discounted_returns(rewards, dones, gamma)
    # t2 = 1
    # t1 = 1 (done -> no bootstrap from t2)
    # t0 = 1 + 0.9 * 1 (t1) * (1) = 1.9
    expected = [1.9, 1.0, 1.0]
    np.testing.assert_allclose(got, expected, rtol=1e-7)


def test_discounted_returns_gamma_zero_is_identity():
    rewards = [0.5, -2.0, 3.0]
    dones = [False, False, False]
    got = discounted_returns(rewards, dones, gamma=0.0)
    np.testing.assert_allclose(got, rewards, rtol=1e-7)


def test_discounted_returns_length_mismatch_raises():
    with pytest.raises(ValueError):
        discounted_returns([1.0, 2.0], [False], gamma=0.9)


# --------------------------------------------------------------------------- #
# gae_advantages
# --------------------------------------------------------------------------- #
def test_gae_lambda_one_equals_returns_minus_value():
    # With lambda=1, GAE reduces to the discounted (bootstrapped) return minus
    # the value baseline:  A_t = R_t - V(s_t).
    rewards = [1.0, 1.0, 1.0]
    values = [0.5, 0.4, 0.3]
    dones = [False, False, False]
    gamma = 0.9
    last_value = 0.2

    adv = gae_advantages(rewards, values, dones, gamma=gamma, lam=1.0,
                         last_value=last_value)

    # Build the bootstrapped discounted return manually, then subtract value.
    returns = [0.0] * len(rewards)
    running = last_value
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running  # no done in this case
        returns[t] = running
    expected = [returns[t] - values[t] for t in range(len(rewards))]

    np.testing.assert_allclose(adv, expected, rtol=1e-6)


def test_gae_single_step_is_td_error():
    # One transition: A_0 = r + gamma*last_value*(1-done) - V(s_0).
    adv = gae_advantages([2.0], [0.5], [False], gamma=0.99, lam=0.95,
                         last_value=1.0)
    expected = 2.0 + 0.99 * 1.0 - 0.5
    np.testing.assert_allclose(adv, [expected], rtol=1e-7)


def test_gae_done_zeros_bootstrap():
    # Terminal step: the bootstrap and the recursive GAE term are both killed.
    adv = gae_advantages([2.0], [0.5], [True], gamma=0.99, lam=0.95,
                         last_value=1.0)
    expected = 2.0 - 0.5  # gamma*last_value*(1-done) == 0
    np.testing.assert_allclose(adv, [expected], rtol=1e-7)


def test_gae_length_mismatch_raises():
    with pytest.raises(ValueError):
        gae_advantages([1.0, 2.0], [0.1], [False, False], gamma=0.9, lam=0.95)


# --------------------------------------------------------------------------- #
# normalize
# --------------------------------------------------------------------------- #
def test_normalize_numpy_array_zero_mean_unit_std():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    out = normalize(x)
    assert abs(float(out.mean())) < 1e-6
    # population std of normalised output is ~1
    np.testing.assert_allclose(float(out.std()), 1.0, rtol=1e-3)


def test_normalize_python_list_matches_numpy():
    x = [1.0, 2.0, 3.0, 4.0]
    out_list = normalize(x)              # pure-python fallback path
    out_np = normalize(np.array(x))     # numpy path
    np.testing.assert_allclose(out_list, out_np, rtol=1e-6)


def test_normalize_constant_input_is_finite():
    # std == 0 -> eps guard prevents division blow-up.
    out = normalize(np.array([5.0, 5.0, 5.0]))
    assert np.all(np.isfinite(out))
