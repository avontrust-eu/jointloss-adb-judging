"""Finite-state identities and conditional path checks for terminal sampling."""
import itertools
import unittest

import numpy as np

from quantassess.benchmark import SCENARIOS, ST, evaluate_paths, model
from quantassess.terminal_sampling import AnnualBridge, TerminalSampler


class TerminalSamplingTests(unittest.TestCase):
    def test_proposal_preserves_all_five_expectations(self):
        for scenario in SCENARIOS:
            _, p, values = model(scenario)
            sampler = TerminalSampler(p, values)
            np.testing.assert_allclose(sampler.proposal.sum(), 1, atol=1e-14)
            self.assertTrue(np.all(sampler.proposal >= .1 * p - 1e-15))
            np.testing.assert_allclose(sampler.proposal @ (values * sampler.ratios[:, None]),
                                       p @ values, rtol=1e-13)
            np.testing.assert_array_equal(sampler.estimate(4096, 47), sampler.estimate(4096, 47))

    def test_zero_targets_and_zero_probability_states(self):
        sampler = TerminalSampler([0, 1, 0], np.zeros((3, 2)))
        np.testing.assert_array_equal(sampler.estimate(17, 8), [0, 0])
        np.testing.assert_array_equal(sampler.sample(17, 8)[0], np.ones(17))
        sampler = TerminalSampler([.8, .2], [[0, 0], [1, 0]])
        np.testing.assert_allclose(sampler.proposal, [.08, .92])

    def test_validation(self):
        for p, values in [([.5], [[1]]), ([-1, 2], [[0], [1]]),
                          ([1], [[float('nan')]]), ([1], [[-1]]), ([1], [1])]:
            with self.assertRaises(ValueError):
                TerminalSampler(p, values)
        for mass in [0, -1, 1.1, float('nan')]:
            with self.assertRaises(ValueError):
                TerminalSampler([1], [[1]], defensive_mass=mass)
        sampler = TerminalSampler([1], [[1]])
        for budget in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                sampler.sample(budget, 1)

    def test_target_weights_and_horizon(self):
        for weights in [[-1], [float("nan")], [1, 2]]:
            with self.assertRaises(ValueError):
                TerminalSampler([1], [[1]], target_weights=weights)
        sampler = TerminalSampler([.8, .2], [[0], [1]], target_weights=[0])
        np.testing.assert_allclose(sampler.proposal, [.8, .2])
        annual = np.zeros(len(ST))
        annual[0], annual[1] = .8, .2
        for years in [1, 10]:
            bridge = AnnualBridge(annual, years=years)
            paths = bridge.sample(np.ones(100, dtype=int), 9)
            self.assertEqual(paths.shape, (100, years))
            self.assertTrue(np.all(paths.sum(axis=1) > 0))
        for years in [0, 11, 1.5, True]:
            with self.assertRaises(ValueError):
                AnnualBridge(annual, years=years)

    def test_bridge_matches_enumerated_conditional_path_law(self):
        annual = np.zeros(len(ST))
        annual[0], annual[1] = .8, .2
        bridge = AnnualBridge(annual)
        target = np.ones(50000, dtype=int)
        paths = bridge.sample(target, 123)
        self.assertTrue(np.all(paths.sum(axis=1) >= 1))
        for path in itertools.product(range(2), repeat=3):
            if not any(path):
                continue
            expected = np.prod(annual[list(path)]) / (1 - .8 ** 3)
            observed = np.mean(np.all(paths == path, axis=1))
            self.assertLess(abs(observed - expected), .01)
        with self.assertRaises(ValueError):
            bridge.sample(np.array([99]), 1)

    def test_bridge_all_scenarios_preserves_terminal_states_and_weights(self):
        for scenario in SCENARIOS:
            annual, terminal, values = model(scenario)
            bridge = AnnualBridge(annual)
            np.testing.assert_allclose(bridge.terminal, terminal, rtol=1e-11, atol=1e-14)
            sampler = TerminalSampler(terminal, values)
            ids, weights = sampler.sample(1024, 917)
            paths = bridge.sample(ids, 41)
            np.testing.assert_array_equal(np.minimum(ST[paths].sum(axis=1), [4, 4, 1, 1]), ST[ids])
            np.testing.assert_array_equal(evaluate_paths(paths, values), values[ids])
            np.testing.assert_allclose((evaluate_paths(paths, values) * weights[:, None]).mean(axis=0),
                                       sampler.estimate(1024, 917))


if __name__ == '__main__':
    unittest.main()
