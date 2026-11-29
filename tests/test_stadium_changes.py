import numpy as np
from scipy.stats import nbinom, poisson

from analysis_stadium_changes import RATE_RATIOS, detector_paths, first_alarm, log_factors


def test_log_factors_match_count_likelihood_ratios():
    counts = np.array([0, 9, 30])
    means = np.array([3., 12., 25.])
    for dispersion in (0., .04):
        def log_pmf(mean):
            if dispersion == 0.:
                return poisson.logpmf(counts[:, None], mean)
            return nbinom.logpmf(counts[:, None], 1 / dispersion, 1 / (1 + dispersion * mean))

        expected = log_pmf(means[:, None] * RATE_RATIOS) - log_pmf(means[:, None])
        np.testing.assert_allclose(log_factors(counts, means, dispersion), expected, atol=1e-12)


def test_restart_mixture_matches_explicit_sum_at_every_look():
    counts = [22, 17, 31, 39]
    means = [24., 21., 26., 28.]
    factors = np.exp(log_factors(counts, means, .03))
    sr, fixed = map(np.exp, detector_paths(counts, means, .03))
    for end in range(1, len(counts) + 1):
        from_each_start = [factors[start:end].prod(axis=0).mean() for start in range(end)]
        np.testing.assert_allclose(sr[end - 1], sum(from_each_start))
        np.testing.assert_allclose(fixed[end - 1], from_each_start[0])


def test_first_alarm_returns_first_crossing_or_censoring_index():
    paths = np.log([[1., 20., 25.], [1., 5., 19.], [21., 2., 25.]])
    np.testing.assert_array_equal(first_alarm(paths, 20), [1, 3, 0])
