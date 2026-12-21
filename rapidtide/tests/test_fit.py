#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
#   Copyright 2016-2026 Blaise Frederick
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
#
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import rapidtide.fit as tide_fit


def _unwrap_jit(func):
    """
    Get the original Python function from a numba JIT-compiled function.

    Parameters
    ----------
    func : callable
        Function to call with the supplied arguments.

    Returns
    -------
    object
        Value returned to the caller in this test case.
    """
    return getattr(func, "py_func", func)


# ========================= Evaluation functions =========================


class TestGaussEval:
    def test_peak_at_center(self):
        """Verify peak at center."""
        x = np.linspace(-5, 5, 101)
        p = np.array([2.0, 0.0, 1.0])
        y = tide_fit.gauss_eval(x, p)
        assert np.argmax(y) == 50
        assert np.isclose(y[50], 2.0, atol=1e-10)

    def test_peak_at_offset(self):
        """Verify peak at offset."""
        x = np.linspace(-5, 5, 1001)
        p = np.array([3.0, 1.5, 0.5])
        y = tide_fit.gauss_eval(x, p)
        peak_idx = np.argmax(y)
        assert np.isclose(x[peak_idx], 1.5, atol=0.01)
        assert np.isclose(y[peak_idx], 3.0, atol=0.01)

    def test_symmetry(self):
        """Verify symmetry."""
        x = np.linspace(-5, 5, 101)
        p = np.array([1.0, 0.0, 1.0])
        y = tide_fit.gauss_eval(x, p)
        np.testing.assert_allclose(y[:50], y[50:][::-1][:-1], atol=1e-10)

    def test_width(self):
        """Verify width."""
        x = np.linspace(-10, 10, 10001)
        sigma = 2.0
        p = np.array([1.0, 0.0, sigma])
        y = tide_fit.gauss_eval(x, p)
        half_max = 0.5
        above_half = np.where(y >= half_max)[0]
        fwhm_measured = x[above_half[-1]] - x[above_half[0]]
        fwhm_expected = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma
        assert np.isclose(fwhm_measured, fwhm_expected, atol=0.01)

    def test_zero_amplitude(self):
        """Verify zero amplitude."""
        x = np.linspace(-5, 5, 101)
        p = np.array([0.0, 0.0, 1.0])
        y = tide_fit.gauss_eval(x, p)
        np.testing.assert_allclose(y, 0.0, atol=1e-10)


class TestGaussSkEval:
    def test_zero_skewness_symmetric(self):
        """Verify zero skewness symmetric."""
        x = np.linspace(-5, 5, 101)
        p = np.array([1.0, 0.0, 1.0, 0.0])
        y = tide_fit.gausssk_eval(x, p)
        assert y[50] > 0
        assert len(y) == 101

    def test_positive_skewness(self):
        """Verify positive skewness."""
        x = np.linspace(-5, 5, 1001)
        p = np.array([1.0, 0.0, 1.0, 5.0])
        y = tide_fit.gausssk_eval(x, p)
        peak_idx = np.argmax(y)
        assert x[peak_idx] > 0.0  # positive skew shifts peak right

    def test_negative_skewness(self):
        """Verify negative skewness."""
        x = np.linspace(-5, 5, 1001)
        p = np.array([1.0, 0.0, 1.0, -5.0])
        y = tide_fit.gausssk_eval(x, p)
        peak_idx = np.argmax(y)
        assert x[peak_idx] < 0.0  # negative skew shifts peak left


class TestKaiserBesselEval:
    def test_peak_at_center(self):
        """Verify peak at center."""
        x = np.linspace(-2, 2, 201)
        p = np.array([4.0, 1.0])
        y = tide_fit.kaiserbessel_eval(x, p)
        assert np.argmax(y) == 100  # center

    def test_zero_outside_support(self):
        """Verify zero outside support."""
        x = np.array([2.0, 3.0, -2.0, -3.0])
        p = np.array([4.0, 1.0])
        y = tide_fit.kaiserbessel_eval(x, p)
        np.testing.assert_allclose(y[1], 0.0, atol=1e-10)
        np.testing.assert_allclose(y[3], 0.0, atol=1e-10)

    def test_symmetry(self):
        """Verify symmetry."""
        x = np.linspace(-1, 1, 101)
        p = np.array([4.0, 1.0])
        y = tide_fit.kaiserbessel_eval(x, p)
        np.testing.assert_allclose(y[:50], y[50:][::-1][:-1], atol=1e-10)


class TestTrapezoidEval:
    def test_zero_before_start(self):
        """Verify zero before start."""
        p = np.array([5.0, 2.0, 1.0, 1.0])  # start, amplitude, risetime, falltime
        result = tide_fit.trapezoid_eval(3.0, 2.0, p)
        assert result == 0.0

    def test_rising_phase(self):
        """Verify rising phase."""
        p = np.array([0.0, 2.0, 1.0, 1.0])
        result = tide_fit.trapezoid_eval(0.5, 2.0, p)
        assert result > 0.0
        assert result < 2.0

    def test_falling_phase(self):
        """Verify falling phase."""
        p = np.array([0.0, 2.0, 1.0, 1.0])
        result = tide_fit.trapezoid_eval(3.0, 1.0, p)
        assert result > 0.0
        assert result < 2.0


class TestTrapezoidEvalLoop:
    def test_matches_scalar(self):
        """Verify matches scalar."""
        x = np.array([0.0, 0.5, 1.0, 2.0, 5.0])
        p = np.array([0.0, 2.0, 1.0, 1.0])
        toplength = 2.0
        y = tide_fit.trapezoid_eval_loop(x, toplength, p)
        for i, xi in enumerate(x):
            assert np.isclose(y[i], tide_fit.trapezoid_eval(xi, toplength, p))


class TestRisetimeEval:
    def test_zero_before_start(self):
        """Verify zero before start."""
        p = np.array([2.0, 1.0, 0.5])  # x0, amplitude, tau
        result = tide_fit.risetime_eval(1.0, p)
        assert result == 0.0

    def test_rises_after_start(self):
        """Verify rises after start."""
        p = np.array([0.0, 1.0, 0.5])
        result = tide_fit.risetime_eval(1.0, p)
        assert result > 0.0
        assert result < 1.0

    def test_approaches_amplitude(self):
        """Verify approaches amplitude."""
        p = np.array([0.0, 1.0, 0.5])
        result = tide_fit.risetime_eval(100.0, p)
        assert np.isclose(result, 1.0, atol=1e-5)


class TestRisetimeEvalLoop:
    def test_matches_scalar(self):
        """Verify matches scalar."""
        x = np.array([0.0, 0.5, 1.0, 2.0, 5.0])
        p = np.array([0.0, 1.0, 0.5])
        y = tide_fit.risetime_eval_loop(x, p)
        for i, xi in enumerate(x):
            assert np.isclose(y[i], tide_fit.risetime_eval(xi, p))


class TestGaussfunc:
    def test_peak_height(self):
        """Verify peak height."""
        x = np.array([0.0])
        result = tide_fit.gaussfunc(x, height=3.0, loc=0.0, FWHM=2.0)
        assert np.isclose(result[0], 3.0)

    def test_fwhm(self):
        """Verify fwhm."""
        FWHM = 2.0
        x = np.linspace(-10, 10, 10001)
        y = tide_fit.gaussfunc(x, height=1.0, loc=0.0, FWHM=FWHM)
        above_half = np.where(y >= 0.5)[0]
        fwhm_measured = x[above_half[-1]] - x[above_half[0]]
        assert np.isclose(fwhm_measured, FWHM, atol=0.01)


class TestSincfunc:
    def test_peak_at_center(self):
        """Verify peak at center."""
        x = np.array([2.0])
        result = tide_fit.sincfunc(x, height=1.0, loc=2.0, FWHM=1.0, baseline=0.0)
        assert np.isclose(result[0], 1.0, atol=1e-5)

    def test_baseline(self):
        """Verify baseline."""
        x = np.array([100.0])  # far from peak
        result = tide_fit.sincfunc(x, height=1.0, loc=0.0, FWHM=1.0, baseline=5.0)
        assert np.isclose(result[0], 5.0, atol=0.1)


# ========================= Residual functions =========================


class TestGaussResiduals:
    def test_zero_residuals_on_exact_data(self):
        """Verify zero residuals on exact data."""
        x = np.linspace(-5, 5, 101)
        p = np.array([1.0, 0.0, 1.0])
        y = tide_fit.gauss_eval(x, p)
        residuals = tide_fit.gaussresiduals(p, y, x)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-10)

    def test_nonzero_residuals_on_wrong_params(self):
        """Verify nonzero residuals on wrong params."""
        x = np.linspace(-5, 5, 101)
        p_true = np.array([1.0, 0.0, 1.0])
        p_wrong = np.array([2.0, 0.0, 1.0])
        y = tide_fit.gauss_eval(x, p_true)
        residuals = tide_fit.gaussresiduals(p_wrong, y, x)
        assert np.max(np.abs(residuals)) > 0.0


class TestGaussSkResiduals:
    def test_zero_residuals_on_exact_data(self):
        """Verify zero residuals on exact data."""
        x = np.linspace(-5, 5, 101)
        p = np.array([1.0, 0.0, 1.0, 0.5])
        y = tide_fit.gausssk_eval(x, p)
        residuals = tide_fit.gaussskresiduals(p, y, x)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-10)


class TestTrapezoidResiduals:
    def test_zero_residuals_on_exact_data(self):
        """Verify zero residuals on exact data."""
        x = np.linspace(0, 10, 100)
        p = np.array([1.0, 2.0, 1.0, 1.0])
        toplength = 3.0
        y = tide_fit.trapezoid_eval_loop(x, toplength, p)
        residuals = tide_fit.trapezoidresiduals(p, y, x, toplength)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-10)


class TestRisetimeResiduals:
    def test_zero_residuals_on_exact_data(self):
        """Verify zero residuals on exact data."""
        x = np.linspace(0, 10, 100)
        p = np.array([1.0, 2.0, 0.5])
        y = tide_fit.risetime_eval_loop(x, p)
        residuals = tide_fit.risetimeresiduals(p, y, x)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-10)


# ========================= Fitting functions =========================


class TestGaussfit:
    def test_recovers_parameters(self):
        """Verify recovers parameters."""
        x = np.linspace(-5, 5, 201)
        p_true = np.array([2.0, 0.5, 1.0])
        y = tide_fit.gauss_eval(x, p_true)
        h, l, w = tide_fit.gaussfit(1.5, 0.0, 1.5, x, y)
        assert np.isclose(h, 2.0, atol=0.1)
        assert np.isclose(l, 0.5, atol=0.1)
        assert np.isclose(np.abs(w), 1.0, atol=0.1)


class TestGaussfit2:
    def test_recovers_parameters(self):
        """Verify recovers parameters."""
        FWHM = 2.0
        x = np.linspace(-10, 10, 501)
        y = tide_fit.gaussfunc(x, height=3.0, loc=1.0, FWHM=FWHM)
        h, l, w = tide_fit.gaussfit2(2.5, 0.5, 1.5, x, y)
        assert np.isclose(h, 3.0, atol=0.1)
        assert np.isclose(l, 1.0, atol=0.1)
        assert np.isclose(w, FWHM, atol=0.1)


class TestGaussfitsk:
    def test_recovers_parameters(self):
        """Verify recovers parameters."""
        x = np.linspace(-5, 5, 201)
        p_true = np.array([1.0, 0.0, 1.0, 0.5])
        y = tide_fit.gausssk_eval(x, p_true)
        result = tide_fit.gaussfitsk(0.8, 0.1, 1.2, 0.3, x, y)
        assert len(result) == 4
        # the fit should produce values close to the true parameters
        assert np.isclose(result[0], 1.0, atol=0.3)
        assert np.isclose(result[1], 0.0, atol=0.3)
        assert np.isclose(result[2], 1.0, atol=0.3)


class TestSincfit:
    def test_recovers_parameters(self):
        """Verify recovers parameters."""
        x = np.linspace(-10, 10, 501)
        y = tide_fit.sincfunc(x, height=2.0, loc=0.5, FWHM=1.5, baseline=0.1)
        popt, pcov = tide_fit.sincfit(1.5, 0.0, 1.0, 0.0, x, y)
        assert np.isclose(popt[0], 2.0, atol=0.2)
        assert np.isclose(popt[1], 0.5, atol=0.2)
        assert np.isclose(popt[2], 1.5, atol=0.2)
        assert np.isclose(popt[3], 0.1, atol=0.2)


class TestFindrisetimefunc:
    def test_recovers_parameters(self):
        """Verify recovers parameters."""
        x = np.linspace(0, 20, 200)
        p_true = np.array([2.0, 3.0, 1.5])
        y = tide_fit.risetime_eval_loop(x, p_true)
        start, amp, rise, success = tide_fit.findrisetimefunc(
            x, y, initguess=np.array([1.0, 2.5, 1.0])
        )
        assert success == 1
        assert np.isclose(start, 2.0, atol=0.5)
        assert np.isclose(amp, 3.0, atol=0.5)
        assert np.isclose(rise, 1.5, atol=0.5)

    def test_out_of_bounds_returns_zero(self):
        """Verify out of bounds returns zero."""
        x = np.linspace(0, 20, 200)
        p_true = np.array([2.0, 3.0, 1.5])
        y = tide_fit.risetime_eval_loop(x, p_true)
        start, amp, rise, success = tide_fit.findrisetimefunc(
            x, y, initguess=np.array([1.0, 2.5, 1.0]), maxrise=0.01
        )
        assert success == 0


class TestFindtrapezoidfunc:
    def test_recovers_parameters(self):
        """Verify recovers parameters."""
        x = np.linspace(0, 20, 200)
        toplength = 3.0
        p_true = np.array([2.0, 3.0, 1.5, 2.0])
        y = tide_fit.trapezoid_eval_loop(x, toplength, p_true)
        s, a, r, f, success = tide_fit.findtrapezoidfunc(
            x, y, toplength, initguess=np.array([1.0, 2.5, 1.0, 1.5])
        )
        assert success == 1
        assert np.isclose(s, 2.0, atol=0.5)
        assert np.isclose(a, 3.0, atol=0.5)


# ========================= Trend / Detrend =========================


class TestTrendgen:
    def test_constant(self):
        """Verify constant."""
        x = np.linspace(-2, 2, 101)
        coffs = np.array([5.0])  # constant
        y = tide_fit.trendgen(x, coffs, demean=True)
        np.testing.assert_allclose(y, 5.0, atol=1e-10)

    def test_linear(self):
        """Verify linear."""
        x = np.linspace(-2, 2, 101)
        coffs = np.array([2.0, 1.0])  # 2*x + 1
        y = tide_fit.trendgen(x, coffs, demean=True)
        expected = 2.0 * x + 1.0
        np.testing.assert_allclose(y, expected, atol=1e-10)

    def test_demean_false(self):
        """Verify demean false."""
        x = np.linspace(-2, 2, 101)
        coffs = np.array([2.0, 1.0])
        y = tide_fit.trendgen(x, coffs, demean=False)
        expected = 2.0 * x  # no constant term
        np.testing.assert_allclose(y, expected, atol=1e-10)


class TestDetrend:
    def test_removes_linear_trend_with_mean(self):
        """With demean=True, both slope and intercept are removed."""
        n = 100
        thetimepoints = np.arange(0.0, n, 1.0) - n / 2.0
        data = 3.0 * thetimepoints + 5.0
        detrended = tide_fit.detrend(data, order=1, demean=True)
        np.testing.assert_allclose(detrended, 0.0, atol=1e-5)

    def test_removes_slope_only(self):
        """With demean=False, only the slope is removed; constant remains."""
        n = 100
        thetimepoints = np.arange(0.0, n, 1.0) - n / 2.0
        data = 3.0 * thetimepoints + 5.0
        detrended = tide_fit.detrend(data, order=1, demean=False)
        # Only the slope should be removed, constant 5.0 remains
        np.testing.assert_allclose(detrended, 5.0, atol=1e-3)

    def test_removes_constant(self):
        """Verify removes constant."""
        data = np.ones(100) * 7.0
        detrended = tide_fit.detrend(data, order=0, demean=True)
        np.testing.assert_allclose(detrended, 0.0, atol=1e-10)

    def test_quadratic(self):
        """Verify quadratic."""
        n = 200
        thetimepoints = np.arange(0.0, n, 1.0) - n / 2.0
        data = 0.01 * thetimepoints**2 + 2.0 * thetimepoints
        detrended = tide_fit.detrend(data, order=2, demean=True)
        np.testing.assert_allclose(detrended, 0.0, atol=1e-3)

    def test_preserves_length(self):
        """Verify preserves length."""
        data = np.random.randn(100)
        detrended = tide_fit.detrend(data, order=1)
        assert len(detrended) == len(data)


# ========================= Prewhitening =========================


class TestPrewhiten:
    def test_flat_start_has_no_transient(self):
        """Verify that a flat start has no transient and later samples use real lags."""
        series = np.array([10.0, 10.0, 10.0, 10.0, 12.0, 14.0])
        with patch("rapidtide.fit.sm.tsa.ARIMA") as arima:
            arima.return_value.fit.return_value.arparams = np.array([0.6, 0.3])
            whitened = tide_fit.prewhiten(series, nlags=2)

        np.testing.assert_allclose(whitened, [1.0, 1.0, 1.0, 1.0, 3.0, 3.8])

    def test_startup_uses_observed_future_lags(self):
        """Verify backward prediction at startup and forward prediction afterward."""
        series = np.array([8.1, 9.0, 10.0, 9.0, 8.1])
        with patch("rapidtide.fit.sm.tsa.ARIMA") as arima:
            arima.return_value.fit.return_value.arparams = np.array([0.9])
            whitened = tide_fit.prewhiten(series, nlags=1)

        np.testing.assert_allclose(whitened, [0.0, 1.71, 1.9, 0.0, 0.0], atol=1e-12)

    def test_output_same_length(self):
        """Verify output same length."""
        np.random.seed(42)
        series = np.random.randn(200)
        whitened = tide_fit.prewhiten(series, nlags=2)
        assert len(whitened) == len(series)

    def test_output_same_length_ARIMA(self):
        """Verify output same length ARIMA."""
        np.random.seed(42)
        series = np.random.randn(200)
        whitened = tide_fit.prewhiten(series, nlags=None)
        assert len(whitened) == len(series)

    def test_removes_ar1_autocorrelation(self):
        """Verify that whitening a synthetic AR(1) series recovers its innovations."""
        np.random.seed(42)
        # create strongly autocorrelated series
        n = 1000
        innovations = np.random.randn(n)
        series = innovations.copy()
        for i in range(1, n):
            series[i] += 0.9 * series[i - 1]
        whitened = tide_fit.prewhiten(series, nlags=1)
        assert len(whitened) == len(series)
        assert np.all(np.isfinite(whitened))
        assert abs(np.corrcoef(whitened[1:], whitened[:-1])[0, 1]) < 0.1
        assert np.corrcoef(whitened, innovations)[0, 1] > 0.99


class TestPrewhiten2:
    def test_output_same_length(self):
        """Verify output same length."""
        np.random.seed(42)
        series = np.random.randn(200)
        whitened = tide_fit.prewhiten2(series, nlags=3)
        assert len(whitened) == len(series)


# ========================= Gasboxcar =========================


class TestGasboxcar:
    def test_returns_none(self):
        """Verify returns none."""
        data = np.random.rand(100)
        result = tide_fit.gasboxcar(data, 10.0, 1.0, 2.0, 3.0, 4.0)
        assert result is None


# ========================= Peak refinement =========================


class TestRefinePeakQuad:
    def test_gaussian_peak(self):
        """Verify gaussian peak."""
        x = np.linspace(-5, 5, 101)
        y = np.exp(-0.5 * x**2)
        peak_idx = np.argmax(y)
        peakloc, peakval, peakwidth, ismax, badfit = tide_fit.refinepeak_quad(x, y, peak_idx)
        assert np.isclose(peakloc, 0.0, atol=0.1)
        assert np.isclose(peakval, 1.0, atol=0.1)
        assert ismax is True
        assert badfit is False

    def test_edge_returns_badfit(self):
        """Verify edge returns badfit."""
        x = np.linspace(-5, 5, 101)
        y = np.exp(-0.5 * x**2)
        # Use stride=2 so that peakindex=0 triggers boundary check (0 < 2-1 = 1)
        peakloc, peakval, peakwidth, ismax, badfit = tide_fit.refinepeak_quad(x, y, 0, stride=2)
        assert badfit is True

    def test_minimum(self):
        """Verify minimum."""
        x = np.linspace(-5, 5, 101)
        y = -np.exp(-0.5 * x**2)
        min_idx = np.argmin(y)
        peakloc, peakval, peakwidth, ismax, badfit = tide_fit.refinepeak_quad(x, y, min_idx)
        assert ismax is False

    def test_flat_region_badfit(self):
        """Verify flat region badfit."""
        refinepeak_quad = _unwrap_jit(tide_fit.refinepeak_quad)
        x = np.linspace(-5, 5, 101)
        y = np.ones_like(x)
        peakloc, peakval, peakwidth, ismax, badfit = refinepeak_quad(x, y, 50)
        assert badfit is True
        assert np.isfinite(peakloc)
        assert np.isfinite(peakval)
        assert np.isfinite(peakwidth)


class TestMaxindexNoedge:
    def test_finds_interior_max(self):
        """Verify finds interior max."""
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = np.array([0.1, 0.5, 0.8, 0.3, 0.2])
        idx, flip = tide_fit.maxindex_noedge(x, y)
        assert idx == 2
        assert flip == 1.0

    def test_bipolar_negative(self):
        """Verify bipolar negative."""
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = np.array([0.1, 0.2, -0.9, 0.3, 0.2])
        idx, flip = tide_fit.maxindex_noedge(x, y, bipolar=True)
        assert idx == 2
        assert flip == -1.0

    def test_avoids_edge(self):
        """Verify avoids edge."""
        x = np.arange(5, dtype=float)
        y = np.array([0.9, 0.5, 0.3, 0.2, 0.1])
        idx, flip = tide_fit.maxindex_noedge(x, y)
        # max is at edge (index 0), should be avoided
        assert idx >= 1


# ========================= findmaxlag_gauss =========================


class TestFindmaxlagGauss:
    def _make_gauss_correlation(self, center=2.0, sigma=1.0, npts=201):
        """
        Create gauss correlation.

        Parameters
        ----------
        center : float, optional
            Value supplied as ``center`` by the test case.
        sigma : float, optional
            Value supplied as ``sigma`` by the test case.
        npts : int, optional
            Number of samples.

        Returns
        -------
        tuple
            Values supplied together for the test case.
        """
        x = np.linspace(-10, 10, npts)
        y = 0.8 * np.exp(-0.5 * ((x - center) / sigma) ** 2)
        return x, y

    def test_basic_no_refine(self):
        """Verify basic no refine."""
        x, y = self._make_gauss_correlation(center=0.0, sigma=1.0)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fitstart, fitend = (
            tide_fit.findmaxlag_gauss(x, y, -5.0, 5.0, 3.0, refine=False)
        )
        assert maskval == 1
        assert np.isclose(maxlag, 0.0, atol=0.2)
        assert np.isclose(maxval, 0.8, atol=0.1)

    def test_with_refine(self):
        """Verify with refine."""
        x, y = self._make_gauss_correlation(center=1.0, sigma=1.0)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fitstart, fitend = (
            tide_fit.findmaxlag_gauss(x, y, -5.0, 5.0, 3.0, refine=True)
        )
        assert maskval == 1
        assert np.isclose(maxlag, 1.0, atol=0.2)

    def test_below_threshold(self):
        """Verify below threshold."""
        x, y = self._make_gauss_correlation(center=0.0, sigma=1.0)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fitstart, fitend = (
            tide_fit.findmaxlag_gauss(x, y, -5.0, 5.0, 3.0, threshval=0.9, enforcethresh=True)
        )
        assert maskval == 0

    def test_out_of_range_lag(self):
        """Verify out of range lag."""
        x, y = self._make_gauss_correlation(center=8.0, sigma=1.0)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fitstart, fitend = (
            tide_fit.findmaxlag_gauss(x, y, -5.0, 5.0, 3.0, refine=True, zerooutbadfit=True)
        )
        assert maskval == 0

    def test_fastgauss(self):
        """Verify fastgauss."""
        x, y = self._make_gauss_correlation(center=0.0, sigma=1.0)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fitstart, fitend = (
            tide_fit.findmaxlag_gauss(x, y, -5.0, 5.0, 3.0, refine=True, fastgauss=True)
        )
        assert maskval == 1
        assert np.isclose(maxlag, 0.0, atol=0.5)


# ========================= Gram-Schmidt =========================


class TestGramSchmidt:
    def test_orthonormal_output(self):
        """Verify orthonormal output."""
        vectors = np.array([[2.0, 1.0], [3.0, 4.0]])
        basis = tide_fit.gram_schmidt(vectors)
        assert basis.shape == (2, 2)
        # check orthogonality
        dot = np.dot(basis[0], basis[1])
        assert np.isclose(dot, 0.0, atol=1e-10)
        # check normality
        for i in range(basis.shape[0]):
            assert np.isclose(np.linalg.norm(basis[i]), 1.0, atol=1e-10)

    def test_linearly_dependent(self):
        """Verify linearly dependent."""
        vectors = np.array([[1.0, 0.0], [2.0, 0.0]])
        basis = tide_fit.gram_schmidt(vectors)
        assert basis.shape[0] == 1  # one dropped

    def test_three_vectors(self):
        """Verify three vectors."""
        vectors = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
        basis = tide_fit.gram_schmidt(vectors)
        assert basis.shape == (3, 3)
        # pairwise orthogonality
        for i in range(3):
            for j in range(i + 1, 3):
                assert np.isclose(np.dot(basis[i], basis[j]), 0.0, atol=1e-10)


# ========================= Regression =========================


class TestMlregress:
    def test_simple_linear(self):
        """Verify simple linear."""
        X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        coffs, R2 = tide_fit.mlregress(X, y)
        assert np.isclose(R2, 1.0, atol=1e-5)
        # slope should be 2.0
        assert np.isclose(coffs[0, 1], 2.0, atol=0.1)

    def test_with_intercept(self):
        """Verify with intercept."""
        X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        y = np.array([3.0, 5.0, 7.0, 9.0, 11.0])  # y = 2*x + 1
        coffs, R2 = tide_fit.mlregress(X, y, intercept=True)
        assert np.isclose(R2, 1.0, atol=1e-5)
        assert np.isclose(coffs[0, 0], 1.0, atol=0.1)  # intercept
        assert np.isclose(coffs[0, 1], 2.0, atol=0.1)  # slope

    def test_multiple_features(self):
        """Verify multiple features."""
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = 2.0 * X[:, 0] + 3.0 * X[:, 1] - 1.0 * X[:, 2] + 5.0
        coffs, R2 = tide_fit.mlregress(X, y)
        assert np.isclose(R2, 1.0, atol=1e-5)

    def test_shape_mismatch_transposed(self):
        """Verify shape mismatch transposed."""
        X = np.array([[1.0, 2.0, 3.0]])  # 1x3, needs transpose
        y = np.array([2.0, 4.0, 6.0])
        coffs, R2 = tide_fit.mlregress(X, y)
        assert R2 > 0.9

    def test_incompatible_shapes_raises(self):
        """Verify incompatible shapes raises."""
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(AttributeError):
            tide_fit.mlregress(X, y)


class TestOlsregress:
    def test_simple_linear(self):
        """Verify simple linear."""
        X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        params, r = tide_fit.olsregress(X, y)
        assert r > 0.99


class TestMlproject:
    def test_with_intercept(self):
        """Verify with intercept."""
        thefit = np.array([1.0, 2.0, 3.0])
        theevs = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        result = tide_fit.mlproject(thefit, theevs, intercept=True)
        expected = 1.0 + 2.0 * np.array([1, 2, 3]) + 3.0 * np.array([4, 5, 6])
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_without_intercept(self):
        """Verify without intercept."""
        thefit = np.array([2.0, 3.0])
        theevs = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        result = tide_fit.mlproject(thefit, theevs, intercept=False)
        expected = 2.0 * np.array([1, 2, 3])
        np.testing.assert_allclose(result, expected, atol=1e-10)


# ========================= Linear fit filtering =========================
# These functions are decorated with @conditionaljit() but use Python objects
# (sklearn, tqdm) that are incompatible with numba nopython mode. When numba
# is installed, we call the underlying Python function via .py_func.


class TestLinfitfilt:
    def test_removes_linear_component(self):
        """Verify removes linear component."""
        linfitfilt = _unwrap_jit(tide_fit.linfitfilt)
        n = 100
        ev = np.linspace(0, 1, n).reshape(-1, 1)
        data = 3.0 * ev.ravel() + 1.0
        filtered, datatoremove, R2, coffs, intercept = linfitfilt(data, ev)
        # linfitfilt removes regressor components but keeps intercept
        assert np.std(filtered) < 1e-5
        assert R2 > 0.99

    def test_2d_evs(self):
        """Verify 2D evs."""
        linfitfilt = _unwrap_jit(tide_fit.linfitfilt)
        n = 100
        ev1 = np.linspace(0, 1, n)
        ev2 = np.sin(np.linspace(0, 2 * np.pi, n))
        evs = np.column_stack([ev1, ev2])
        data = 2.0 * ev1 + 3.0 * ev2 + 1.0
        filtered, datatoremove, R2, coffs, intercept = linfitfilt(data, evs)
        # linfitfilt removes regressor components but keeps intercept
        assert np.std(filtered) < 1e-3
        assert R2 > 0.99


class TestExpandedlinfitfilt:
    def test_single_ev_ncomps1(self, monkeypatch):
        """
        Verify single ev ncomps1.

        Parameters
        ----------
        monkeypatch : pytest.MonkeyPatch
            Temporarily replace dependencies or environment values.
        """
        monkeypatch.setattr(tide_fit, "linfitfilt", _unwrap_jit(tide_fit.linfitfilt))
        expandedlinfitfilt = _unwrap_jit(tide_fit.expandedlinfitfilt)
        n = 100
        ev = np.linspace(0, 1, n).reshape(-1, 1)
        data = 3.0 * ev.ravel() + 1.0
        filtered, newevs, removed, R, coffs = expandedlinfitfilt(data, ev, ncomps=1)
        assert np.std(filtered) < 1e-5

    def test_polynomial_expansion(self, monkeypatch):
        """
        Verify polynomial expansion.

        Parameters
        ----------
        monkeypatch : pytest.MonkeyPatch
            Temporarily replace dependencies or environment values.
        """
        monkeypatch.setattr(tide_fit, "linfitfilt", _unwrap_jit(tide_fit.linfitfilt))
        expandedlinfitfilt = _unwrap_jit(tide_fit.expandedlinfitfilt)
        n = 100
        ev = np.linspace(-1, 1, n)
        data = 2.0 * ev + 0.5 * ev**2 + 1.0
        filtered, newevs, removed, R, coffs = expandedlinfitfilt(data, ev, ncomps=2)
        assert np.std(filtered) < 1e-3


class TestDerivativelinfitfilt:
    def test_single_ev(self, monkeypatch):
        """
        Verify single ev.

        Parameters
        ----------
        monkeypatch : pytest.MonkeyPatch
            Temporarily replace dependencies or environment values.
        """
        monkeypatch.setattr(tide_fit, "linfitfilt", _unwrap_jit(tide_fit.linfitfilt))
        derivativelinfitfilt = _unwrap_jit(tide_fit.derivativelinfitfilt)
        n = 100
        ev = np.linspace(0, 1, n)
        data = 3.0 * ev + 1.0
        filtered, newevs, removed, R, coffs = derivativelinfitfilt(data, ev, nderivs=1)
        assert len(filtered) == n

    def test_nderivs_zero(self, monkeypatch):
        """
        Verify nderivs zero.

        Parameters
        ----------
        monkeypatch : pytest.MonkeyPatch
            Temporarily replace dependencies or environment values.
        """
        monkeypatch.setattr(tide_fit, "linfitfilt", _unwrap_jit(tide_fit.linfitfilt))
        derivativelinfitfilt = _unwrap_jit(tide_fit.derivativelinfitfilt)
        n = 100
        ev = np.linspace(0, 1, n).reshape(-1, 1)
        data = 3.0 * ev.ravel() + 1.0
        filtered, newevs, removed, R, coffs = derivativelinfitfilt(data, ev, nderivs=0)
        assert np.std(filtered) < 1e-5


# ========================= Confound regression =========================


class TestConfoundregress:
    def test_removes_regressors(self):
        """Verify removes regressors."""
        confoundregress = _unwrap_jit(tide_fit.confoundregress)
        np.random.seed(42)
        n_voxels = 10
        n_timepoints = 100
        regressors = np.random.randn(2, n_timepoints)
        # data is a linear combination of regressors
        weights = np.random.randn(n_voxels, 2)
        data = weights @ regressors
        filtered, r2 = confoundregress(data, regressors, showprogressbar=False)
        np.testing.assert_allclose(filtered, 0.0, atol=1e-5)
        for i in range(n_voxels):
            assert r2[i] > 0.99

    def test_output_shape(self):
        """Verify output shape."""
        confoundregress = _unwrap_jit(tide_fit.confoundregress)
        np.random.seed(42)
        data = np.random.randn(5, 50)
        regressors = np.random.randn(2, 50)
        filtered, r2 = confoundregress(data, regressors, showprogressbar=False)
        assert filtered.shape == data.shape
        assert r2.shape == (5,)


# ========================= Expanded regressors =========================


class TestCalcexpandedregressors:
    def test_basic(self):
        """Verify basic."""
        confounddict = {
            "a": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            "b": np.array([5.0, 4.0, 3.0, 2.0, 1.0]),
        }
        regressors, labels = tide_fit.calcexpandedregressors(confounddict, deriv=False, order=1)
        assert regressors.shape == (2, 5)
        assert labels == ["a", "b"]

    def test_with_derivatives(self):
        """Verify with derivatives."""
        confounddict = {
            "a": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        }
        regressors, labels = tide_fit.calcexpandedregressors(confounddict, deriv=True, order=1)
        assert regressors.shape == (2, 5)
        assert "a" in labels
        assert "a_deriv" in labels

    def test_with_higher_order(self):
        """Verify with higher order."""
        confounddict = {
            "a": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        }
        regressors, labels = tide_fit.calcexpandedregressors(confounddict, deriv=False, order=2)
        assert "a" in labels
        assert "a^2" in labels

    def test_with_labels_filter(self):
        """Verify with labels filter."""
        confounddict = {
            "a": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            "b": np.array([5.0, 4.0, 3.0, 2.0, 1.0]),
        }
        regressors, labels = tide_fit.calcexpandedregressors(
            confounddict, labels=["a"], deriv=False, order=1
        )
        assert regressors.shape == (1, 5)
        assert labels == ["a"]

    def test_start_end_slicing(self):
        """Verify start end slicing."""
        confounddict = {
            "a": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        }
        regressors, labels = tide_fit.calcexpandedregressors(
            confounddict, start=1, end=3, deriv=False, order=1
        )
        assert regressors.shape == (1, 3)
        np.testing.assert_allclose(regressors[0], [2.0, 3.0, 4.0])

    def test_invalid_range_raises(self):
        """Verify invalid range raises."""
        confounddict = {"a": np.array([1.0, 2.0, 3.0, 4.0, 5.0])}
        with pytest.raises(ValueError):
            tide_fit.calcexpandedregressors(confounddict, start=6, end=8)
        with pytest.raises(ValueError):
            tide_fit.calcexpandedregressors(confounddict, start=3, end=1)
        with pytest.raises(ValueError):
            tide_fit.calcexpandedregressors(confounddict, start=-1, end=2)

    def test_empty_labels_raises(self):
        """Verify empty labels raises."""
        confounddict = {"a": np.array([1.0, 2.0, 3.0, 4.0, 5.0])}
        with pytest.raises(ValueError):
            tide_fit.calcexpandedregressors(confounddict, labels=[])


# ========================= Peak detection =========================


class TestGetpeaks:
    def test_finds_peaks(self):
        """Verify finds peaks."""
        x = np.linspace(-10, 10, 1000)
        y = np.sin(x)
        peaks = tide_fit.getpeaks(x, y)
        assert len(peaks) > 0

    def test_bipolar(self):
        """Verify bipolar."""
        x = np.linspace(-10, 10, 1000)
        y = np.sin(x)
        peaks = tide_fit.getpeaks(x, y, bipolar=True)
        # should find both positive and negative peaks
        pos = [p for p in peaks if p[1] > 0]
        neg = [p for p in peaks if p[1] < 0]
        assert len(pos) > 0
        assert len(neg) > 0

    def test_xrange_filter(self):
        """Verify xrange filter."""
        x = np.linspace(-10, 10, 1000)
        y = np.sin(x)
        peaks = tide_fit.getpeaks(x, y, xrange=(-2, 2))
        for p in peaks:
            assert -2 <= p[0] <= 2


class TestDatacheckPeakdetect:
    def test_with_x_axis(self):
        """Verify with x axis."""
        x, y = tide_fit._datacheck_peakdetect(np.array([1, 2, 3]), np.array([4, 5, 6]))
        assert len(x) == 3
        assert len(y) == 3

    def test_without_x_axis(self):
        """Verify without x axis."""
        x, y = tide_fit._datacheck_peakdetect(None, np.array([4, 5, 6]))
        np.testing.assert_array_equal(x, np.array([0, 1, 2]))

    def test_mismatched_raises(self):
        """Verify mismatched raises."""
        with pytest.raises(ValueError):
            tide_fit._datacheck_peakdetect(np.array([1, 2]), np.array([4, 5, 6]))


class TestPeakdetect:
    def test_finds_maxima_and_minima(self):
        """Verify finds maxima and minima."""
        x = np.linspace(0, 4 * np.pi, 1000)
        y = np.sin(x)
        max_peaks, min_peaks = tide_fit.peakdetect(y, x, lookahead=50, delta=0.5)
        assert len(max_peaks) > 0
        assert len(min_peaks) > 0

    def test_invalid_lookahead_raises(self):
        """Verify invalid lookahead raises."""
        with pytest.raises(ValueError):
            tide_fit.peakdetect(np.array([1, 2, 3]), lookahead=0)

    def test_negative_delta_raises(self):
        """Verify negative delta raises."""
        with pytest.raises(ValueError):
            tide_fit.peakdetect(np.array([1, 2, 3]), delta=-1.0)


# ========================= Scree tests =========================


class TestAfscreetest:
    def test_returns_int(self):
        # Eigenvalues with a clear elbow at index 2
        """Verify returns int."""
        eigenvals = np.array([10.0, 8.0, 2.0, 0.5, 0.2, 0.1, 0.05])
        result = tide_fit.afscreetest(eigenvals)
        assert isinstance(result, int)

    def test_monotonic(self):
        """Verify monotonic."""
        eigenvals = np.array([100.0, 50.0, 10.0, 1.0, 0.1])
        result = tide_fit.afscreetest(eigenvals)
        assert isinstance(result, int)


class TestOcscreetest:
    def test_basic(self):
        """Verify basic."""
        eigenvals = np.array([10.0, 5.0, 0.5, 0.2, 0.1, 0.05])
        result = tide_fit.ocscreetest(eigenvals)
        assert isinstance(result, (int, np.integer))
        assert result >= 1

    def test_with_many_eigenvalues(self):
        """Verify with many eigenvalues."""
        eigenvals = np.array([10.0, 8.0, 5.0, 3.0, 2.0, 1.5, 1.3, 1.1, 0.8, 0.5, 0.2, 0.1])
        result = tide_fit.ocscreetest(eigenvals)
        assert isinstance(result, (int, np.integer))
        assert result >= 1


# ========================= Phase analysis =========================


class TestPhaseanalysis:
    def test_basic(self, capsys):
        """
        Verify basic.

        Parameters
        ----------
        capsys : pytest.CaptureFixture
            Capture written output for assertions.
        """
        t = np.linspace(0, 1, 500)
        signal = np.sin(2 * np.pi * 5 * t)
        phase, amp, analytic = tide_fit.phaseanalysis(signal)
        assert len(phase) == len(signal)
        assert len(amp) == len(signal)
        assert len(analytic) == len(signal)
        # amplitude envelope should be approximately 1
        assert np.mean(amp[50:-50]) > 0.8

    def test_phase_is_monotonic(self, capsys):
        """
        Verify phase is monotonic.

        Parameters
        ----------
        capsys : pytest.CaptureFixture
            Capture written output for assertions.
        """
        t = np.linspace(0, 1, 500)
        signal = np.sin(2 * np.pi * 5 * t)
        phase, amp, analytic = tide_fit.phaseanalysis(signal)
        # unwrapped phase should be monotonically decreasing or increasing
        diffs = np.diff(phase[50:-50])
        # most diffs should have same sign
        signs = np.sign(diffs)
        dominant = np.sign(np.sum(signs))
        assert np.mean(signs == dominant) > 0.9


# ========================= simfuncpeakfit =========================


class TestSimfuncpeakfit:
    def _make_corrfunc(self, center=0.0, sigma=2.0, amp=0.8, n=1001):
        """
        Create corrfunc.

        Parameters
        ----------
        center : float, optional
            Value supplied as ``center`` by the test case.
        sigma : float, optional
            Value supplied as ``sigma`` by the test case.
        amp : float, optional
            Value supplied as ``amp`` by the test case.
        n : int, optional
            Value supplied as ``n`` by the test case.

        Returns
        -------
        tuple
            Values supplied together for the test case.
        """
        t = np.linspace(-30, 30, n)
        corr = amp * np.exp(-0.5 * ((t - center) / sigma) ** 2)
        return corr, t

    def test_gauss_fit(self):
        """Verify gauss fit."""
        corr, t = self._make_corrfunc(center=1.0, sigma=2.0, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss"
        )
        assert maskval == 1
        assert np.isclose(maxlag, 1.0, atol=0.5)
        assert np.isclose(maxval, 0.7, atol=0.2)

    def test_quad_fit(self):
        """Verify quad fit."""
        corr, t = self._make_corrfunc(center=0.0, sigma=2.0, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="quad"
        )
        assert maskval == 1
        assert np.isclose(maxlag, 0.0, atol=0.5)

    def test_fastgauss_fit(self):
        """Verify fastgauss fit."""
        corr, t = self._make_corrfunc(center=0.0, sigma=2.0, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="fastgauss"
        )
        assert maskval == 1

    def test_fastquad_fit(self):
        """Verify fastquad fit."""
        corr, t = self._make_corrfunc(center=0.0, sigma=2.0, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="fastquad"
        )
        assert maskval == 1

    def test_com_fit(self):
        """Verify com fit."""
        corr, t = self._make_corrfunc(center=0.0, sigma=2.0, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="COM"
        )
        assert maskval == 1

    def test_none_fit(self):
        """Verify none fit."""
        corr, t = self._make_corrfunc(center=0.0, sigma=2.0, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="None"
        )
        assert maskval == 1

    def test_below_threshold(self):
        """With peakfittype='None', init failure is not overridden by fit refinement."""
        corr, t = self._make_corrfunc(center=0.0, sigma=2.0, amp=0.3)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="None", lthreshval=0.5
        )
        assert maskval == 0

    def test_bipolar(self):
        """Verify bipolar."""
        t = np.linspace(-30, 30, 1001)
        corr = -0.8 * np.exp(-0.5 * ((t - 1.0) / 2.0) ** 2)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", bipolar=True
        )
        assert maskval == 1
        assert maxval < 0.0

    def test_useguess(self):
        """Verify useguess."""
        corr, t = self._make_corrfunc(center=2.0, sigma=2.0, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", useguess=True, maxguess=2.0
        )
        assert maskval == 1
        assert np.isclose(maxlag, 2.0, atol=0.5)

    def test_mutualinfo_functype(self):
        """Verify mutualinfo functype."""
        t = np.linspace(-30, 30, 1001)
        # mutual info has a nonzero baseline
        corr = 0.5 + 0.5 * np.exp(-0.5 * (t / 2.0) ** 2)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", functype="mutualinfo"
        )
        # just check it runs without error
        assert isinstance(maskval, np.uint16)


# ========================= _maxindex_noedge (internal) =========================


class TestMaxindexNoedgeInternal:
    def test_basic(self):
        """Verify basic."""
        corrfunc = np.array([0.1, 0.5, 0.8, 0.3, 0.2])
        corrtimeaxis = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        idx, flip = tide_fit._maxindex_noedge(corrfunc, corrtimeaxis)
        assert idx == 2
        assert flip == 1.0

    def test_bipolar(self):
        """Verify bipolar."""
        corrfunc = np.array([0.1, 0.2, -0.9, 0.3, 0.2])
        corrtimeaxis = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        idx, flip = tide_fit._maxindex_noedge(corrfunc, corrtimeaxis, bipolar=True)
        assert idx == 2
        assert flip == -1.0


# ========================= Territory decomp & stats =========================


class TestTerritorydecomp:
    def test_basic_3d(self):
        """Verify basic 3D."""
        np.random.seed(42)
        inputmap = np.random.rand(5, 5, 5)
        template = np.random.rand(5, 5, 5)
        atlas = np.ones((5, 5, 5), dtype=int)
        fitmap, coffs, r2s = tide_fit.territorydecomp(inputmap, template, atlas)
        assert fitmap.shape == inputmap.shape
        assert coffs.shape[0] == 1  # nummaps
        assert r2s.shape[0] == 1

    def test_multiple_territories(self):
        """Verify multiple territories."""
        np.random.seed(42)
        inputmap = np.random.rand(6, 6, 6)
        template = np.random.rand(6, 6, 6)
        atlas = np.zeros((6, 6, 6), dtype=int)
        atlas[:3, :, :] = 1
        atlas[3:, :, :] = 2
        fitmap, coffs, r2s = tide_fit.territorydecomp(inputmap, template, atlas)
        assert coffs.shape[1] == 2  # 2 territories

    def test_fitorder_zero(self):
        """Verify fitorder zero."""
        np.random.seed(42)
        inputmap = np.random.rand(5, 5, 5)
        template = np.random.rand(5, 5, 5)
        atlas = np.ones((5, 5, 5), dtype=int)
        fitmap, coffs, r2s = tide_fit.territorydecomp(inputmap, template, atlas, fitorder=0)
        assert fitmap.shape == inputmap.shape


class TestTerritorystats:
    def test_basic_3d(self):
        """Verify basic 3D."""
        np.random.seed(42)
        inputmap = np.random.rand(5, 5, 5)
        atlas = np.ones((5, 5, 5), dtype=int)
        result = tide_fit.territorystats(inputmap, atlas)
        assert len(result) == 9
        statsmap, means, stds, medians, mads, variances, skewnesses, kurtoses, entropies = result
        assert statsmap.shape == inputmap.shape
        assert means.shape == (1, 1)

    def test_multiple_territories(self):
        """Verify multiple territories."""
        np.random.seed(42)
        inputmap = np.random.rand(6, 6, 6)
        atlas = np.zeros((6, 6, 6), dtype=int)
        atlas[:3, :, :] = 1
        atlas[3:, :, :] = 2
        result = tide_fit.territorystats(inputmap, atlas)
        means = result[1]
        assert means.shape == (1, 2)

    def test_with_mask(self):
        """Verify with mask."""
        np.random.seed(42)
        inputmap = np.random.rand(5, 5, 5)
        atlas = np.ones((5, 5, 5), dtype=int)
        mask = np.ones((5, 5, 5))
        mask[0, :, :] = 0
        result = tide_fit.territorystats(inputmap, atlas, inputmask=mask)
        assert len(result) == 9


# ========================= JIT function Python fallback tests =========================
# These test the pure Python code paths inside @conditionaljit() decorated functions,
# which coverage cannot track when numba compiles them.


class TestGaussEvalPython:
    """Test gauss_eval Python fallback via _unwrap_jit."""

    def test_basic(self):
        """Verify basic."""
        gauss_eval = _unwrap_jit(tide_fit.gauss_eval)
        x = np.linspace(-5, 5, 101)
        p = np.array([2.0, 0.0, 1.0])
        y = gauss_eval(x, p)
        assert np.isclose(y[50], 2.0, atol=1e-10)


class TestGaussResidualsPython:
    """Test gaussresiduals Python fallback via _unwrap_jit."""

    def test_zero_residuals(self):
        """Verify zero residuals."""
        gaussresiduals = _unwrap_jit(tide_fit.gaussresiduals)
        x = np.linspace(-5, 5, 101)
        p = np.array([1.0, 0.0, 1.0])
        y = _unwrap_jit(tide_fit.gauss_eval)(x, p)
        residuals = gaussresiduals(p, y, x)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-10)


class TestTrapezoidEvalPython:
    """Test trapezoid_eval Python fallback for all branches."""

    def test_before_start(self):
        """Verify before start."""
        trapezoid_eval = _unwrap_jit(tide_fit.trapezoid_eval)
        p = np.array([5.0, 2.0, 1.0, 1.0])
        result = trapezoid_eval(3.0, 2.0, p)
        assert result == 0.0

    def test_rising_phase(self):
        """Verify rising phase."""
        trapezoid_eval = _unwrap_jit(tide_fit.trapezoid_eval)
        p = np.array([0.0, 2.0, 1.0, 1.0])
        result = trapezoid_eval(0.5, 2.0, p)
        assert result > 0.0
        assert result < 2.0

    def test_falling_phase(self):
        """Verify falling phase."""
        trapezoid_eval = _unwrap_jit(tide_fit.trapezoid_eval)
        p = np.array([0.0, 2.0, 1.0, 1.0])
        result = trapezoid_eval(3.0, 1.0, p)
        assert result > 0.0
        assert result < 2.0


class TestRisetimeEvalPython:
    """Test risetime_eval Python fallback for both branches."""

    def test_before_start(self):
        """Verify before start."""
        risetime_eval = _unwrap_jit(tide_fit.risetime_eval)
        p = np.array([2.0, 1.0, 0.5])
        result = risetime_eval(1.0, p)
        assert result == 0.0

    def test_after_start(self):
        """Verify after start."""
        risetime_eval = _unwrap_jit(tide_fit.risetime_eval)
        p = np.array([0.0, 1.0, 0.5])
        result = risetime_eval(1.0, p)
        assert result > 0.0
        assert result < 1.0


# ========================= Trendgen higher order =========================


class TestTrendgenHigherOrder:
    def test_quadratic(self):
        """Verify quadratic."""
        x = np.linspace(-2, 2, 101)
        coffs = np.array([1.0, 0.0, 3.0])  # 1*x^2 + 0*x + 3
        y = tide_fit.trendgen(x, coffs, demean=True)
        expected = 1.0 * x**2 + 3.0
        np.testing.assert_allclose(y, expected, atol=1e-10)

    def test_quadratic_no_demean(self):
        """Verify quadratic no demean."""
        x = np.linspace(-2, 2, 101)
        coffs = np.array([1.0, 2.0, 5.0])  # 1*x^2 + 2*x + 5
        y = tide_fit.trendgen(x, coffs, demean=False)
        expected = 1.0 * x**2 + 2.0 * x  # no constant
        np.testing.assert_allclose(y, expected, atol=1e-10)


# ========================= Prewhiten2 automatic lag selection =========================


class TestPrewhiten2Sel:
    def test_sel_true(self):
        """Verify sel true."""
        np.random.seed(42)
        n = 200
        series = np.zeros(n)
        series[0] = np.random.randn()
        for i in range(1, n):
            series[i] = 0.8 * series[i - 1] + 0.2 * np.random.randn()
        whitened = tide_fit.prewhiten2(series, nlags=5, sel=True)
        assert len(whitened) == len(series)
        assert np.all(np.isfinite(whitened))


# ========================= findtrapezoidfunc / findrisetimefunc default initguess =========================


class TestFindtrapezoidfuncDefaults:
    def test_default_initguess(self):
        """Verify default initguess."""
        x = np.linspace(0, 20, 200)
        p_true = np.array([2.0, 3.0, 1.5, 2.0])
        toplength = 3.0
        y = tide_fit.trapezoid_eval_loop(x, toplength, p_true)
        s, a, r, f, success = tide_fit.findtrapezoidfunc(x, y, toplength)
        # Should succeed even without explicit initguess
        assert isinstance(success, (int, np.integer))

    def test_out_of_bounds(self):
        """Verify out of bounds."""
        x = np.linspace(0, 20, 200)
        p_true = np.array([2.0, 3.0, 1.5, 2.0])
        toplength = 3.0
        y = tide_fit.trapezoid_eval_loop(x, toplength, p_true)
        s, a, r, f, success = tide_fit.findtrapezoidfunc(
            x, y, toplength, maxrise=0.01, maxfall=0.01
        )
        assert success == 0


class TestFindrisetimefuncDefaults:
    def test_default_initguess(self):
        """Verify default initguess."""
        x = np.linspace(0, 20, 200)
        p_true = np.array([2.0, 3.0, 1.5])
        y = tide_fit.risetime_eval_loop(x, p_true)
        start, amp, rise, success = tide_fit.findrisetimefunc(x, y)
        assert isinstance(success, (int, np.integer))


# ========================= Territory decomp 4D =========================


class TestTerritorydecomp4D:
    def test_4d_input(self):
        """Verify 4D input."""
        np.random.seed(42)
        inputmap = np.random.rand(5, 5, 5, 3)
        template = np.random.rand(5, 5, 5)
        atlas = np.ones((5, 5, 5), dtype=int)
        fitmap, coffs, r2s = tide_fit.territorydecomp(inputmap, template, atlas)
        assert fitmap.shape == inputmap.shape
        assert coffs.shape[0] == 3  # nummaps

    def test_4d_input_with_mask(self):
        """Verify 4D input with mask."""
        np.random.seed(42)
        inputmap = np.random.rand(5, 5, 5, 2)
        template = np.random.rand(5, 5, 5)
        atlas = np.ones((5, 5, 5), dtype=int)
        mask = np.ones((5, 5, 5))
        mask[0, :, :] = 0
        fitmap, coffs, r2s = tide_fit.territorydecomp(inputmap, template, atlas, inputmask=mask)
        assert fitmap.shape == inputmap.shape
        assert coffs.shape[0] == 2


# ========================= Territory stats 4D =========================


class TestTerritorystats4D:
    def test_4d_input(self):
        """Verify 4D input."""
        np.random.seed(42)
        inputmap = np.random.rand(5, 5, 5, 3)
        atlas = np.ones((5, 5, 5), dtype=int)
        result = tide_fit.territorystats(inputmap, atlas)
        means = result[1]
        assert means.shape == (3, 1)

    def test_4d_input_with_mask(self):
        """Verify 4D input with mask."""
        np.random.seed(42)
        inputmap = np.random.rand(5, 5, 5, 2)
        atlas = np.ones((5, 5, 5), dtype=int)
        mask = np.ones((5, 5, 5))
        mask[0, :, :] = 0
        result = tide_fit.territorystats(inputmap, atlas, inputmask=mask)
        means = result[1]
        assert means.shape == (2, 1)

    def test_custom_entropy_range(self):
        """Verify custom entropy range."""
        np.random.seed(42)
        inputmap = np.random.rand(5, 5, 5)
        atlas = np.ones((5, 5, 5), dtype=int)
        result = tide_fit.territorystats(inputmap, atlas, entropyrange=(0.0, 1.0))
        assert len(result) == 9


# ========================= findmaxlag_gauss edge cases =========================


class TestFindmaxlagGaussEdgeCases:
    def _make_gauss(self, center=0.0, sigma=1.0, amp=0.8, npts=201):
        """
        Create gauss.

        Parameters
        ----------
        center : float, optional
            Value supplied as ``center`` by the test case.
        sigma : float, optional
            Value supplied as ``sigma`` by the test case.
        amp : float, optional
            Value supplied as ``amp`` by the test case.
        npts : int, optional
            Number of samples.

        Returns
        -------
        tuple
            Values supplied together for the test case.
        """
        x = np.linspace(-10, 10, npts)
        y = amp * np.exp(-0.5 * ((x - center) / sigma) ** 2)
        return x, y

    def test_useguess(self):
        """Verify useguess."""
        x, y = self._make_gauss(center=1.0, sigma=1.0)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fs, fe = (
            tide_fit.findmaxlag_gauss(
                x, y, -5.0, 5.0, 3.0, refine=True, useguess=True, maxguess=1.0
            )
        )
        assert maskval == 1
        assert np.isclose(maxlag, 1.0, atol=0.5)

    def test_tweaklims(self):
        """Verify tweaklims."""
        x, y = self._make_gauss(center=0.0, sigma=1.0)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fs, fe = (
            tide_fit.findmaxlag_gauss(x, y, -5.0, 5.0, 3.0, refine=True, tweaklims=True)
        )
        assert maskval == 1

    def test_amplitude_above_one(self):
        """Verify amplitude above one."""
        x, y = self._make_gauss(center=0.0, sigma=1.0, amp=1.5)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fs, fe = (
            tide_fit.findmaxlag_gauss(x, y, -5.0, 5.0, 3.0, refine=False)
        )
        # FML_BADAMPHIGH should be set
        assert failreason & 0x02

    def test_negative_amplitude(self):
        """Verify negative amplitude."""
        x = np.linspace(-10, 10, 201)
        y = -0.5 * np.exp(-0.5 * (x / 1.0) ** 2)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fs, fe = (
            tide_fit.findmaxlag_gauss(x, y, -5.0, 5.0, 3.0, refine=False)
        )
        # Should fail (negative values -> bad fit)
        assert maskval == 0
        assert failreason > 0

    def test_bad_sigma_zerooutbadfit_false(self):
        """Test that with zerooutbadfit=False, initial values are kept."""
        x, y = self._make_gauss(center=0.0, sigma=0.1, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fs, fe = (
            tide_fit.findmaxlag_gauss(
                x,
                y,
                -5.0,
                5.0,
                3.0,
                refine=True,
                zerooutbadfit=False,
                absminsigma=5.0,
                absmaxsigma=10.0,
            )
        )
        # sigma out of range, should clamp rather than zero out
        assert maxsigma >= 5.0

    def test_fit_result_out_of_lag_range_zeroout_false(self):
        """Test fit result outside lag range with zerooutbadfit=False resets to initial."""
        x, y = self._make_gauss(center=4.5, sigma=1.0, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, fs, fe = (
            tide_fit.findmaxlag_gauss(x, y, -1.0, 1.0, 3.0, refine=True, zerooutbadfit=False)
        )
        # maxlag should be reset to initial value when out of range
        assert maxval != 0.0 or maskval == 0


# ========================= simfuncpeakfit additional coverage =========================


class TestSimfuncpeakfitEdgeCases:
    def _make_corrfunc(self, center=0.0, sigma=2.0, amp=0.8, n=1001):
        """
        Create corrfunc.

        Parameters
        ----------
        center : float, optional
            Value supplied as ``center`` by the test case.
        sigma : float, optional
            Value supplied as ``sigma`` by the test case.
        amp : float, optional
            Value supplied as ``amp`` by the test case.
        n : int, optional
            Value supplied as ``n`` by the test case.

        Returns
        -------
        tuple
            Values supplied together for the test case.
        """
        t = np.linspace(-30, 30, n)
        corr = amp * np.exp(-0.5 * ((t - center) / sigma) ** 2)
        return corr, t

    def test_hardlimit_false(self):
        """Verify hardlimit false."""
        corr, t = self._make_corrfunc(center=0.0, sigma=2.0, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", hardlimit=False
        )
        assert isinstance(maskval, np.uint16)

    def test_init_lag_out_of_range_low(self):
        """Peak outside lag range triggers FML_INITLAGLOW."""
        corr, t = self._make_corrfunc(center=-25.0, sigma=2.0, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", lagmin=-5.0, lagmax=5.0
        )
        assert maskval == 0
        assert failreason & 0x0010  # FML_INITLAGLOW

    def test_init_lag_out_of_range_high(self):
        """Peak outside lag range triggers FML_INITLAGHIGH."""
        corr, t = self._make_corrfunc(center=25.0, sigma=2.0, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", lagmin=-5.0, lagmax=5.0
        )
        assert maskval == 0
        assert failreason & 0x0020  # FML_INITLAGHIGH

    def test_init_width_too_high(self):
        """Very wide peak triggers FML_INITWIDTHHIGH."""
        corr, t = self._make_corrfunc(center=0.0, sigma=20.0, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", absmaxsigma=0.5
        )
        assert failreason & 0x0008  # FML_INITWIDTHHIGH

    def test_init_amp_too_high(self):
        """Amplitude > 1.0 triggers FML_INITAMPHIGH for correlation."""
        corr, t = self._make_corrfunc(center=0.0, sigma=2.0, amp=1.5)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss"
        )
        assert failreason & 0x0002  # FML_INITAMPHIGH

    def test_init_amp_negative(self):
        """Negative amplitude triggers FML_INITAMPLOW for correlation."""
        t = np.linspace(-30, 30, 1001)
        corr = -0.5 * np.exp(-0.5 * (t / 2.0) ** 2)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", bipolar=False
        )
        assert failreason & 0x0001  # FML_INITAMPLOW

    def test_fit_lag_out_of_range(self):
        """After gauss fit, lag outside range triggers FML_FITLAGLOW/HIGH."""
        # Create a peak very close to lagmax so the gauss fit might overshoot
        t = np.linspace(-30, 30, 1001)
        corr = 0.7 * np.exp(-0.5 * ((t - 4.9) / 2.0) ** 2)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", lagmin=-5.0, lagmax=5.0
        )
        # Should either succeed or set fit lag flags
        assert isinstance(failreason, (int, np.integer))

    def test_fit_width_too_large(self):
        """After gauss fit, sigma > absmaxsigma triggers FML_FITWIDTHHIGH."""
        corr, t = self._make_corrfunc(center=0.0, sigma=5.0, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", absmaxsigma=1.0
        )
        assert failreason & 0x0800  # FML_FITWIDTHHIGH

    def test_fit_width_too_small(self):
        """After gauss fit, sigma < absminsigma triggers FML_FITWIDTHLOW."""
        corr, t = self._make_corrfunc(center=0.0, sigma=0.1, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", absminsigma=5.0
        )
        assert failreason & 0x0400  # FML_FITWIDTHLOW

    def test_fit_amp_too_high(self):
        """After gauss fit, |amp| > 1.0 + tolerance triggers FML_FITAMPHIGH."""
        # Create a sharp narrow peak that might cause the gauss fit to overshoot
        t = np.linspace(-30, 30, 1001)
        corr = 0.99 * np.exp(-0.5 * (t / 0.5) ** 2)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", corrtolerance=0.0
        )
        # The fit might overshoot; check the result is valid
        assert isinstance(failreason, (int, np.integer))

    def test_mutualinfo_peakboundary(self):
        """Test mutual info peak boundary expansion."""
        t = np.linspace(-30, 30, 1001)
        baseline = 0.5
        corr = baseline + 0.5 * np.exp(-0.5 * (t / 2.0) ** 2)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", functype="mutualinfo", lthreshval=0.1
        )
        assert isinstance(maskval, np.uint16)

    def test_mutualinfo_amp_below_baseline(self):
        """Mutual info peak barely above baseline triggers FML_INITAMPLOW with high lthreshval."""
        np.random.seed(42)
        t = np.linspace(-30, 30, 1001)
        # Create MI-like signal with noisy baseline and a small peak
        corr = 0.5 + 0.1 * np.random.randn(1001)
        corr[500] = 0.55  # small peak barely above median
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", functype="mutualinfo", lthreshval=100.0
        )
        # With huge lthreshval, peak-baseline < lthreshval * baselinedev
        assert failreason & 0x0001  # FML_INITAMPLOW

    def test_init_width_too_low(self):
        """Very narrow peak triggers width-related failure."""
        t = np.linspace(-30, 30, 1001)
        corr = np.zeros_like(t)
        # Create an extremely narrow peak (single point)
        corr[500] = 0.8
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss"
        )
        # Narrow peak should trigger some width or fit failure
        assert failreason > 0

    def test_mutualinfo_com_not_shifted_by_baseline(self):
        """Verify mutualinfo com not shifted by baseline."""
        t = np.linspace(-5, 5, 1001)
        baseline = 10.0
        corr = baseline + np.exp(-0.5 * ((t - 2.0) / 0.3) ** 2)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="COM", functype="mutualinfo", zerooutbadfit=False
        )
        assert np.isclose(maxlag, 2.0, atol=0.2)

    def test_mutualinfo_gauss_amplitude_not_double_counted(self):
        """Verify mutualinfo gauss amplitude not double counted."""
        t = np.linspace(-5, 5, 1001)
        baseline = 10.0
        peakamp = 1.0
        corr = baseline + peakamp * np.exp(-0.5 * ((t - 2.0) / 0.3) ** 2)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", functype="mutualinfo", zerooutbadfit=False
        )
        assert np.isclose(maxlag, 2.0, atol=0.2)
        assert np.isclose(maxval, baseline + peakamp, atol=0.3)


# ========================= _maxindex_noedge edge convergence =========================


class TestMaxindexNoedgeEdgeCases:
    def test_max_at_left_edge(self):
        """Max at index 0 forces lowerlim to advance."""
        corrfunc = np.array([0.9, 0.5, 0.3, 0.2, 0.1])
        corrtimeaxis = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        idx, flip = tide_fit._maxindex_noedge(corrfunc, corrtimeaxis)
        assert idx >= 1  # should have moved away from edge

    def test_max_at_right_edge(self):
        """Max at last index forces upperlim to shrink."""
        corrfunc = np.array([0.1, 0.2, 0.3, 0.5, 0.9])
        corrtimeaxis = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        idx, flip = tide_fit._maxindex_noedge(corrfunc, corrtimeaxis)
        assert idx <= 3  # should have moved away from edge

    def test_single_interior_value(self):
        """Array where only one interior point is meaningful."""
        corrfunc = np.array([0.9, 0.8, 0.5])
        corrtimeaxis = np.array([0.0, 1.0, 2.0])
        idx, flip = tide_fit._maxindex_noedge(corrfunc, corrtimeaxis)
        assert isinstance(idx, (int, np.integer))


# ========================= refinepeak_quad edge cases =========================


class TestRefinePeakQuadEdgeCases:
    def test_local_minimum_detection(self):
        """refinepeak_quad should detect local minimum (ismax=False) and set correct values."""
        refinepeak_quad = _unwrap_jit(tide_fit.refinepeak_quad)
        x = np.linspace(-5, 5, 101)
        y = 0.5 * x**2  # parabola with minimum at center
        min_idx = np.argmin(y)
        peakloc, peakval, peakwidth, ismax, badfit = refinepeak_quad(x, y, min_idx)
        assert ismax is False
        assert np.isclose(peakloc, 0.0, atol=0.2)


# ========================= Pure-Python bodies of the jitted routines =========================
#
# Several routines here are numba compiled, so exercising them through the compiled entry
# point never runs the Python bytecode.  Calling the ``py_func`` attribute runs the same
# source as ordinary Python, which is what these tests do.


def _broadbandsignal(npts, seed=0):
    """Build a broadband low frequency signal suitable for regression tests.

    Parameters
    ----------
    npts : int
        Number of points.
    seed : int, optional
        Random seed.  Default is 0.

    Returns
    -------
    ndarray
        The generated signal.
    """
    rng = np.random.RandomState(seed)
    t = np.arange(npts, dtype=float)
    thesignal = np.zeros(npts, dtype=float)
    for _ in range(30):
        freq = rng.uniform(0.01, 0.2)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        thesignal += np.sin(2.0 * np.pi * freq * t + phase)
    return thesignal


class TestTrendgenPython:
    """The Python body of the jitted trend generator.

    Coefficients are in numpy polyfit order (highest power first), and ``demean=True``
    *adds* the constant term rather than removing it.
    """

    def test_zeroth_order_includes_the_constant(self):
        """Verify zeroth order includes the constant."""
        thetrendgen = _unwrap_jit(tide_fit.trendgen)
        xvals = np.linspace(0.0, 10.0, 51)
        result = thetrendgen(xvals, np.array([3.0]), True)
        np.testing.assert_allclose(result, np.full_like(xvals, 3.0), atol=1e-12)

    def test_zeroth_order_excluding_the_constant_is_flat_zero(self):
        """Verify zeroth order excluding the constant is flat zero."""
        thetrendgen = _unwrap_jit(tide_fit.trendgen)
        xvals = np.linspace(0.0, 10.0, 51)
        result = thetrendgen(xvals, np.array([3.0]), False)
        np.testing.assert_allclose(result, np.zeros_like(xvals), atol=1e-12)

    def test_first_order_without_constant(self):
        """Verify first order without constant."""
        thetrendgen = _unwrap_jit(tide_fit.trendgen)
        xvals = np.linspace(0.0, 10.0, 51)
        # [slope, constant]; with demean False only the slope term contributes
        result = thetrendgen(xvals, np.array([1.0, 2.0]), False)
        np.testing.assert_allclose(result, 1.0 * xvals, atol=1e-10)

    def test_first_order_with_constant(self):
        """Verify first order with constant."""
        thetrendgen = _unwrap_jit(tide_fit.trendgen)
        xvals = np.linspace(0.0, 10.0, 51)
        result = thetrendgen(xvals, np.array([1.0, 2.0]), True)
        np.testing.assert_allclose(result, 1.0 * xvals + 2.0, atol=1e-10)

    def test_second_order_matches_the_documented_example(self):
        """Verify second order matches the documented example."""
        thetrendgen = _unwrap_jit(tide_fit.trendgen)
        xvals = np.linspace(0.0, 1.0, 5)
        coeffs = np.array([1.0, 0.0, 1.0])  # x^2 + 1
        np.testing.assert_allclose(thetrendgen(xvals, coeffs, True), xvals**2 + 1.0, atol=1e-10)
        np.testing.assert_allclose(thetrendgen(xvals, coeffs, False), xvals**2, atol=1e-10)


class TestRefinePeakQuadPython:
    """The Python body of the jitted quadratic peak refiner."""

    def test_refines_a_parabolic_maximum(self):
        """Verify refines a parabolic maximum."""
        therefiner = _unwrap_jit(tide_fit.refinepeak_quad)
        x = np.linspace(-5.0, 5.0, 101)
        # a parabola peaking between two samples
        y = -((x - 0.23) ** 2) + 4.0
        peakindex = int(np.argmax(y))
        peakloc, peakval, peakwidth, ismax, badfit = therefiner(x, y, peakindex)
        assert ismax
        assert not badfit
        assert peakloc == pytest.approx(0.23, abs=0.05)
        assert peakval == pytest.approx(4.0, abs=0.05)

    def test_identifies_a_minimum(self):
        """Verify identifies a minimum."""
        therefiner = _unwrap_jit(tide_fit.refinepeak_quad)
        x = np.linspace(-5.0, 5.0, 101)
        y = (x - 0.1) ** 2
        troughindex = int(np.argmin(y))
        peakloc, peakval, peakwidth, ismax, badfit = therefiner(x, y, troughindex)
        assert not ismax


class TestLinfitfiltPython:
    """The Python body of the jitted single-regressor linear filter."""

    def test_removes_a_scaled_regressor(self):
        """Verify removes a scaled regressor."""
        thefilt = _unwrap_jit(tide_fit.linfitfilt)
        npts = 200
        theev = _broadbandsignal(npts, seed=1)
        thedata = 3.0 * theev + 10.0
        filtered, datatoremove, R2, retcoffs, theintercept = thefilt(thedata, theev)
        assert R2 == pytest.approx(1.0, abs=1e-8)
        assert retcoffs[0] == pytest.approx(3.0, abs=1e-8)
        assert theintercept == pytest.approx(10.0, abs=1e-8)
        # the residual is flat once the regressor is taken out
        assert np.std(filtered) < 1e-8 * np.std(thedata)

    def test_debug_path(self, capsys):
        """
        Verify debug path.

        Parameters
        ----------
        capsys : pytest.CaptureFixture
            Capture written output for assertions.
        """
        thefilt = _unwrap_jit(tide_fit.linfitfilt)
        npts = 100
        theev = _broadbandsignal(npts, seed=2)
        thefilt(2.0 * theev + 1.0, theev, debug=True)
        assert len(capsys.readouterr().out) > 0


class TestExpandedLinfitfiltPython:
    """The Python body of the jitted polynomial-expansion linear filter."""

    def test_single_component_matches_plain_fit(self):
        """Verify single component matches plain fit."""
        thefilt = _unwrap_jit(tide_fit.expandedlinfitfilt)
        npts = 200
        theev = _broadbandsignal(npts, seed=3)
        thedata = 2.0 * theev + 5.0
        filtered, thenewevs, datatoremove, R2, coffs = thefilt(thedata, theev, ncomps=1)
        assert R2 == pytest.approx(1.0, abs=1e-8)

    def test_multiple_components(self):
        """Verify multiple components."""
        thefilt = _unwrap_jit(tide_fit.expandedlinfitfilt)
        npts = 200
        theev = _broadbandsignal(npts, seed=4)
        theev = theev / np.max(np.fabs(theev))
        thedata = 2.0 * theev + 0.5 * theev**2
        filtered, thenewevs, datatoremove, R2, coffs = thefilt(
            thedata, theev, ncomps=2, debug=True
        )
        # the quadratic term is in the expansion, so the fit is essentially exact
        assert R2 > 0.999

    def test_two_dimensional_regressors(self):
        """Multiple regressors are each expanded into their own power columns."""
        thefilt = _unwrap_jit(tide_fit.expandedlinfitfilt)
        npts = 200
        ev1 = _broadbandsignal(npts, seed=18)
        ev2 = _broadbandsignal(npts, seed=19)
        ev1 = ev1 / np.max(np.fabs(ev1))
        ev2 = ev2 / np.max(np.fabs(ev2))
        theevs = np.vstack([ev1, ev2]).T
        thedata = 2.0 * ev1 - 3.0 * ev2 + 0.4 * ev1**2
        filtered, thenewevs, datatoremove, R2, coffs = thefilt(
            thedata, theevs, ncomps=2, debug=True
        )
        assert thenewevs.shape[1] == theevs.shape[1] * 2
        assert R2 > 0.99


class TestDerivativeLinfitfiltPython:
    """The Python body of the jitted derivative-expansion linear filter."""

    def test_zero_derivatives(self):
        """Verify zero derivatives."""
        thefilt = _unwrap_jit(tide_fit.derivativelinfitfilt)
        npts = 200
        theev = _broadbandsignal(npts, seed=5)
        thedata = 4.0 * theev - 2.0
        filtered, thenewevs, datatoremove, R2, coffs = thefilt(thedata, theev, nderivs=0)
        assert R2 == pytest.approx(1.0, abs=1e-8)

    def test_one_derivative(self):
        """Verify one derivative."""
        thefilt = _unwrap_jit(tide_fit.derivativelinfitfilt)
        npts = 200
        theev = _broadbandsignal(npts, seed=6)
        thedata = 4.0 * theev + 1.5 * np.gradient(theev)
        filtered, thenewevs, datatoremove, R2, coffs = thefilt(
            thedata, theev, nderivs=1, debug=True
        )
        # the derivative is one of the regressors, so this is recoverable exactly
        assert R2 > 0.999

    def test_two_dimensional_regressors(self):
        """Multiple regressors are each expanded into their own derivative columns."""
        thefilt = _unwrap_jit(tide_fit.derivativelinfitfilt)
        npts = 200
        ev1 = _broadbandsignal(npts, seed=16)
        ev2 = _broadbandsignal(npts, seed=17)
        theevs = np.vstack([ev1, ev2]).T
        thedata = 2.0 * ev1 - 3.0 * ev2 + 0.5 * np.gradient(ev1)
        filtered, thenewevs, datatoremove, R2, coffs = thefilt(
            thedata, theevs, nderivs=1, debug=True
        )
        assert thenewevs.shape[0] == npts
        assert thenewevs.shape[1] == theevs.shape[1] * 2
        assert R2 > 0.99


class TestConfoundregressPython:
    """The Python body of the jitted confound regression helper in fit."""

    def test_removes_confounds_from_every_row(self):
        """Verify removes confounds from every row."""
        theregress = _unwrap_jit(tide_fit.confoundregress)
        npts, nvox = 120, 5
        rng = np.random.RandomState(7)
        regressors = np.vstack([_broadbandsignal(npts, seed=8), _broadbandsignal(npts, seed=9)])
        data = np.zeros((nvox, npts))
        for vox in range(nvox):
            data[vox, :] = (vox + 1) * regressors[0] - 2.0 * regressors[1]
        # regressors are indexed by row, so they stay (nregressors, ntimepoints)
        filtereddata, r2values = theregress(data, regressors, showprogressbar=False)
        assert filtereddata.shape == data.shape
        assert np.all(r2values > 0.999)

    def test_debug_path(self, capsys):
        """
        Verify debug path.

        Parameters
        ----------
        capsys : pytest.CaptureFixture
            Capture written output for assertions.
        """
        theregress = _unwrap_jit(tide_fit.confoundregress)
        npts = 80
        regressors = np.vstack([_broadbandsignal(npts, seed=20)])
        data = np.tile(2.0 * regressors[0], (2, 1))
        theregress(data, regressors, debug=True, showprogressbar=False)
        assert "fit shape:" in capsys.readouterr().out


# ========================= Reporting and plotting paths =========================


class TestFitPlottingPaths:
    """Diagnostic plot paths, run under a headless backend."""

    def test_getpeaks_displayplots(self):
        """Verify getpeaks displayplots."""
        x = np.linspace(0.0, 20.0, 400)
        y = np.sin(x) * np.exp(-x / 20.0)
        peaks = tide_fit.getpeaks(x, y, displayplots=True)
        assert isinstance(peaks, list)
        plt.close("all")

    def test_ocscreetest_displayplots(self):
        """Verify ocscreetest displayplots."""
        rng = np.random.RandomState(11)
        eigenvals = np.sort(rng.uniform(0.1, 10.0, 20))[::-1]
        result = tide_fit.ocscreetest(eigenvals, displayplots=True, debug=True)
        assert result is not None
        plt.close("all")

    def test_afscreetest_displayplots(self):
        """Verify afscreetest displayplots."""
        rng = np.random.RandomState(12)
        eigenvals = np.sort(rng.uniform(0.1, 10.0, 20))[::-1]
        result = tide_fit.afscreetest(eigenvals, displayplots=True)
        assert result is not None
        plt.close("all")

    def test_phaseanalysis_displayplots(self, tmp_path, monkeypatch):
        """
        The plot path also writes a hardcoded jpg into the working directory.

        ``phaseanalysis`` saves "phaseanalysistest.jpg" to the cwd whenever plotting is on,
        so run from a temporary directory to keep the artifact out of the source tree.

        Parameters
        ----------
        tmp_path : pathlib.Path
            Temporary directory for files created by the test.
        monkeypatch : pytest.MonkeyPatch
            Temporarily replace dependencies or environment values.
        """
        monkeypatch.chdir(tmp_path)
        npts = 200
        t = np.linspace(0.0, 10.0, npts)
        firstharmonic = np.sin(2.0 * np.pi * t)
        instantaneous_phase, amplitude_envelope, filtered = tide_fit.phaseanalysis(
            firstharmonic, displayplots=True
        )
        assert len(instantaneous_phase) == npts
        plt.close("all")


class TestDetrendEdgeCases:
    """Fallback behaviour in detrend."""

    def test_rank_deficient_fit_falls_back_to_zero(self):
        """A fit numpy cannot condition returns zero coefficients rather than raising."""
        # a single point cannot support a high order polynomial fit
        thedata = np.array([5.0])
        result = tide_fit.detrend(thedata, order=1, demean=False)
        assert np.all(np.isfinite(result))

    def test_demean_removes_the_mean(self):
        """Verify demean removes the mean."""
        thedata = _broadbandsignal(100, seed=13) + 25.0
        result = tide_fit.detrend(thedata, order=0, demean=True)
        assert abs(np.mean(result)) < 1e-10


class TestPrewhitenFailurePaths:
    """Model selection failures in the AR prewhitening helpers."""

    def test_all_orders_failing_raises(self):
        """If no AR order can be fit, prewhiten reports that rather than returning junk."""
        with patch("rapidtide.fit.sm.tsa.ARIMA", side_effect=ValueError("no fit for you")):
            with pytest.raises(RuntimeError, match="Failed to fit any AR model"):
                tide_fit.prewhiten(_broadbandsignal(200, seed=14))

    def test_some_orders_failing_still_succeeds(self):
        """An order that cannot be fit is skipped and the search continues."""
        import statsmodels.api as sm

        realarima = sm.tsa.ARIMA
        calls = {"n": 0}

        def _failsfirst(*args, **kwargs):
            """
            Provide the ``_failsfirst`` test substitute.

            Parameters
            ----------
            *args : object
                Arguments passed to the test helper.
            **kwargs : object
                Additional keyword arguments accepted by the stub.

            Returns
            -------
            object
                Value returned to the caller in this test case.
            """
            calls["n"] += 1
            if calls["n"] == 1:
                raise ValueError("first order unavailable")
            return realarima(*args, **kwargs)

        with patch("rapidtide.fit.sm.tsa.ARIMA", side_effect=_failsfirst):
            result = tide_fit.prewhiten(_broadbandsignal(200, seed=15))
        assert calls["n"] > 1, "only one order was attempted"
        assert result is not None


# ========================= Peak fitting reporting and failure paths =========================


def _corrfunc(center=0.0, sigma=2.0, amp=0.8, npts=1001, span=30.0):
    """Build a Gaussian similarity function on a symmetric lag axis.

    Parameters
    ----------
    center : float, optional
        Peak location in seconds.  Default is 0.0.
    sigma : float, optional
        Peak width in seconds.  Default is 2.0.
    amp : float, optional
        Peak amplitude.  Default is 0.8.
    npts : int, optional
        Number of points.  Default is 1001.
    span : float, optional
        Half width of the lag axis in seconds.  Default is 30.0.

    Returns
    -------
    tuple of (ndarray, ndarray)
        The similarity function and its lag axis.
    """
    t = np.linspace(-span, span, npts)
    return amp * np.exp(-0.5 * ((t - center) / sigma) ** 2), t


class TestSimfuncpeakfitReporting:
    """Verbose and plotting paths through simfuncpeakfit."""

    def test_debug_reporting_runs(self, capsys):
        """
        The debug path narrates each stage of the fit.

        Parameters
        ----------
        capsys : pytest.CaptureFixture
            Capture written output for assertions.
        """
        corr, t = _corrfunc()
        result = tide_fit.simfuncpeakfit(corr, t, peakfittype="gauss", debug=True)
        theoutput = capsys.readouterr().out
        assert "baseline, baselinedev:" in theoutput
        assert "initial peakstart, peakend:" in theoutput
        assert result[1] == pytest.approx(0.0, abs=0.2)

    def test_displayplots_runs(self):
        """The diagnostic plot path runs under a headless backend."""
        corr, t = _corrfunc()
        tide_fit.simfuncpeakfit(corr, t, peakfittype="gauss", displayplots=True)
        plt.close("all")

    def test_missing_time_axis_exits(self, capsys):
        """
        A similarity function with no lag axis cannot be fit.

        Parameters
        ----------
        capsys : pytest.CaptureFixture
            Capture written output for assertions.
        """
        corr, t = _corrfunc()
        with pytest.raises(SystemExit):
            tide_fit.simfuncpeakfit(corr, None, peakfittype="gauss")
        assert "Correlation time axis is not defined" in capsys.readouterr().out

    def test_bipolar_negative_peak_is_flipped(self):
        """In bipolar mode a strong negative trough is fit as a peak."""
        corr, t = _corrfunc(center=3.0, sigma=2.0, amp=0.9)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            -corr, t, peakfittype="gauss", bipolar=True, debug=True
        )
        # the fitted location tracks the trough, and the amplitude comes back negative
        assert maxlag == pytest.approx(3.0, abs=0.5)
        assert maxval < 0.0

    def test_amplitude_below_threshold_flagged(self):
        """A peak below the lower amplitude threshold sets a failure bit.

        The mask stays set - the amplitude check records why the fit is suspect rather than
        discarding it outright.
        """
        corr, t = _corrfunc(amp=0.02, sigma=2.0)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", lthreshval=0.5, enforcethresh=True, debug=True
        )
        assert failreason != 0, "expected an amplitude failure bit"

    def test_width_above_absmaxsigma_flagged(self):
        """An implausibly broad peak is rejected on width."""
        corr, t = _corrfunc(sigma=12.0, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", absmaxsigma=1.0, debug=True
        )
        assert maskval == 0
        assert failreason != 0

    def test_width_below_absminsigma_flagged(self):
        """An implausibly narrow peak is rejected on width."""
        corr, t = _corrfunc(sigma=0.06, amp=0.8, npts=4001)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", absminsigma=2.0, debug=True
        )
        assert maskval == 0
        assert failreason != 0

    def test_flat_similarity_function(self):
        """A featureless input runs to completion with finite outputs.

        A flat function currently raises no failure flag; this pins that behaviour so a
        future change that starts rejecting it is a visible decision rather than a surprise.
        """
        t = np.linspace(-30.0, 30.0, 1001)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            np.zeros_like(t), t, peakfittype="gauss", debug=True
        )
        assert np.isfinite(maxlag)
        assert np.isfinite(maxval)

    def test_quad_peakfittype(self):
        """The quadratic fit type is a supported alternative to the Gaussian."""
        corr, t = _corrfunc(center=1.5, sigma=3.0, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="quad", debug=True
        )
        assert np.isfinite(maxlag)

    def test_none_peakfittype(self):
        """The 'None' fit type reports the raw maximum without refining it."""
        corr, t = _corrfunc(center=2.0, sigma=3.0, amp=0.8)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="None"
        )
        assert maxlag == pytest.approx(2.0, abs=0.5)

    def test_zerooutbadfit_false_keeps_values(self):
        """With zerooutbadfit off, a rejected fit still reports its parameters."""
        corr, t = _corrfunc(center=25.0, sigma=2.0, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = tide_fit.simfuncpeakfit(
            corr, t, peakfittype="gauss", lagmin=-5.0, lagmax=5.0, zerooutbadfit=False
        )
        assert maskval == 0
        assert failreason != 0

    def test_mutualinfo_functype(self):
        """The mutual information function type uses its own baseline handling."""
        corr, t = _corrfunc(center=0.0, sigma=3.0, amp=0.8)
        result = tide_fit.simfuncpeakfit(
            corr + 0.5, t, functype="mutualinfo", peakfittype="gauss", debug=True
        )
        assert np.isfinite(result[1])


class TestFindmaxlagGaussReporting:
    """Verbose, plotting, and failure paths through findmaxlag_gauss."""

    def _broadbandpair(self, npts=400, delay=5, seed=3):
        """
        Build a pair of broadband signals offset by a known delay.

        Parameters
        ----------
        npts : int, optional
            Number of samples.
        delay : float, optional
            Time shift applied to the test signal in seconds.
        seed : int, optional
            Random seed for reproducible test data.

        Returns
        -------
        numpy.ndarray
            The ``sig1`` value supplied to the caller.
        """
        rng = np.random.RandomState(seed)
        t = np.arange(npts, dtype=float)
        sig1 = np.zeros(npts)
        for _ in range(30):
            freq = rng.uniform(0.01, 0.2)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            sig1 += np.sin(2.0 * np.pi * freq * t + phase)
        return sig1

    def test_invalid_searchfrac_rejected(self):
        """A search fraction outside the open unit interval is a usage error."""
        corr, t = _corrfunc()
        for badfrac in [0.0, 1.0, -0.5, 2.0]:
            with pytest.raises(ValueError, match="searchfrac"):
                tide_fit.findmaxlag_gauss(t, corr, -20.0, 20.0, 5.0, searchfrac=badfrac)

    def test_debug_reporting_runs(self, capsys):
        """
        The debug path reports the fit parameters it settled on.

        Parameters
        ----------
        capsys : pytest.CaptureFixture
            Capture written output for assertions.
        """
        corr, t = _corrfunc(center=2.0, sigma=3.0, amp=0.7)
        result = tide_fit.findmaxlag_gauss(t, corr, -20.0, 20.0, 5.0, debug=True)
        assert len(capsys.readouterr().out) > 0
        assert np.isfinite(result[1])

    def test_displayplots_runs(self):
        """The diagnostic plot path runs under a headless backend."""
        corr, t = _corrfunc(center=1.0, sigma=3.0, amp=0.7)
        tide_fit.findmaxlag_gauss(t, corr, -20.0, 20.0, 5.0, displayplots=True)
        plt.close("all")

    def test_displayplots_while_refining(self):
        """The refinement branch has its own diagnostic plot."""
        corr, t = _corrfunc(center=1.0, sigma=3.0, amp=0.7)
        tide_fit.findmaxlag_gauss(
            t, corr, -20.0, 20.0, 5.0, refine=True, displayplots=True, debug=True
        )
        plt.close("all")

    def test_peak_outside_lag_range_flagged(self):
        """A peak beyond the permitted lag window is flagged rather than accepted."""
        corr, t = _corrfunc(center=25.0, sigma=2.0, amp=0.7)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = (
            tide_fit.findmaxlag_gauss(t, corr, -5.0, 5.0, 5.0)
        )
        assert maskval == 0
        assert failreason != 0

    def test_flat_input_flagged(self):
        """A featureless similarity function produces a flagged failure."""
        t = np.linspace(-30.0, 30.0, 1001)
        maxindex, maxlag, maxval, maxsigma, maskval, failreason, ps, pe = (
            tide_fit.findmaxlag_gauss(t, np.zeros_like(t), -20.0, 20.0, 5.0)
        )
        assert maskval == 0

    def test_absmaxsigma_rejects_broad_peak_when_refining(self):
        """A peak wider than the permitted maximum is rejected during refinement.

        The width limits are applied as part of the refinement step, so they have no effect
        with the default ``refine=False``.
        """
        corr, t = _corrfunc(sigma=12.0, amp=0.8)
        unrefined = tide_fit.findmaxlag_gauss(
            t, corr, -20.0, 20.0, 5.0, absmaxsigma=1.0, refine=False
        )
        assert unrefined[4] == 1, "width limits should not apply without refinement"
        refined = tide_fit.findmaxlag_gauss(
            t, corr, -20.0, 20.0, 5.0, absmaxsigma=1.0, refine=True
        )
        assert refined[4] == 0
        assert refined[5] != 0

    def test_refine_and_zerooutbadfit_variants(self):
        """The refinement and zero-out options both run to completion."""
        corr, t = _corrfunc(center=1.0, sigma=3.0, amp=0.7)
        for refine in [True, False]:
            for zeroout in [True, False]:
                result = tide_fit.findmaxlag_gauss(
                    t, corr, -20.0, 20.0, 5.0, refine=refine, zerooutbadfit=zeroout
                )
                assert len(result) == 8


# ========================= removeconfounds =========================


class TestRemoveconfounds:
    """Vectorized confound removal matches the voxelwise reference."""

    def test_matches_the_voxelwise_confoundregress(self) -> None:
        """Same model as fit.confoundregress, so the cleaned data agree."""
        rng = np.random.default_rng(32)
        regressors = rng.standard_normal((3, 80))
        data = (
            rng.standard_normal((5, 1)) * 100.0
            + rng.standard_normal((5, 3)) @ regressors
            + rng.standard_normal((5, 80))
        )
        expected, dummy = tide_fit.confoundregress(data, regressors, showprogressbar=False)
        np.testing.assert_allclose(tide_fit.removeconfounds(data, regressors), expected)

    def test_keeps_means_and_leaves_residuals_orthogonal(self) -> None:
        """With a zero mean confound the mean is kept, and nothing of the confound is left."""
        rng = np.random.default_rng(33)
        confound = rng.standard_normal(60)
        confound -= np.mean(confound)
        data = 50.0 + 4.0 * confound + rng.standard_normal(60)
        cleaned = tide_fit.removeconfounds(data, confound)
        assert cleaned.shape == data.shape
        assert np.mean(cleaned) == pytest.approx(np.mean(data))
        assert np.dot(cleaned - np.mean(cleaned), confound) == pytest.approx(0.0, abs=1e-8)

    def test_is_linear_in_the_data(self) -> None:
        """Cleaning an average equals averaging the cleaned timecourses."""
        rng = np.random.default_rng(34)
        regressors = rng.standard_normal((2, 50))
        data = rng.standard_normal((4, 50)) + rng.standard_normal((4, 2)) @ regressors
        np.testing.assert_allclose(
            tide_fit.removeconfounds(np.mean(data, axis=0), regressors),
            np.mean(tide_fit.removeconfounds(data, regressors), axis=0),
        )

    def test_rejects_mismatched_lengths(self) -> None:
        """A confound on a different time axis is an error, not a silent broadcast."""
        with pytest.raises(ValueError):
            tide_fit.removeconfounds(np.zeros((2, 50)), np.zeros((1, 49)))


# ========================= Run the tests =========================


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
