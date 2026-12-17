#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np

import rapidtide.simFuncClasses as tide_simFuncClasses
from rapidtide.simfuncfit import _acceptfit, _despecklerange, fitcorr, onesimfuncfit


class _DummyFitter:
    corrtimeaxis = np.linspace(-5.0, 5.0, 101)
    lagmod = 1000.0

    def __init__(self):
        """Initialize the test double for ``_DummyFitter``."""
        self.last_range = None

    def setguess(self, *_args, **_kwargs):
        """
        Set up ``setguess`` for the test.

        Parameters
        ----------
        *_args : object
            Additional positional arguments passed by the caller.
        **_kwargs : object
            Additional keyword arguments passed by the caller.
        """
        return None

    def setrange(self, lagmin, lagmax):
        """
        Set up ``setrange`` for the test.

        Parameters
        ----------
        lagmin : object
            Value supplied as ``lagmin`` by the test case.
        lagmax : object
            Value supplied as ``lagmax`` by the test case.
        """
        self.last_range = (lagmin, lagmax)

    def setlthresh(self, _val):
        """
        Set up ``setlthresh`` for the test.

        Parameters
        ----------
        _val : object
            Value supplied as ``_val`` by the test case.
        """
        return None

    def fit(self, correlationfunc):
        """
        Set up ``fit`` for the test.

        Parameters
        ----------
        correlationfunc : object
            Value supplied as ``correlationfunc`` by the test case.

        Returns
        -------
        tuple
            Values supplied together for the test case.
        """
        maxindex = int(np.argmax(correlationfunc))
        maxlag = float(self.corrtimeaxis[maxindex])
        maxval = float(correlationfunc[maxindex])
        return maxindex, maxlag, maxval, 1.0, 1, 0, maxindex, maxindex


def test_onesimfuncfit_sets_range_around_initiallag_with_despeckle_thresh():
    """Verify onesimfuncfit sets range around initiallag with despeckle thresh."""
    fitter = _DummyFitter()
    corr = np.zeros(101, dtype=float)
    corr[50] = 1.0
    onesimfuncfit(
        corr,
        fitter,
        initiallag=2.0,
        despeckle_thresh=6.0,
    )
    assert fitter.last_range == (-1.0, 5.0)


# ==================== despeckle refit: acceptance (M39) and window clipping (L19) ====================
_TIMEAXIS = np.arange(-40.0, 40.0, 0.1)


def _gausspeak(amp: float, center: float, sigma: float) -> np.ndarray:
    """Make a Gaussian correlation peak on the test time axis.

    Parameters
    ----------
    amp : float
        Peak height.
    center : float
        Peak lag, in seconds.
    sigma : float
        Peak width, in seconds.

    Returns
    -------
    np.ndarray
        The correlation function.
    """
    return amp * np.exp(-((_TIMEAXIS - center) ** 2) / (2.0 * sigma * sigma))


def test_acceptfit_rules():
    """A despeckle refit is stored only when it succeeded."""
    # outside despeckling every fit is stored, even a failed one
    assert _acceptfit(False, 0, 0x0400)
    # clean success
    assert _acceptfit(True, 1, 0x0000)
    # initial-estimate width flags do not fail the fit
    assert _acceptfit(True, 1, 0x0004)
    assert _acceptfit(True, 1, 0x0008)
    # fitted-width failures zero the fit and must not overwrite a good one (M39)
    assert not _acceptfit(True, 0, 0x0400)
    assert not _acceptfit(True, 0, 0x0800)
    # ...even if zerooutbadfit was off and the lag survived, the mask value is 0
    assert not _acceptfit(True, 0, 0x0004)
    # any other flag is a failure, whatever the mask value
    assert not _acceptfit(True, 1, 0x2000)
    assert not _acceptfit(True, 1, 0x0001)


def test_despecklerange_clips_to_search_range():
    """The despeckle window never extends past the global search range (L19)."""
    assert _despecklerange(5.0, 6.0) == (2.0, 8.0)
    assert _despecklerange(5.0, 6.0, -30.0, 30.0) == (2.0, 8.0)
    assert _despecklerange(29.0, 5.0, -30.0, 30.0) == (26.5, 30.0)
    assert _despecklerange(-29.0, 5.0, -30.0, 30.0) == (-30.0, -26.5)
    # a window wholly outside the search range falls back to the full range
    assert _despecklerange(40.0, 5.0, -30.0, 30.0) == (-30.0, 30.0)


def test_onesimfuncfit_clips_range_to_lag_limits():
    """onesimfuncfit hands the clipped window to the fitter."""
    fitter = _DummyFitter()
    corr = np.zeros(101, dtype=float)
    corr[50] = 1.0
    onesimfuncfit(corr, fitter, initiallag=4.0, despeckle_thresh=6.0, lagmin=-5.0, lagmax=5.0)
    assert fitter.last_range == (1.0, 5.0)


def _despeckle_fitcorr(nprocs: int, alwaysmultiproc: bool) -> dict:
    """Run a despeckle fitcorr pass with the real fitter over three synthetic voxels.

    Every voxel starts with a good fit at a known lag.  Voxel 0 refits to a peak too narrow
    to fit (M39), voxel 1 refits to a peak just past the search range (L19), and voxel 2
    refits cleanly.

    Parameters
    ----------
    nprocs : int
        Number of processes for fitcorr.
    alwaysmultiproc : bool
        Force the multiprocessing path.

    Returns
    -------
    dict
        The output arrays and the fitter.
    """
    corrout = np.vstack(
        [_gausspeak(0.5, 5.0, 0.12), _gausspeak(0.6, 31.0, 2.0), _gausspeak(0.6, 5.0, 2.0)]
    )
    numvox = corrout.shape[0]
    fitter = tide_simFuncClasses.SimilarityFunctionFitter(
        corrtimeaxis=_TIMEAXIS, lagmin=-30.0, lagmax=30.0
    )
    out = {
        "lagmask": np.ones(numvox, dtype=np.uint16),
        "failimage": np.zeros(numvox, dtype=np.uint32),
        "lagtimes": np.array([4.0, 28.0, 4.0]),
        "lagstrengths": np.array([0.4, 0.4, 0.4]),
        "lagsigma": np.array([2.0, 2.0, 2.0]),
        "gaussout": np.zeros_like(corrout),
        "windowout": np.zeros_like(corrout),
        "R2": np.full(numvox, 0.16),
    }
    fitcorr(
        _TIMEAXIS,
        fitter,
        corrout,
        out["lagmask"],
        out["failimage"],
        out["lagtimes"],
        out["lagstrengths"],
        out["lagsigma"],
        out["gaussout"],
        out["windowout"],
        out["R2"],
        despeckling=True,
        nprocs=nprocs,
        alwaysmultiproc=alwaysmultiproc,
        showprogressbar=False,
        despeckle_thresh=5.0,
        initiallags=np.array([5.0, 29.0, 5.0]),
    )
    out["fitter"] = fitter
    return out


def _check_despeckle_result(out: dict) -> None:
    """Check the outcome of _despeckle_fitcorr.

    Parameters
    ----------
    out : dict
        The result of _despeckle_fitcorr.

    Returns
    -------
    None
    """
    # M39: the failed narrow-peak refit must not erase voxel 0's good fit
    assert out["lagmask"][0] == 1
    assert out["lagtimes"][0] == 4.0
    assert out["lagstrengths"][0] == 0.4
    # L19: voxel 1 must not end up outside the search range
    assert -30.0 <= out["lagtimes"][1] <= 30.0
    assert out["lagmask"][1] == 1
    # a clean refit is still accepted
    np.testing.assert_allclose(out["lagtimes"][2], 5.0, atol=1e-3)
    np.testing.assert_allclose(out["lagstrengths"][2], 0.6, atol=1e-3)
    # the fitter is left with its full search range
    assert (out["fitter"].lagmin, out["fitter"].lagmax) == (-30.0, 30.0)


def test_fitcorr_despeckle_singleproc():
    """Despeckle refits in the single-process path keep good fits and stay in range."""
    _check_despeckle_result(_despeckle_fitcorr(nprocs=1, alwaysmultiproc=False))


def test_fitcorr_despeckle_multiproc():
    """Despeckle refits in the multiprocess path keep good fits and stay in range."""
    _check_despeckle_result(_despeckle_fitcorr(nprocs=2, alwaysmultiproc=True))


def test_onesimfuncfit_fixed_delay_reads_the_nearest_sample():
    """A fixed delay is read off the lag axis at its nearest sample, and one beyond the
    axis reads the end sample instead of indexing past it (audit M10)."""
    fitter = _DummyFitter()
    corr = np.arange(101, dtype=float)  # each value is its own index
    for thedelay, theindex in (
        (1.0, 60),  # on a sample
        (0.04, 50),  # nearer the sample below; bisect_left took the one above
        (0.06, 51),  # nearer the sample above
        (-5.0, 0),
        (5.0, 100),
        (7.0, 100),  # past the end of the axis: used to raise IndexError
        (-7.0, 0),
    ):
        maxindex, maxlag, maxval, maxsigma, maskval, peakstart, peakend, failreason = (
            onesimfuncfit(corr, fitter, fixdelay=True, initialdelayvalue=thedelay)
        )
        assert maxindex == theindex
        assert maxval == float(theindex)
        assert maxlag == thedelay
        assert peakstart == peakend == theindex
        assert maskval == 1
        assert failreason == 0
