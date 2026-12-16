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
"""Regression tests: how the regressor refiner decides to stop, and what it compares.

Three faults used to live here.  In convergence mode a pass that had not converged left
``refinestopreason`` unset, so every ``--convergencethresh`` run with more than one pass
died with an UnboundLocalError.  The regressor handed on to the next pass was reset to
zeros (and dropped by the caller), so every pass was compared with the initial
regressor rather than the previous one.  And an ``else`` attached to the wrong ``if``
labelled every normal stop "emptymask", which suppressed the refine mask output.
"""

import os
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

import rapidtide.miscmath as tide_math
from rapidtide.tests.test_refineregressor_thresholds import (
    FMRITR,
    NUMPADTRS,
    NUMTIMEPOINTS,
    NUMVOXELS,
    _makerefiner,
)

_DOREFINE = "rapidtide.workflows.refineRegressor.tide_refineRegressorFuncs.dorefine"


class _PassThroughFilter:
    """A prefilter that leaves its input unchanged."""

    def apply(self, samplerate: float, data: np.ndarray) -> np.ndarray:
        """Return the data unchanged.

        Parameters
        ----------
        samplerate : float
            Ignored.
        data : np.ndarray
            The timecourse.

        Returns
        -------
        np.ndarray
            ``data`` itself.
        """
        return data


def _paddedregressor(seed: int) -> np.ndarray:
    """Return a padded, smooth test regressor.

    Parameters
    ----------
    seed : int
        Phase seed, so different seeds give different regressors.

    Returns
    -------
    np.ndarray
        The regressor, NUMTIMEPOINTS + 2 * NUMPADTRS long.
    """
    thetimes = np.arange(NUMTIMEPOINTS + 2 * NUMPADTRS) * FMRITR
    return np.sin(2.0 * np.pi * 0.02 * thetimes + 0.3 * seed) + 0.5 * np.sin(
        2.0 * np.pi * 0.05 * thetimes + seed
    )


def _readyrefiner(tmp_path: Any, thename: str) -> Any:
    """Build a refiner in the state makemask() would leave it in.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the files refine() writes.
    thename : str
        Output file root within tmp_path.

    Returns
    -------
    RegressorRefiner
        The refiner, with an all-voxel refine mask and no failures counted.
    """
    refiner = _makerefiner()
    refiner.outputname = os.path.join(str(tmp_path), thename)
    refiner.refinemask = np.ones(NUMVOXELS)
    refiner.locationfails = refiner.ampfails = refiner.lagfails = refiner.sigmafails = 0
    return refiner


def _refineonce(refiner: Any, thepass: int, theregressor: np.ndarray, previous: np.ndarray):
    """Run one refine() call with dorefine returning a chosen regressor.

    Parameters
    ----------
    refiner : RegressorRefiner
        The refiner.
    thepass : int
        Pass number.
    theregressor : np.ndarray
        The padded regressor dorefine should "produce".
    previous : np.ndarray
        The regressor the pass started from.

    Returns
    -------
    tuple
        Whatever refine() returns.
    """
    with patch(_DOREFINE, return_value=(NUMVOXELS, theregressor.copy())):
        return refiner.refine(
            _PassThroughFilter(),
            FMRITR,
            thepass,
            np.ones(NUMVOXELS),
            np.zeros(NUMVOXELS),
            previous,
            NUMVOXELS,
        )


def stopdecision_covers_every_case(debug: bool = False) -> None:
    """Every branch of the stop decision returns a stop flag and a reason.

    Parameters
    ----------
    debug : bool, optional
        Print the decisions. Default: False

    Returns
    -------
    None
    """
    refiner = _makerefiner()
    try:
        refiner.passes, refiner.maxpasses = 3, 4
        refiner.convergencethresh = None
        assert refiner.stopdecision(1, 1.0) == (False, None)
        assert refiner.stopdecision(3, 1.0) == (True, "passesreached")
        refiner.convergencethresh = 0.01
        # not yet converged: this case used to leave the reason unset
        assert refiner.stopdecision(1, 1.0) == (False, None)
        assert refiner.stopdecision(2, 0.001) == (True, "convergence")
        assert refiner.stopdecision(4, 1.0) == (True, "maxpassesreached")
        assert refiner.stopdecision(4, 0.001) == (True, "maxpassesreached")
        if debug:
            print("stopdecision_covers_every_case: ok")
    finally:
        refiner.cleanup()


def refine_compares_consecutive_passes(tmp_path: Any, debug: bool = False) -> None:
    """Each pass is compared with the previous pass's regressor, and stops are not failures.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the files refine() writes.
    debug : bool, optional
        Print the differences. Default: False

    Returns
    -------
    None
    """
    refiner = _readyrefiner(tmp_path, "stopping")
    try:
        refiner.passes, refiner.maxpasses, refiner.convergencethresh = 3, 4, 1e-6
        theinitial = tide_math.stdnormalize(_paddedregressor(0)[NUMPADTRS:-NUMPADTRS])
        first, second = _paddedregressor(1), _paddedregressor(2)
        normfirst = tide_math.stdnormalize(first[NUMPADTRS:-NUMPADTRS])
        normsecond = tide_math.stdnormalize(second[NUMPADTRS:-NUMPADTRS])

        # pass 1 starts from the initial regressor and hands its own regressor on
        dummy, outdict1, previous, dummy2, dummy3, stop1, reason1, dummy4 = _refineonce(
            refiner, 1, first, theinitial
        )
        np.testing.assert_allclose(
            outdict1["regressormse_pass01"], np.mean(np.square(theinitial - normfirst))
        )
        np.testing.assert_allclose(previous, normfirst)
        assert (stop1, reason1) == (False, None)

        # pass 2 is compared with pass 1, not with the initial regressor or with zeros
        dummy, outdict2, previous, dummy2, dummy3, stop2, reason2, dummy4 = _refineonce(
            refiner, 2, second, previous
        )
        np.testing.assert_allclose(
            outdict2["regressormse_pass02"], np.mean(np.square(normfirst - normsecond))
        )
        assert (stop2, reason2) == (False, None)

        # an unchanged regressor has converged, and that is reported as a normal stop
        # (the misplaced else used to relabel every stop "emptymask")
        dummy, outdict3, dummy1, dummy2, dummy3, stop3, reason3, dummy4 = _refineonce(
            refiner, 3, second, previous
        )
        assert outdict3["regressormse_pass03"] < 1e-12
        assert (stop3, reason3) == (True, "convergence")
        if debug:
            print(f"refine_compares_consecutive_passes: {outdict2['regressormse_pass02']=}")
    finally:
        refiner.cleanup()


def refine_rejects_an_empty_refinement(tmp_path: Any, debug: bool = False) -> None:
    """No refined voxels is an error, not an undefined variable further on.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for any files refine() writes.
    debug : bool, optional
        Unused. Default: False

    Returns
    -------
    None
    """
    refiner = _readyrefiner(tmp_path, "empty")
    try:
        with patch(_DOREFINE, return_value=(0, _paddedregressor(1))):
            with pytest.raises(ValueError, match="no voxels were refined"):
                refiner.refine(
                    _PassThroughFilter(),
                    FMRITR,
                    1,
                    np.ones(NUMVOXELS),
                    np.zeros(NUMVOXELS),
                    np.zeros(NUMTIMEPOINTS),
                    NUMVOXELS,
                )
    finally:
        refiner.cleanup()


def test_refineregressor_stopping(tmp_path: Any, debug: bool = False) -> None:
    """Run all refiner stopping regression tests.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the files refine() writes.
    debug : bool, optional
        Print diagnostic output. Default: False

    Returns
    -------
    None
    """
    stopdecision_covers_every_case(debug=debug)
    refine_compares_consecutive_passes(tmp_path, debug=debug)
    refine_rejects_an_empty_refinement(tmp_path, debug=debug)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as thedir:
        test_refineregressor_stopping(Path(thedir), debug=True)
