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
"""Regression tests: ``--refineprenorm mean`` divides by each voxel's real mean.

alignvoxels demeans every timecourse before shifting it, and prenorm then divided each
shifted timecourse by its own mean.  That mean is a residual near zero, of either sign,
so mean prenormalization flipped the sign of about half the voxels at random and gave a
few of them enormous weights.  The refiner now records each voxel's mean before
alignment and prenorm divides by that.
"""

from typing import Any

import numpy as np
import pytest

from rapidtide.refineRegressorFuncs import prenorm
from rapidtide.tests.test_refineregressor_thresholds import (
    FMRITR,
    NUMPADTRS,
    NUMTIMEPOINTS,
    NUMVOXELS,
    _makerefiner,
)


def refiner_mean_prenorm_divides_by_the_voxel_means(debug: bool = False) -> None:
    """Voxels with the same fractional signal come out the same after mean prenorm.

    Every voxel holds the same signal as a fraction of its mean, but the means range
    over an order of magnitude.  Dividing by the real means makes all the aligned,
    prenormalized timecourses identical, with the signal's fractional size.  Dividing
    by the demeaned timecourses' own means gives scattered sizes and signs.

    Parameters
    ----------
    debug : bool, optional
        Print the spread of the results. Default: False

    Returns
    -------
    None
    """
    thetimes = np.arange(NUMTIMEPOINTS) * FMRITR
    thesignal = 0.01 * np.sin(2.0 * np.pi * 0.03 * thetimes)
    themeans = np.linspace(500.0, 5000.0, NUMVOXELS)
    thedata = themeans[:, None] * (1.0 + thesignal[None, :])

    refiner = _makerefiner()
    try:
        refiner.refineprenorm = "mean"
        refiner.refinemask = np.ones(NUMVOXELS)
        refiner.alignvoxels(thedata, FMRITR, np.zeros(NUMVOXELS))
        np.testing.assert_allclose(refiner.voxelmeans, np.mean(thedata, axis=1))
        refiner.prenormalize(
            np.zeros(NUMVOXELS), np.full(NUMVOXELS, 0.5), np.full(NUMVOXELS, 0.25)
        )

        thetcs = refiner.paddedshiftedtcs[:, NUMPADTRS:-NUMPADTRS]
        # every voxel matches the first, and has the signal's fractional amplitude
        np.testing.assert_allclose(thetcs, np.tile(thetcs[0], (NUMVOXELS, 1)), atol=1e-12)
        np.testing.assert_allclose(np.std(thetcs[0]), np.std(thesignal), rtol=0.05)
        if debug:
            print(
                "refiner_mean_prenorm_divides_by_the_voxel_means: std range "
                f"{np.min(np.std(thetcs, axis=1)):.4g} - {np.max(np.std(thetcs, axis=1)):.4g}"
            )
    finally:
        refiner.cleanup()


def prenorm_mean_needs_the_voxel_means(debug: bool = False) -> None:
    """Mean prenormalization refuses to run without the pre-alignment means.

    Parameters
    ----------
    debug : bool, optional
        Unused. Default: False

    Returns
    -------
    None
    """
    nvoxels = 4
    with pytest.raises(ValueError, match="voxel means"):
        prenorm(
            np.ones((nvoxels, 10)),
            np.ones(nvoxels),
            np.zeros(nvoxels),
            5.0,
            np.ones(nvoxels),
            np.ones(nvoxels),
            "mean",
            "R",
        )
    if debug:
        print("prenorm_mean_needs_the_voxel_means passed")


def test_refineregressor_prenorm(debug: bool = False) -> None:
    """Run all refiner prenormalization regression tests.

    Parameters
    ----------
    debug : bool, optional
        Print diagnostic output. Default: False

    Returns
    -------
    None
    """
    refiner_mean_prenorm_divides_by_the_voxel_means(debug=debug)
    prenorm_mean_needs_the_voxel_means(debug=debug)


if __name__ == "__main__":
    test_refineregressor_prenorm(debug=True)
