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
import numpy as np
from numpy.typing import NDArray

import rapidtide.linfitfiltpass as tide_linfitfiltpass
import rapidtide.workflows.regressfrommaps as tide_regressfrommaps


class SineLagTCGenerator:
    """Stand-in for the lagged timecourse generator: a fixed broadband signal."""

    def yfromx(self, x: NDArray) -> NDArray:
        """
        Evaluate the generator signal.

        Parameters
        ----------
        x : NDArray
            Time points, in seconds.

        Returns
        -------
        NDArray
            Signal value at each time point.
        """
        return np.sin(2.0 * np.pi * 0.05 * x) + 0.5 * np.sin(2.0 * np.pi * 0.13 * x + 0.7)


def _get_evset(regressderivs: int, nvox: int = 4, nt: int = 50) -> tuple[NDArray, NDArray]:
    """
    Run regressfrommaps up to the point where it returns the EV set.

    Parameters
    ----------
    regressderivs : int
        Number of derivative regressors to add.
    nvox : int, optional
        Number of voxels. Default is 4.
    nt : int, optional
        Number of timepoints. Default is 50.

    Returns
    -------
    tuple of NDArray
        The EV set returned by regressfrommaps, and the time axis used.
    """
    xaxis = np.arange(nt, dtype=np.float64) * 2.0
    fmri = np.random.RandomState(0).randn(nvox, nt)
    zeros = np.zeros(nvox)
    _, _, evset = tide_regressfrommaps.regressfrommaps(
        fmri,
        np.arange(nvox),
        xaxis,
        np.zeros(nvox),
        np.ones(nvox),
        SineLagTCGenerator(),
        "glm",
        "dummy",
        1.0,
        zeros.copy(),
        zeros.copy(),
        zeros.copy(),
        np.zeros((nvox, regressderivs + 1)),
        np.zeros((nvox, regressderivs + 1)),
        np.zeros_like(fmri),
        np.zeros_like(fmri),
        np.zeros_like(fmri),
        None,
        None,
        0.0,
        False,
        regressderivs=regressderivs,
        showprogressbar=False,
        saveEVsandquit=True,
    )
    return evset, xaxis


def evset_matches_derivs(debug: bool = False) -> None:
    """
    Check that the EV set has one column per regressor, in order, for any derivative count.

    Parameters
    ----------
    debug : bool, optional
        Print shapes. Default is False.

    Returns
    -------
    None
    """
    for regressderivs in [1, 2, 3]:
        evset, xaxis = _get_evset(regressderivs)
        baseev = SineLagTCGenerator().yfromx(xaxis)
        expected = tide_linfitfiltpass.makevoxelspecificderivs(
            baseev.reshape((1, -1)), regressderivs
        )[0]
        if debug:
            print(f"{regressderivs=}, {evset.shape=}, {expected.shape=}")
        assert evset.shape == (len(xaxis), regressderivs + 1)
        np.testing.assert_allclose(evset, expected)
        np.testing.assert_allclose(evset[:, 0], baseev)


def evset_noderivs(debug: bool = False) -> None:
    """
    Check that with no derivatives the EV set is just the base regressor.

    Parameters
    ----------
    debug : bool, optional
        Print shapes. Default is False.

    Returns
    -------
    None
    """
    evset, xaxis = _get_evset(0)
    if debug:
        print(f"{evset.shape=}")
    np.testing.assert_allclose(evset, SineLagTCGenerator().yfromx(xaxis))


def test_regressfrommaps(debug: bool = False) -> None:
    """
    Run all regressfrommaps tests.

    Parameters
    ----------
    debug : bool, optional
        Print diagnostic output. Default is False.

    Returns
    -------
    None
    """
    evset_matches_derivs(debug=debug)
    evset_noderivs(debug=debug)


if __name__ == "__main__":
    test_regressfrommaps(debug=True)
