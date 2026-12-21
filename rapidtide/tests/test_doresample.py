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
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from rapidtide.resample import doresample
from rapidtide.tests.utils import mse


def paddedsplineorigin(debug: bool = False) -> None:
    """
    Check that padding does not shift the output of any interpolation method.

    The spline methods build their coefficients from the padded vector, so the
    evaluation origin must be the first padded time point, not the first
    original one (audit M25).

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    rng = np.random.default_rng(0)
    tr = 0.5
    timeaxis = np.arange(0.0, 400.0) * tr + 3.0
    freqs = rng.uniform(0.01, 0.15, 30)
    phases = rng.uniform(0.0, 2.0 * np.pi, 30)
    inputsignal = np.sum(
        np.sin(2.0 * np.pi * freqs[:, None] * timeaxis[None, :] + phases[:, None]), axis=0
    )
    shift = 2.25
    truth = np.sum(
        np.sin(2.0 * np.pi * freqs[:, None] * (timeaxis[None, :] - shift) + phases[:, None]),
        axis=0,
    )
    valid = slice(40, -40)
    for method in ["cubic", "quadratic", "univariate"]:
        for padlen in [0, 20]:
            identity = doresample(timeaxis, inputsignal, timeaxis, method=method, padlen=padlen)
            shifted = doresample(
                timeaxis, inputsignal, timeaxis - shift, method=method, padlen=padlen
            )
            if debug:
                print(
                    f"{method=}, {padlen=}: identity maxerr "
                    f"{np.max(np.fabs(identity - inputsignal)):.2e}, shifted maxerr "
                    f"{np.max(np.fabs(shifted[valid] - truth[valid])):.2e}"
                )
            np.testing.assert_allclose(identity, inputsignal, atol=1e-6)
            np.testing.assert_allclose(shifted[valid], truth[valid], atol=0.05)


def test_doresample(debug: bool = False) -> None:
    """
    Verify doresample.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    tr = 1.0
    padtime = 30.0
    padlen = int(padtime // tr)
    testlen = 1000
    shiftdist = 30
    timeaxis = np.arange(0.0, 1.0 * testlen) * tr
    # timecoursein = np.zeros((testlen), dtype='float64')
    timecoursein = np.zeros_like(timeaxis, np.float64)
    midpoint = int(testlen // 2) + 1
    timecoursein[midpoint - 1] = np.float64(1.0)
    timecoursein[midpoint] = np.float64(1.0)
    timecoursein[midpoint + 1] = np.float64(1.0)
    timecoursein -= 0.5

    shiftlist = [-30, -20, -10, 0, 10, 20, 30]

    if debug:
        plt.figure()
        plt.ylim([-1.0, 2.0 * len(shiftlist) + 1.0])
        plt.plot(timecoursein)
        legend = ["Original"]
        offset = 0.0

    for shiftdist in shiftlist:
        # generate the ground truth rolled regressor
        tcrolled = np.float64(np.roll(timecoursein, shiftdist))

        # generate the fast resampled regressor
        tcshifted = doresample(
            timeaxis,
            timecoursein,
            timeaxis - shiftdist,
            method="univariate",
            padlen=padlen,
        )

        # print out all elements
        for i in range(0, len(tcrolled)):
            # print(i, tcrolled[i], tcshifted[i], tcshifted[i] - tcrolled[i])
            pass

        # plot if we are doing that
        if debug:
            offset += 1.0
            plt.plot(tcrolled + offset)
            legend.append("Roll " + str(shiftdist))
            offset += 1.0
            plt.plot(tcshifted + offset)
            legend.append("doresample " + str(shiftdist))

        # do the tests
        msethresh = 1e-6
        aethresh = 2
        assert mse(tcrolled, tcshifted) < msethresh
        np.testing.assert_almost_equal(tcrolled, tcshifted, aethresh)

    if debug:
        plt.legend(legend)
        plt.show()

    paddedsplineorigin(debug=debug)


if __name__ == "__main__":
    mpl.use("TkAgg")
    test_doresample(debug=True)
