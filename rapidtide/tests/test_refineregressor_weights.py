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
"""Regression tests: the refiner's weighted average uses weights that match its timecourses.

The refiner averages the padded, shifted timecourses, but it used to hand dorefine the
unpadded timeshift weights.  With ``--refinetype weighted_average`` the padded average
was then divided by an unpadded weight sum, and every run died with a broadcast
ValueError.  Passing the padded weights was not enough on its own: the average was not
weighted, only divided by the mean weight, which is near zero in the padding, so the
regressor's ends blew up.  weighted_average is now a true weighted mean.
"""

import os
from typing import Any

import numpy as np
import pytest

import rapidtide.miscmath as tide_math
from rapidtide.refineRegressorFuncs import dorefine
from rapidtide.tests.test_refineregressor_stopping import (
    _paddedregressor,
    _PassThroughFilter,
    _readyrefiner,
)
from rapidtide.tests.test_refineregressor_thresholds import (
    FMRITR,
    NUMPADTRS,
    NUMTIMEPOINTS,
    NUMVOXELS,
)


def refine_weighted_average_uses_padded_weights(tmp_path: Any, debug: bool = False) -> None:
    """A weighted-average pass is a true weighted mean over the padded timecourses.

    The weights mirror what timeshift produces: 1 over each voxel's real data and 0 in
    the padding, where the timecourses hold reflected data (here, the signal plus an
    offset).  Half the voxels are also "shifted out" over their first few data samples,
    where they hold the offset signal with a slightly negative (ringing) weight.  The
    weighted mean must give the signal wherever any voxel has real data, ignore the
    shifted-out samples, and fall back to the plain mean in the padding.  The old
    formula divided the plain mean by the mean weight, which blows up in the padding.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the files refine() writes.
    debug : bool, optional
        Print the largest error. Default: False

    Returns
    -------
    None
    """
    refiner = _readyrefiner(tmp_path, "weighted")
    try:
        refiner.refinetype = "weighted_average"
        paddedlen = NUMTIMEPOINTS + 2 * NUMPADTRS
        numshiftedout = 5
        thesignal = _paddedregressor(3)
        offset = 3.0
        thetcs = np.tile(thesignal, (NUMVOXELS, 1))
        theweights = np.zeros((NUMVOXELS, paddedlen))
        theweights[:, NUMPADTRS:-NUMPADTRS] = 1.0
        thetcs[:, :NUMPADTRS] += offset
        thetcs[:, -NUMPADTRS:] += offset
        shiftedout = slice(NUMPADTRS, NUMPADTRS + numshiftedout)
        thetcs[NUMVOXELS // 2 :, shiftedout] += offset
        theweights[NUMVOXELS // 2 :, shiftedout] = -0.05
        refiner.paddedshiftedtcs[:, :] = thetcs
        refiner.paddedweights[:, :] = theweights
        # the unpadded buffers hold the cropped versions, as alignvoxels leaves them
        refiner.shiftedtcs[:, :] = thetcs[:, NUMPADTRS:-NUMPADTRS]
        refiner.weights[:, :] = theweights[:, NUMPADTRS:-NUMPADTRS]

        theinitial = tide_math.stdnormalize(_paddedregressor(0)[NUMPADTRS:-NUMPADTRS])
        dummy, outdict, previous, dummy2, dummy3, dummy4, dummy5, dummy6 = refiner.refine(
            _PassThroughFilter(),
            FMRITR,
            1,
            np.ones(NUMVOXELS),
            np.zeros(NUMVOXELS),
            theinitial,
            NUMVOXELS,
        )
        assert outdict["refinemasksize_pass1"] == NUMVOXELS
        theexpected = thesignal.copy()
        theexpected[:NUMPADTRS] += offset
        theexpected[-NUMPADTRS:] += offset
        np.testing.assert_allclose(refiner.paddedoutputdata, theexpected, atol=1e-10)
        np.testing.assert_allclose(
            previous, tide_math.stdnormalize(thesignal[NUMPADTRS:-NUMPADTRS]), atol=1e-10
        )
        if debug:
            print(
                "refine_weighted_average_uses_padded_weights: max error "
                f"{np.max(np.fabs(refiner.paddedoutputdata - theexpected))}"
            )
    finally:
        refiner.cleanup()


def dorefine_rejects_mismatched_weights(tmp_path: Any, debug: bool = False) -> None:
    """dorefine names the shape mismatch instead of failing deep inside numpy.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for any files dorefine writes.
    debug : bool, optional
        Unused. Default: False

    Returns
    -------
    None
    """
    paddedlen = NUMTIMEPOINTS + 2 * NUMPADTRS
    thetcs = np.tile(_paddedregressor(1), (NUMVOXELS, 1))
    for refinetype in ("weighted_average", "unweighted_average"):
        with pytest.raises(ValueError, match="does not match timecourse shape"):
            dorefine(
                thetcs,
                np.ones(NUMVOXELS),
                np.ones((NUMVOXELS, NUMTIMEPOINTS)),
                _PassThroughFilter(),
                FMRITR,
                1,
                np.ones(NUMVOXELS),
                np.zeros(NUMVOXELS),
                refinetype,
                1.0 / FMRITR,
                os.path.join(str(tmp_path), "mismatch"),
            )
    # matching shapes go through
    volumetotal, outputdata = dorefine(
        thetcs,
        np.ones(NUMVOXELS),
        np.ones((NUMVOXELS, paddedlen)),
        _PassThroughFilter(),
        FMRITR,
        1,
        np.ones(NUMVOXELS),
        np.zeros(NUMVOXELS),
        "weighted_average",
        1.0 / FMRITR,
        os.path.join(str(tmp_path), "match"),
    )
    assert volumetotal == NUMVOXELS
    np.testing.assert_allclose(outputdata, _paddedregressor(1), atol=1e-10)
    if debug:
        print("dorefine_rejects_mismatched_weights passed")


def test_refineregressor_weights(tmp_path: Any, debug: bool = False) -> None:
    """Run all refiner weight regression tests.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the files the tests write.
    debug : bool, optional
        Print diagnostic output. Default: False

    Returns
    -------
    None
    """
    refine_weighted_average_uses_padded_weights(tmp_path, debug=debug)
    dorefine_rejects_mismatched_weights(tmp_path, debug=debug)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as thedir:
        test_refineregressor_weights(Path(thedir), debug=True)
