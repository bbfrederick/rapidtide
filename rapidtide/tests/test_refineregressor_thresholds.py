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
"""Regression tests: the regressor refiner must use the current pass's ampthresh and offsettime.

The refiner used to keep the values it was constructed with, so the significance-derived
ampthresh and the refineoffset shift were reported in the run options but never applied.
"""

from typing import Any, Tuple
from unittest.mock import MagicMock, patch

import numpy as np

import rapidtide.util as tide_util
import rapidtide.workflows.refineRegressor as tide_refineRegressor

NUMVOXELS = 400
NUMTIMEPOINTS = 60
NUMPADTRS = 10
FMRITR = 2.0


class _StopAfterAlign(Exception):
    """Raised by the patched alignvoxels to end refineRegressor early."""


def _makerefiner(
    ampthresh: float = 0.3, offsettime: float = 0.0, lagmaskside: str = "both"
) -> Any:
    """Build a small, non-shared-memory RegressorRefiner.

    Parameters
    ----------
    ampthresh : float, optional
        Construction-time amplitude threshold. Default: 0.3
    offsettime : float, optional
        Construction-time offset time in seconds. Default: 0.0
    lagmaskside : str, optional
        Which side of offsettime lags may fall on: "upper", "lower" or "both".
        Default: "both"

    Returns
    -------
    RegressorRefiner
        The refiner.
    """
    tide_util.logmem()  # initialize the memory logger, as the workflow does
    paddedlen = NUMTIMEPOINTS + 2 * NUMPADTRS
    initial_fmri_x = np.arange(NUMTIMEPOINTS) * FMRITR
    paddedinitial_fmri_x = (np.arange(paddedlen) - NUMPADTRS) * FMRITR
    return tide_refineRegressor.RegressorRefiner(
        (NUMVOXELS, NUMTIMEPOINTS),
        (NUMVOXELS, paddedlen),
        12345,
        "unused",
        initial_fmri_x,
        paddedinitial_fmri_x,
        initial_fmri_x,
        sharedmem=False,
        offsettime=offsettime,
        ampthresh=ampthresh,
        lagmaskside=lagmaskside,
        lagminthresh=0.25,
        lagmaxthresh=3.0,
        LGR=MagicMock(),
        nprocs=1,
        showprogressbar=False,
        padtrs=NUMPADTRS,
    )


def _makelagmaps() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Make lag maps with known strength and delay structure.

    Half the voxels have strength 0.35 and half 0.45.  Lag times are spread uniformly over
    1.0 to 4.0 s, so where the 0.25 to 3.0 s lag window sits depends on offsettime.

    Returns
    -------
    tuple
        (lagstrengths, lagtimes, lagsigma, fitmask)
    """
    lagstrengths = np.where(np.arange(NUMVOXELS) % 2 == 0, 0.35, 0.45)
    lagtimes = np.linspace(1.0, 4.0, NUMVOXELS)
    lagsigma = np.full(NUMVOXELS, 5.0)
    fitmask = np.ones(NUMVOXELS, dtype=np.uint16)
    return lagstrengths, lagtimes, lagsigma, fitmask


def setthresholds_updates_makemask(debug: bool = False) -> None:
    """The real refine mask must follow ampthresh and offsettime set after construction.

    Parameters
    ----------
    debug : bool, optional
        Print mask sizes. Default: False

    Returns
    -------
    None
    """
    lagstrengths, lagtimes, lagsigma, fitmask = _makelagmaps()
    refiner = _makerefiner(ampthresh=0.3, offsettime=0.0)
    try:
        refiner.makemask(lagstrengths, lagtimes, lagsigma, fitmask)
        before = refiner.getrefinemask().copy()

        # raise ampthresh above the weaker half of the voxels
        refiner.setthresholds(0.4, 0.0)
        refiner.makemask(lagstrengths, lagtimes, lagsigma, fitmask)
        afteramp = refiner.getrefinemask().copy()
        if debug:
            print(f"{before.sum()=}, {afteramp.sum()=}")
        assert afteramp.sum() < before.sum()
        assert np.all(lagstrengths[afteramp > 0] >= 0.4)

        # shift offsettime: the lag window must move with it
        refiner.setthresholds(0.4, 1.0)
        refiner.makemask(lagstrengths, lagtimes, lagsigma, fitmask)
        aftershift = refiner.getrefinemask().copy()
        inmask = lagtimes[aftershift > 0]
        if debug:
            print(f"{aftershift.sum()=}, lag range {inmask.min()} to {inmask.max()}")
        assert np.all(np.fabs(inmask - 1.0) > 0.25)
        assert np.all(np.fabs(inmask - 1.0) < 3.0)
        # voxels just above 3.0 s are only in the window once it is centered at 1.0 s
        assert np.any((lagtimes > 3.0) & (aftershift > 0))
        assert not np.any((lagtimes > 3.0) & (afteramp > 0))
    finally:
        refiner.cleanup()


def setthresholds_updates_alignvoxels(debug: bool = False) -> None:
    """alignvoxels must align to the offsettime set after construction.

    Parameters
    ----------
    debug : bool, optional
        Print the captured offset. Default: False

    Returns
    -------
    None
    """
    refiner = _makerefiner(offsettime=0.0)
    try:
        refiner.refinemask = np.ones(NUMVOXELS, dtype=np.uint16)
        refiner.setthresholds(0.3, 0.75)
        with patch.object(
            tide_refineRegressor.tide_refineRegressorFuncs, "alignvoxels", return_value=NUMVOXELS
        ) as mockalign:
            refiner.alignvoxels(np.zeros((NUMVOXELS, NUMTIMEPOINTS)), FMRITR, np.zeros(NUMVOXELS))
        if debug:
            print(f"{mockalign.call_args.kwargs['offsettime']=}")
        assert mockalign.call_args.kwargs["offsettime"] == 0.75
    finally:
        refiner.cleanup()


def _makeoptiondict(ampthresh: float) -> dict:
    """Make the run options refineRegressor reads before alignment.

    Parameters
    ----------
    ampthresh : float
        Amplitude threshold for this pass, as the significance step would set it.

    Returns
    -------
    dict
        The options.
    """
    return {
        "refineoffset": True,
        "histlen": 100,
        "pickleft": True,
        "pickleftthresh": 0.33,
        "offsettime": 0.0,
        "offsettime_total": 0.0,
        "ampthresh": ampthresh,
        "refinedespeckled": True,
        "despeckle_passes": 0,
        "nprocs_refine": 1,
        "threaddebug": False,
        "mklthreads": 1,
    }


def refineregressor_pushes_current_thresholds(debug: bool = False) -> None:
    """refineRegressor must hand this pass's ampthresh and offsettime to the refiner.

    The offset comes from the lag histogram (C1), and must be the center of the peak bin
    (L1): the lag times cluster at 2.05 s, the center of a 0.04 s bin.

    Parameters
    ----------
    debug : bool, optional
        Print the captured values. Default: False

    Returns
    -------
    None
    """
    rng = np.random.RandomState(11)
    lagstrengths = np.full(NUMVOXELS, 0.5)
    lagtimes = np.concatenate(
        [np.full(NUMVOXELS // 2, 2.05), rng.uniform(0.0, 4.0, NUMVOXELS - NUMVOXELS // 2)]
    )
    lagtimes[0], lagtimes[1] = 0.0, 4.0  # pin the histogram range to (0, 4)
    lagsigma = np.full(NUMVOXELS, 5.0)
    fitmask = np.ones(NUMVOXELS, dtype=np.uint16)
    optiondict = _makeoptiondict(ampthresh=0.42)

    refiner = _makerefiner(ampthresh=0.3, offsettime=0.0)
    captured = {}

    def capture(*args: Any, **kwargs: Any) -> None:
        captured["ampthresh"] = refiner.ampthresh
        captured["offsettime"] = refiner.offsettime
        raise _StopAfterAlign

    try:
        with patch.object(refiner, "alignvoxels", side_effect=capture):
            try:
                tide_refineRegressor.refineRegressor(
                    MagicMock(),
                    MagicMock(),
                    1,
                    optiondict,
                    fitmask,
                    None,
                    None,
                    None,
                    None,
                    np.zeros(NUMVOXELS),
                    np.arange(NUMVOXELS),
                    refiner,
                    lagtimes,
                    lagstrengths,
                    lagsigma,
                    np.zeros((NUMVOXELS, NUMTIMEPOINTS)),
                    FMRITR,
                    None,
                    None,
                    None,
                    None,
                    NUMPADTRS,
                    "unused",
                    None,
                    None,
                )
            except _StopAfterAlign:
                pass
        if debug:
            print(f"{captured=}, {optiondict['offsettime']=}")
        assert captured, "refineRegressor never reached alignvoxels"
        assert captured["ampthresh"] == 0.42
        assert captured["offsettime"] == optiondict["offsettime"]
        np.testing.assert_allclose(captured["offsettime"], 2.06, atol=1e-9)
    finally:
        refiner.cleanup()


def makemask_honours_lagmaskside(debug: bool = False) -> None:
    """--refineupperlag and --refinelowerlag must restrict the refine mask (audit M1).

    The refiner used to drop lagmaskside and always built a two-sided mask.  With
    offsettime 2.5 s the lags (1.0 to 4.0 s) sit symmetrically around it, so the
    upper mask takes only lags above 2.75 s, the lower only lags below 2.25 s, and
    both together make the two-sided mask.

    Parameters
    ----------
    debug : bool, optional
        Print mask sizes. Default: False

    Returns
    -------
    None
    """
    lagstrengths, lagtimes, lagsigma, fitmask = _makelagmaps()
    themasks = {}
    for theside in ("both", "upper", "lower"):
        refiner = _makerefiner(ampthresh=0.3, offsettime=2.5, lagmaskside=theside)
        try:
            refiner.makemask(lagstrengths, lagtimes, lagsigma, fitmask)
            themasks[theside] = refiner.getrefinemask() > 0
        finally:
            refiner.cleanup()
        if debug:
            print(f"{theside}: {themasks[theside].sum()} voxels")
    assert np.any(themasks["upper"]) and np.any(themasks["lower"])
    assert np.all(lagtimes[themasks["upper"]] > 2.75)
    assert np.all(lagtimes[themasks["lower"]] < 2.25)
    np.testing.assert_array_equal(themasks["both"], themasks["upper"] | themasks["lower"])


def test_refineregressor_thresholds(debug: bool = False) -> None:
    """Run all refiner threshold regression tests.

    Parameters
    ----------
    debug : bool, optional
        Print diagnostic output. Default: False

    Returns
    -------
    None
    """
    setthresholds_updates_makemask(debug=debug)
    setthresholds_updates_alignvoxels(debug=debug)
    refineregressor_pushes_current_thresholds(debug=debug)
    makemask_honours_lagmaskside(debug=debug)


if __name__ == "__main__":
    test_refineregressor_thresholds(debug=True)
