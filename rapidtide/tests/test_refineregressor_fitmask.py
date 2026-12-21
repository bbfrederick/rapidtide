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
"""Regression tests: refineRegressor must not change the caller's fitmask (audit M23).

The "would this mask exclude everything?" checks for --offsetinclude/--offsetexclude and
--norefinedespeckled built their trial mask with np.uint16(fitmask).  fitmask is already
uint16, so that returned fitmask itself, and the trial exclusions zeroed voxels in the real
fit mask, shrinking the refine mask (and the corrfit mask with final-pass refinement).
"""

from typing import Any, Optional
from unittest.mock import MagicMock, patch

import numpy as np

import rapidtide.workflows.refineRegressor as tide_refineRegressor
from rapidtide.tests.test_refineregressor_thresholds import (
    FMRITR,
    NUMPADTRS,
    NUMTIMEPOINTS,
    NUMVOXELS,
    _makeoptiondict,
    _makerefiner,
)


class _StopAfterMakemask(Exception):
    """Raised by the patched makemask to end refineRegressor early."""


def _runtomakemask(
    optiondict: dict,
    fitmask: np.ndarray,
    offsetexclude: Optional[np.ndarray] = None,
    despeckleinclude: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Run refineRegressor until it builds the refine mask, and return the fitmask it used.

    Parameters
    ----------
    optiondict : dict
        Run options.
    fitmask : np.ndarray
        The fit mask to pass in (uint16, as the workflow allocates it).
    offsetexclude : np.ndarray, optional
        Offset exclude mask over the valid voxels. Default: None
    despeckleinclude : np.ndarray, optional
        Despeckle include mask over the valid voxels. Default: all zeros

    Returns
    -------
    np.ndarray
        A copy of the fitmask handed to the refiner's makemask.
    """
    if despeckleinclude is None:
        despeckleinclude = np.zeros(NUMVOXELS)
    rng = np.random.RandomState(5)
    lagtimes = rng.uniform(0.0, 4.0, NUMVOXELS)
    refiner = _makerefiner()
    captured = {}

    def capture(lagstrengths: Any, lagtimes: Any, lagsigma: Any, themask: Any) -> None:
        captured["fitmask"] = np.array(themask, copy=True)
        raise _StopAfterMakemask

    try:
        with patch.object(refiner, "makemask", side_effect=capture):
            try:
                tide_refineRegressor.refineRegressor(
                    MagicMock(),
                    MagicMock(),
                    1,
                    optiondict,
                    fitmask,
                    None,
                    offsetexclude,
                    None,
                    None,
                    despeckleinclude,
                    np.arange(NUMVOXELS),
                    refiner,
                    lagtimes,
                    np.full(NUMVOXELS, 0.5),
                    np.full(NUMVOXELS, 5.0),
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
            except _StopAfterMakemask:
                pass
    finally:
        refiner.cleanup()
    assert "fitmask" in captured, "refineRegressor never reached makemask"
    return captured["fitmask"]


def offsetexclude_leaves_fitmask(debug: bool = False) -> None:
    """--offsetexclude must restrict only the offset histogram, not the fit mask.

    Parameters
    ----------
    debug : bool, optional
        Print mask sizes. Default: False

    Returns
    -------
    None
    """
    fitmask = np.ones(NUMVOXELS, dtype=np.uint16)
    offsetexclude = np.where(np.arange(NUMVOXELS) < NUMVOXELS // 2, 1.0, 0.0)
    used = _runtomakemask(_makeoptiondict(ampthresh=0.3), fitmask, offsetexclude=offsetexclude)
    if debug:
        print(f"{fitmask.sum()=}, {used.sum()=}")
    assert fitmask.sum() == NUMVOXELS
    assert used.sum() == NUMVOXELS


def offsetexcludeall_falls_back_to_fitmask(debug: bool = False) -> None:
    """When --offsetexclude would exclude everything, the offset must use the whole fit mask.

    Parameters
    ----------
    debug : bool, optional
        Print the offset and mask sizes. Default: False

    Returns
    -------
    None
    """
    fitmask = np.ones(NUMVOXELS, dtype=np.uint16)
    optiondict = _makeoptiondict(ampthresh=0.3)
    used = _runtomakemask(optiondict, fitmask, offsetexclude=np.ones(NUMVOXELS))
    if debug:
        print(f"{optiondict['offsettime']=}, {fitmask.sum()=}, {used.sum()=}")
    assert fitmask.sum() == NUMVOXELS
    assert used.sum() == NUMVOXELS
    assert 0.0 <= optiondict["offsettime"] <= 4.0


def norefinedespeckled_leaves_fitmask(debug: bool = False) -> None:
    """--norefinedespeckled must go through the exclude mask, not the fit mask.

    Parameters
    ----------
    debug : bool, optional
        Print mask sizes. Default: False

    Returns
    -------
    None
    """
    fitmask = np.ones(NUMVOXELS, dtype=np.uint16)
    optiondict = _makeoptiondict(ampthresh=0.3)
    optiondict["refineoffset"] = False
    optiondict["refinedespeckled"] = False
    optiondict["despeckle_passes"] = 1
    despeckleinclude = np.where(np.arange(NUMVOXELS) % 3 == 0, 1.0, 0.0)
    used = _runtomakemask(optiondict, fitmask, despeckleinclude=despeckleinclude)
    if debug:
        print(f"{fitmask.sum()=}, {used.sum()=}")
    assert fitmask.sum() == NUMVOXELS
    assert used.sum() == NUMVOXELS


def test_refineregressor_fitmask(debug: bool = False) -> None:
    """Run all refineRegressor fitmask regression tests.

    Parameters
    ----------
    debug : bool, optional
        Print diagnostic output. Default: False

    Returns
    -------
    None
    """
    offsetexclude_leaves_fitmask(debug=debug)
    offsetexcludeall_falls_back_to_fitmask(debug=debug)
    norefinedespeckled_leaves_fitmask(debug=debug)


if __name__ == "__main__":
    test_refineregressor_fitmask(debug=True)
