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
import os

import matplotlib as mpl
import numpy as np
import pytest

import rapidtide.io as tide_io
from rapidtide.tests.utils import get_example_and_temp_roots, run_rapidtide

pytestmark = pytest.mark.slow


def test_fullrunrapidtide_v2(debug=False, local=False, displayplots=False):
    # set input and output directories
    """
    Verify fullrunrapidtide v2.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    local : bool, optional
        Use the local mode of the test harness.
    displayplots : bool, optional
        Display plots from the test.
    """
    exampleroot, testtemproot = get_example_and_temp_roots(local)
    # the exclude mask lies inside the brain mask, so a run that drops in-brain exclusions
    # when a brain mask is given (audit H1) leaves it in the initial regressor mask
    excludemaskname = os.path.join(exampleroot, "sub-RAPIDTIDETESTSMALL_cerebellarmask.nii.gz")
    outputroot = os.path.join(testtemproot, "sub-RAPIDTIDETEST2")

    # run rapidtide
    inputargs = [
        os.path.join(exampleroot, "sub-RAPIDTIDETESTSMALL.nii.gz"),
        outputroot,
        # the brain mask has to stay wider than the correlation mask here, because what
        # this test exercises is include masks that reach beyond the voxels being fitted
        "--brainmask",
        os.path.join(exampleroot, "sub-RAPIDTIDETESTSMALL_brainmask.nii.gz"),
        "--tincludemask",
        os.path.join(exampleroot, "tmask3.txt"),
        "--corrmask",
        os.path.join(exampleroot, "sub-RAPIDTIDETESTSMALL_restrictedmask.nii.gz"),
        "--globalmeaninclude",
        os.path.join(exampleroot, "sub-RAPIDTIDETESTSMALL_brainmask.nii.gz"),
        "--globalmeanexclude",
        excludemaskname,
        "--refineinclude",
        os.path.join(exampleroot, "sub-RAPIDTIDETESTSMALL_brainmask.nii.gz"),
        "--refineexclude",
        excludemaskname,
        "--offsetinclude",
        os.path.join(exampleroot, "sub-RAPIDTIDETESTSMALL_brainmask.nii.gz"),
        "--offsetexclude",
        excludemaskname,
        "--spatialfilt",
        "-1",
        "--savelags",
        "--autosync",
        "--checkpoint",
        "--timerange",
        "11",
        "-1",
        "--saveintermediatemaps",
        "--bipolar",
        "--norefinedelay",
        "--outputlevel",
        "max",
        "--calccoherence",
        "--cleanrefined",
        "--dispersioncalc",
        "--nprocs",
        "1",
        "--passes",
        "2",
        "--numnull",
        "0",
        "--similaritymetric",
        "hybrid",
        "--globalsignalmethod",
        "meanscale",
        "--refineprenorm",
        "var",
        "--motionfile",
        os.path.join(exampleroot, "fakemotion.par"),
        "--denoisesourcefile",
        os.path.join(exampleroot, "sub-RAPIDTIDETESTSMALL.nii.gz"),
    ]
    if debug:
        print(inputargs)
    run_rapidtide(inputargs)

    # excluded voxels must not contribute to the initial regressor
    excludemask = tide_io.readfromnifti(excludemaskname)[1] > 0
    initregressormask = (
        tide_io.readfromnifti(f"{outputroot}_desc-initregressor_mask.nii.gz")[1] > 0
    )
    assert excludemask.sum() > 0
    assert initregressormask.sum() > 0
    assert not np.any(initregressormask & excludemask), (
        f"{np.sum(initregressormask & excludemask)} excluded voxels are in the "
        "initial regressor mask"
    )


if __name__ == "__main__":
    mpl.use("TkAgg")
    test_fullrunrapidtide_v2(debug=True, local=True, displayplots=True)
