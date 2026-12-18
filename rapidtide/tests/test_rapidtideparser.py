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

import nibabel as nib
import numpy as np
import pytest

import rapidtide.filter as tide_filt
import rapidtide.workflows.rapidtide_parser as rp
from rapidtide.tests.utils import get_examples_path, get_test_temp_path

global exampleroot, testtemproot  # set input and output directories
global testlist


def _resolve_examples_path(local=False):
    """
    Return the examples path, falling back to databundle/ if src/ has no data.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.

    Returns
    -------
    object
        Value returned to the caller in this test case.
    """
    epath = get_examples_path(local)
    test_file = os.path.join(epath, "sub-RAPIDTIDETEST.nii.gz")
    if not os.path.isfile(test_file):
        # Try databundle/ as a fallback (local dev without CI extraction)
        from rapidtide.tests.utils import get_rapidtide_root

        alt = os.path.realpath(
            os.path.join(get_rapidtide_root(), "data", "examples", "databundle")
        )
        if os.path.isfile(os.path.join(alt, "sub-RAPIDTIDETEST.nii.gz")):
            return alt
    return epath


def setuptestlist():
    """Set up ``setuptestlist`` for the test."""
    global testlist
    testlist = {}
    testlist["searchrange"] = {
        "command": ["--searchrange", "-7", "15.2"],
        "results": [["lagmin", -7.0, "isfloat"], ["lagmax", 15.2, "isfloat"]],
    }
    testlist["filterband"] = {
        "command": ["--filterband", "lfo"],
        "results": [
            ["filterband", "lfo"],
            ["lowerpass", 0.01, "isfloat"],
            ["upperpass", 0.15, "isfloat"],
        ],
    }
    testlist["filtertype"] = {
        "command": ["--filtertype", "trapezoidal"],
        "results": [["filtertype", "trapezoidal"]],
    }
    testlist["filterfreqs"] = {
        "command": ["--filterfreqs", "0.1", "0.2"],
        "results": [["arbvec", [0.1, 0.2, 0.095, 0.21], "isfloat"]],
    }
    testlist["pickleft"] = {"command": ["--pickleft"], "results": [["pickleft", True]]}
    testlist["corrweighting"] = {
        "command": ["--corrweighting", "phat"],
        "results": [["corrweighting", "phat"]],
    }
    testlist["datatstep"] = {
        "command": ["--datatstep", "1.23"],
        "results": [["realtr", 1.23, "isfloat"]],
    }
    testlist["datafreq"] = {
        "command": ["--datafreq", "10.0"],
        "results": [["realtr", 0.1, "isfloat"]],
    }
    testlist["noantialias"] = {
        "command": ["--noantialias"],
        "results": [["antialias", False]],
    }
    testlist["invert"] = {"command": ["--invert"], "results": [["invertregressor", True]]}
    testlist["interptype"] = {
        "command": ["--interptype", "cubic"],
        "results": [["interptype", "cubic"]],
    }
    testlist["offsettime"] = {
        "command": ["--offsettime", "10.1"],
        "results": [["offsettime", 10.1, "isfloat"]],
    }
    testlist["timerange"] = {
        "command": ["--timerange", "2", "-1"],
        "results": [["startpoint", 2], ["endpoint", 100000000]],
    }
    testlist["numnull"] = {
        "command": ["--numnull", "0"],
        "results": [["numestreps", 0], ["ampthreshfromsig", False]],
    }
    testlist["regressor"] = {
        "command": [
            "--regressor",
            f"{exampleroot}/sub-RAPIDTIDETEST_desc-oversampledmovingregressor_timeseries.json:pass3",
        ],
        "results": [
            [
                "regressorfile",
                f"{exampleroot}/sub-RAPIDTIDETEST_desc-oversampledmovingregressor_timeseries.json:pass3",
            ]
        ],
    }
    testlist["initialdelay"] = {
        "command": ["--initialdelay", "0.0"],
        "results": [
            ["initialdelayvalue", 0.0, "isfloat"],
        ],
    }
    testlist["nodelayfit"] = {
        "command": ["--nodelayfit"],
        "results": [
            ["fixdelay", True],
        ],
    }
    testlist["delaymapping"] = {
        "command": ["--delaymapping"],
        "results": [
            ["passes", rp.DEFAULT_DELAYMAPPING_PASSES],
            ["despeckle_passes", rp.DEFAULT_DELAYMAPPING_DESPECKLE_PASSES],
            ["gausssigma", rp.DEFAULT_DELAYMAPPING_SPATIALFILT],
            ["lagmin", rp.DEFAULT_DELAYMAPPING_LAGMIN],
            ["lagmax", rp.DEFAULT_DELAYMAPPING_LAGMAX],
            ["refineoffset", True],
            ["refinedelay", True],
            ["outputlevel", "normal"],
            ["dolinfitfilt", True],
        ],
    }
    testlist["denoising"] = {
        "command": ["--denoising"],
        "results": [
            ["passes", rp.DEFAULT_DENOISING_PASSES],
            ["despeckle_passes", rp.DEFAULT_DENOISING_DESPECKLE_PASSES],
            ["gausssigma", rp.DEFAULT_DENOISING_SPATIALFILT],
            ["peakfittype", rp.DEFAULT_PEAKFIT_TYPE],
            ["lagmin", rp.DEFAULT_DENOISING_LAGMIN],
            ["lagmax", rp.DEFAULT_DENOISING_LAGMAX],
            ["refineoffset", True],
            ["refinedelay", True],
            ["zerooutbadfit", False],
            ["dolinfitfilt", True],
        ],
    }

    testlist["globalpreselect"] = {
        "command": ["--globalpreselect"],
        "results": [
            ["passes", 1],
            ["despeckle_passes", 0],
            ["refinedespeckled", False],
            ["outputlevel", "normal"],
            ["dolinfitfilt", False],
            ["saveintermediatemaps", False],
        ],
    }

    testlist["CVR"] = {
        "command": ["--CVR"],
        "results": [
            ["despeckle_passes", rp.DEFAULT_CVRMAPPING_DESPECKLE_PASSES],
            [
                "passvec",
                (rp.DEFAULT_CVRMAPPING_FILTER_LOWERPASS, rp.DEFAULT_CVRMAPPING_FILTER_UPPERPASS),
            ],
            ["filterband", "None"],
            ["lagmin", rp.DEFAULT_CVRMAPPING_LAGMIN],
            ["lagmax", rp.DEFAULT_CVRMAPPING_LAGMAX],
            ["preservefiltering", True],
            ["passes", 1],
            ["outputlevel", "min"],
            ["refinedelay", True],
            ["dolinfitfilt", False],
        ],
    }


def checktests(thetestvec, testlist, theargs, epsilon):
    """
    Check checktests in the test harness.

    Parameters
    ----------
    thetestvec : object
        Value supplied as ``thetestvec`` by the test case.
    testlist : object
        Value supplied as ``testlist`` by the test case.
    theargs : object
        Value supplied as ``theargs`` by the test case.
    epsilon : object
        Value supplied as ``epsilon`` by the test case.
    """
    for thetest in thetestvec:
        for theresult in testlist[thetest]["results"]:
            print("testing", testlist[thetest]["command"], "effect on", theresult[0])
            if len(theresult) <= 2:
                # non-float argument
                print(theargs[theresult[0]], theresult[1])
                if isinstance(theresult[1], list):
                    for i in range(len(theresult[1])):
                        assert theargs[theresult[0]][i] == theresult[1][i]
                else:
                    assert theargs[theresult[0]] == theresult[1]
            else:
                print(theargs[theresult[0]], theresult[1])
                if isinstance(theresult[1], list):
                    for i in range(len(theresult[1])):
                        assert np.fabs(theargs[theresult[0]][i] - theresult[1][i]) < epsilon
                else:
                    assert np.fabs(theargs[theresult[0]] - theresult[1]) < epsilon


def checkavector(thetestvec, epsilon, debug=False, local=False):
    """
    Set up ``checkavector`` for the test.

    Parameters
    ----------
    thetestvec : object
        Value supplied as ``thetestvec`` by the test case.
    epsilon : object
        Value supplied as ``epsilon`` by the test case.
    debug : bool, optional
        Enable diagnostic output for the test.
    local : bool, optional
        Use the local mode of the test harness.
    """
    global testlist
    if debug:
        print(testlist)
        print(thetestvec)

    # make the argument and results lists
    arglist = [
        f"{exampleroot}/sub-RAPIDTIDETEST.nii.gz",
        f"{testtemproot}/parsertestdummy",
    ]
    resultlist = []
    for thetest in thetestvec:
        arglist += testlist[thetest]["command"]
        for theresult in testlist[thetest]["results"]:
            resultlist += [theresult]

    print(arglist)
    print(resultlist)

    theargs, ncprefilter = rp.process_args(inputargs=arglist)

    checktests(thetestvec, testlist, theargs, epsilon)


def _run_parser(extra_args=None, local=False):
    """
    Run process_args with the standard test input file and optional extra arguments.

    Parameters
    ----------
    extra_args : list of str or None, optional
        Arguments appended to the generated input filenames.
    local : bool, optional
        Use the local mode of the test harness.

    Returns
    -------
    object
        Value returned to the caller in this test case.
    """
    exroot = _resolve_examples_path(local)
    ttroot = get_test_temp_path(local)
    arglist = [
        f"{exroot}/sub-RAPIDTIDETEST.nii.gz",
        f"{ttroot}/parsertestdummy",
    ]
    if extra_args:
        arglist += extra_args
    return rp.process_args(inputargs=arglist)


def test_rapidtideparser(debug=False, local=False):
    """
    Verify rapidtideparser.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    local : bool, optional
        Use the local mode of the test harness.
    """
    global testlist
    global exampleroot, testtemproot

    exampleroot = _resolve_examples_path(local)
    testtemproot = get_test_temp_path(local)

    epsilon = 0.00001
    setuptestlist()

    # construct the first test vector
    thetestvec = []
    thetestvec.append("filterband")
    thetestvec.append("filtertype")
    thetestvec.append("searchrange")
    thetestvec.append("pickleft")
    thetestvec.append("corrweighting")
    thetestvec.append("datafreq")
    thetestvec.append("noantialias")
    thetestvec.append("invert")
    thetestvec.append("interptype")
    thetestvec.append("offsettime")
    thetestvec.append("datafreq")
    checkavector(thetestvec, epsilon, debug=debug, local=local)

    # construct the second test vector
    thetestvec = []
    thetestvec.append("filterfreqs")
    thetestvec.append("datatstep")
    thetestvec.append("timerange")
    thetestvec.append("numnull")
    thetestvec.append("initialdelay")
    thetestvec.append("nodelayfit")
    checkavector(thetestvec, epsilon, debug=debug, local=local)

    # construct the third test vector
    thetestvec = []
    thetestvec.append("delaymapping")
    checkavector(thetestvec, epsilon, debug=debug, local=local)

    # construct the fourth test vector
    thetestvec = []
    thetestvec.append("denoising")
    checkavector(thetestvec, epsilon, debug=debug, local=local)

    # construct the fifth test vector
    thetestvec = []
    thetestvec.append("globalpreselect")
    checkavector(thetestvec, epsilon, debug=debug, local=local)

    # construct the sixth test vector
    thetestvec = []
    thetestvec.append("regressor")
    thetestvec.append("CVR")
    checkavector(thetestvec, epsilon, debug=debug, local=local)


def test_auto_defaults(local=False):
    """
    When no preset or explicit flag is used, 'auto' parameters resolve to their original defaults.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    args, _ = _run_parser(local=local)

    assert args["refineoffset"] is True
    assert args["refinedelay"] is True
    assert args["outputlevel"] == "normal"
    assert args["zerooutbadfit"] is True
    assert args["preservefiltering"] is False
    assert args["passes"] == rp.DEFAULT_PASSES
    assert args["despeckle_passes"] == rp.DEFAULT_DESPECKLE_PASSES
    assert args["refinedespeckled"] is True
    assert args["saveintermediatemaps"] is False
    assert args["passvec"] is None


def test_explicit_flags_without_preset(local=False):
    """
    User-explicit flags should set parameters correctly even without a preset.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    # --nofitfilt sets zerooutbadfit to False
    args, _ = _run_parser(["--nofitfilt"], local=local)
    assert args["zerooutbadfit"] is False

    # --norefineoffset sets refineoffset to False
    args, _ = _run_parser(["--norefineoffset"], local=local)
    assert args["refineoffset"] is False

    # --norefinedelay sets refinedelay to False
    args, _ = _run_parser(["--norefinedelay"], local=local)
    assert args["refinedelay"] is False

    # --preservefiltering sets preservefiltering to True
    args, _ = _run_parser(["--preservefiltering"], local=local)
    assert args["preservefiltering"] is True

    # --norefinedespeckled sets refinedespeckled to False
    args, _ = _run_parser(["--norefinedespeckled"], local=local)
    assert args["refinedespeckled"] is False

    # --saveintermediatemaps sets saveintermediatemaps to True
    args, _ = _run_parser(["--saveintermediatemaps"], local=local)
    assert args["saveintermediatemaps"] is True

    # --outputlevel max overrides default
    args, _ = _run_parser(["--outputlevel", "max"], local=local)
    assert args["outputlevel"] == "max"

    # --passes overrides default
    args, _ = _run_parser(["--passes", "5"], local=local)
    assert args["passes"] == 5

    # --despecklepasses overrides default
    args, _ = _run_parser(["--despecklepasses", "2"], local=local)
    assert args["despeckle_passes"] == 2


def test_delaymapping_user_overrides(local=False):
    """
    User-explicit flags should override values that --delaymapping would set.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    # Override passes
    args, _ = _run_parser(["--delaymapping", "--passes", "7"], local=local)
    assert args["passes"] == 7

    # Override despeckle_passes
    args, _ = _run_parser(["--delaymapping", "--despecklepasses", "1"], local=local)
    assert args["despeckle_passes"] == 1

    # Override refineoffset
    args, _ = _run_parser(["--delaymapping", "--norefineoffset"], local=local)
    assert args["refineoffset"] is False

    # Override refinedelay
    args, _ = _run_parser(["--delaymapping", "--norefinedelay"], local=local)
    assert args["refinedelay"] is False

    # Override outputlevel
    args, _ = _run_parser(["--delaymapping", "--outputlevel", "max"], local=local)
    assert args["outputlevel"] == "max"

    # Override searchrange (lag extents)
    args, _ = _run_parser(["--delaymapping", "--searchrange", "-5", "10"], local=local)
    assert args["lagmin"] == -5.0
    assert args["lagmax"] == 10.0

    # Param NOT touched by delaymapping still resolves to default
    assert args["zerooutbadfit"] is True
    assert args["preservefiltering"] is False


def test_denoising_user_overrides(local=False):
    """
    User-explicit flags should override values that --denoising would set.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    # Override passes
    args, _ = _run_parser(["--denoising", "--passes", "5"], local=local)
    assert args["passes"] == 5

    # Override refineoffset
    args, _ = _run_parser(["--denoising", "--norefineoffset"], local=local)
    assert args["refineoffset"] is False
    # Other denoising values should still hold
    assert args["refinedelay"] is True
    assert args["zerooutbadfit"] is False

    # Override zerooutbadfit back to True (--nofitfilt sets to False, so
    # omitting it means denoising's False stays; to override we'd need a
    # positive flag, which doesn't exist — test that denoising's value holds)
    args, _ = _run_parser(["--denoising"], local=local)
    assert args["zerooutbadfit"] is False

    # Override searchrange
    args, _ = _run_parser(["--denoising", "--searchrange", "-3", "3"], local=local)
    assert args["lagmin"] == -3.0
    assert args["lagmax"] == 3.0


def test_cvr_user_overrides(local=False):
    """
    User-explicit flags should override values that --CVR would set.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    exroot = _resolve_examples_path(local)
    regfile = f"{exroot}/sub-RAPIDTIDETEST_desc-oversampledmovingregressor_timeseries.json:pass3"

    # Override passes
    args, _ = _run_parser(["--CVR", "--regressor", regfile, "--passes", "2"], local=local)
    assert args["passes"] == 2

    # Override outputlevel
    args, _ = _run_parser(
        ["--CVR", "--regressor", regfile, "--outputlevel", "normal"], local=local
    )
    assert args["outputlevel"] == "normal"

    # Override preservefiltering (CVR sets True, user sets False via omission — stays True)
    args, _ = _run_parser(["--CVR", "--regressor", regfile], local=local)
    assert args["preservefiltering"] is True

    # Override searchrange
    args, _ = _run_parser(
        ["--CVR", "--regressor", regfile, "--searchrange", "-2", "10"], local=local
    )
    assert args["lagmin"] == -2.0
    assert args["lagmax"] == 10.0


def test_globalpreselect_user_overrides(local=False):
    """
    User-explicit flags should override values that --globalpreselect would set.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    # Override passes
    args, _ = _run_parser(["--globalpreselect", "--passes", "3"], local=local)
    assert args["passes"] == 3

    # Override outputlevel
    args, _ = _run_parser(["--globalpreselect", "--outputlevel", "max"], local=local)
    assert args["outputlevel"] == "max"

    # Override saveintermediatemaps
    args, _ = _run_parser(["--globalpreselect", "--saveintermediatemaps"], local=local)
    assert args["saveintermediatemaps"] is True

    # Override despeckle_passes
    args, _ = _run_parser(["--globalpreselect", "--despecklepasses", "2"], local=local)
    assert args["despeckle_passes"] == 2

    # Override refinedespeckled (globalpreselect sets False; omitting flag keeps False)
    args, _ = _run_parser(["--globalpreselect"], local=local)
    assert args["refinedespeckled"] is False


def test_venousrefine_macro(local=False):
    """
    The --venousrefine macro should set the expected parameter values.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    args, _ = _run_parser(["--venousrefine"], local=local)

    assert args["lagminthresh"] == 2.5
    assert args["lagmaxthresh"] == 6.0
    assert args["ampthresh"] == 0.5
    assert args["ampthreshfromsig"] is False
    assert args["lagmaskside"] == "upper"


def test_nirs_macro(local=False):
    """
    The --nirs macro should set the expected parameter values.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    args, _ = _run_parser(["--nirs"], local=local)

    assert args["nothresh"] is True
    assert args["preservefiltering"] is False
    assert args["dataiszeromean"] is True
    assert args["refineprenorm"] == "var"
    assert args["ampthresh"] == 0.7
    assert args["ampthreshfromsig"] is False
    assert args["lagminthresh"] == 0.1
    assert args["despeckle_passes"] == 0


def test_delaymapping_nofitfilt_interaction(local=False):
    """
    --nofitfilt should persist when --delaymapping does not touch zerooutbadfit.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    args, _ = _run_parser(["--delaymapping", "--nofitfilt"], local=local)
    assert args["zerooutbadfit"] is False
    # delaymapping values should still hold
    assert args["refineoffset"] is True
    assert args["refinedelay"] is True
    assert args["passes"] == rp.DEFAULT_DELAYMAPPING_PASSES


def test_denoising_preserves_unrelated_user_flags(local=False):
    """
    User flags for parameters NOT set by --denoising should persist.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    args, _ = _run_parser(["--denoising", "--saveintermediatemaps"], local=local)
    assert args["saveintermediatemaps"] is True

    args, _ = _run_parser(["--denoising", "--outputlevel", "max"], local=local)
    assert args["outputlevel"] == "max"
    # denoising values should still hold
    assert args["refineoffset"] is True
    assert args["zerooutbadfit"] is False


def test_nohistzero_follows_zerooutbadfit(local=False):
    """
    Nohistzero should be derived from zerooutbadfit after auto-resolution.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    # Default: zerooutbadfit=True → nohistzero=False
    args, _ = _run_parser(local=local)
    assert args["zerooutbadfit"] is True
    assert args["nohistzero"] is False

    # --nofitfilt: zerooutbadfit=False → nohistzero=True
    args, _ = _run_parser(["--nofitfilt"], local=local)
    assert args["zerooutbadfit"] is False
    assert args["nohistzero"] is True

    # --denoising: zerooutbadfit=False → nohistzero=True
    args, _ = _run_parser(["--denoising"], local=local)
    assert args["zerooutbadfit"] is False
    assert args["nohistzero"] is True


def test_despeckle_thresh_activates_despeckle_passes(local=False):
    """
    Setting --despecklethresh with despeckle_passes=0 should activate 1 pass.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    args, _ = _run_parser(
        ["--globalpreselect", "--despecklethresh", "3.0"],
        local=local,
    )
    # globalpreselect sets despeckle_passes=0, but non-default despeckle_thresh
    # should bump it to 1
    assert args["despeckle_passes"] == 1


def test_zeropadding_sets_the_correlation_padding(local=False):
    """
    --zeropadding must reach rapidtide's correlator, overriding --corrtype whenever it
    is given (audit M4).  It used to be parsed and ignored.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    for theextra, theexpected in (
        ([], -1),
        (["--corrtype", "circular"], 0),
        (["--corrtype", "linear"], -1),
        (["--zeropadding", "100"], 100),
        (["--zeropadding", "-1"], -1),
        (["--zeropadding", "0"], 0),
        (["--corrtype", "circular", "--zeropadding", "100"], 100),
    ):
        args, dummy = _run_parser(theextra, local=local)
        assert args["corrpadding"] == theexpected, theextra


def test_savelags_survives_every_output_level(local=False):
    """
    --savelags must turn on savecorrtimes whatever the output level (audit M5).  Every
    level used to overwrite it, so it only took effect at "max", which saves it anyway.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    for thelevel in ("min", "less", "normal", "more", "max"):
        args, dummy = _run_parser(["--outputlevel", thelevel], local=local)
        assert args["savecorrtimes"] == (thelevel == "max"), thelevel
        args, dummy = _run_parser(["--outputlevel", thelevel, "--savelags"], local=local)
        assert args["savecorrtimes"], thelevel


def test_resolvedelays_rejects_text_and_cifti_input(local=False):
    """
    --resolvedelays needs a 3D voxel grid, so text and CIFTI inputs must be refused
    at parse time instead of crashing after the first pass's fit.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    exroot = get_examples_path(local)
    ttroot = get_test_temp_path(local)
    for theinput, theextra in (
        ("sub-NIRSRAPIDTIDETEST.txt", ["--datatstep", "0.2560"]),
        ("sub-RAPIDTIDETEST_cifti.ptseries.nii", []),
    ):
        arglist = [f"{exroot}/{theinput}", f"{ttroot}/parsertestdummy", "--resolvedelays"]
        with pytest.raises(ValueError, match="--resolvedelays needs a volumetric"):
            rp.process_args(inputargs=arglist + theextra)

    # a volumetric input is still accepted
    args, dummy = _run_parser(["--resolvedelays"], local=local)
    assert args["resolvedelays"]


def test_sigmalimit_sets_the_fitters_width_limit(local=False):
    """
    --sigmalimit must become the fitter's absmaxsigma (audit M2).  It used to be
    stored as widthmax and never read, while the fitter got a hardcoded 10000 s.

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    args, dummy = _run_parser(local=local)
    assert args["absmaxsigma"] == rp.DEFAULT_SIGMAMAX
    args, dummy = _run_parser(["--sigmalimit", "4.0"], local=local)
    assert args["widthmax"] == 4.0
    assert args["absmaxsigma"] == 4.0


def test_padtype_reaches_rapidtides_prefilter(local=False):
    """
    rapidtide's --padtype must set the padding of the prefilter it returns (audit M3).

    Parameters
    ----------
    local : bool, optional
        Use the local mode of the test harness.
    """
    args, theprefilter = _run_parser(local=local)
    assert theprefilter.padtype == "reflect"
    args, theprefilter = _run_parser(["--padtype", "zero"], local=local)
    assert args["prefilterpadtype"] == "zero"
    assert theprefilter.padtype == "zero"


def test_slicetimes_needs_nifti_input(local=False):
    """
    --slicetimes applies one time per slice, so input without slices must be refused
    (audit M6), and --slicetimesareinseconds must be recorded.

    Parameters
    ----------
    local : bool
        Use the local mode of the test harness.
    """
    exroot = get_examples_path(local)
    ttroot = get_test_temp_path(local)
    theslicefile = os.path.join(ttroot, "parsertestslicetimes.txt")
    np.savetxt(theslicefile, np.linspace(0.0, 0.9, 10))
    for theinput, theextra in (
        ("sub-NIRSRAPIDTIDETEST.txt", ["--datatstep", "0.2560"]),
        ("sub-RAPIDTIDETEST_cifti.ptseries.nii", []),
    ):
        arglist = [f"{exroot}/{theinput}", f"{ttroot}/parsertestdummy"]
        with pytest.raises(ValueError, match="--slicetimes needs NIFTI input"):
            rp.process_args(inputargs=arglist + ["--slicetimes", theslicefile] + theextra)

    args, dummy = _run_parser(["--slicetimes", theslicefile], local=local)
    assert args["slicetimes"] == theslicefile
    assert not args["slicetimesareinseconds"]
    args, dummy = _run_parser(
        ["--slicetimes", theslicefile, "--slicetimesareinseconds"], local=local
    )
    assert args["slicetimesareinseconds"]


def test_disablecontainermemfix_is_gone(local=False):
    """
    --disablecontainermemfix was accepted but never read, so the container memory limit
    was set regardless (audit M8). The option is removed: it must now be refused rather
    than silently ignored, and no unused containermemfix key may remain.

    Parameters
    ----------
    local : bool
        Use the local mode of the test harness.
    """
    with pytest.raises(SystemExit):
        _run_parser(["--disablecontainermemfix"], local=local)
    args, dummy = _run_parser(local=local)
    assert "containermemfix" not in args


def test_thread_counts_take_negative_values(local=False):
    """
    --mklthreads -1 (use every thread, as its help promises) and --nprocs -1 must
    parse (audit M9), while a count of zero, and "auto", which rapidtide cannot use
    as a count, are refused.

    Parameters
    ----------
    local : bool
        Use the local mode of the test harness.
    """
    for theoption in ("--mklthreads", "--nprocs"):
        thedest = theoption.lstrip("-")
        args, dummy = _run_parser(local=local)
        assert args[thedest] == 1
        for thevalue in (-1, 1, 4):
            args, dummy = _run_parser([theoption, str(thevalue)], local=local)
            assert args[thedest] == thevalue
        for thebadvalue in ("0", "auto"):
            with pytest.raises(SystemExit):
                _run_parser([theoption, thebadvalue], local=local)


def test_nodelayfit_sets_the_lag_window(local=False):
    """
    --nodelayfit's window around the fixed delays must reach lagmin and lagmax, which
    were copied from the search range before the window was set (audit M10). A delay
    map's window covers every finite delay in it.

    Parameters
    ----------
    local : bool
        Use the local mode of the test harness.
    """
    margin = rp.DEFAULT_FIXDELAY_MARGIN

    # a constant delay, including one far outside the default search range
    for thedelay in (0.0, 5.0, -3.5, 40.0):
        args, dummy = _run_parser(["--nodelayfit", "--initialdelay", str(thedelay)], local=local)
        assert args["fixdelay"]
        assert args["initialdelayvalue"] == thedelay
        assert (args["lagmin"], args["lagmax"]) == (thedelay - margin, thedelay + margin)
        assert tuple(args["lag_extrema"]) == (args["lagmin"], args["lagmax"])

    # --initialdelay defaults to 0.0
    args, dummy = _run_parser(["--nodelayfit"], local=local)
    assert (args["lagmin"], args["lagmax"]) == (-margin, margin)

    # a map: the window spans its finite delays, ignoring NaNs and infinities
    ttroot = get_test_temp_path(local)
    themapfile = os.path.join(ttroot, "parsertestdelaymap.nii.gz")
    thedelays = np.array([-2.0, 0.0, 3.0, 40.0, np.nan, np.inf, -np.inf, 1.0]).reshape(2, 2, 2)
    nib.save(nib.Nifti1Image(thedelays, np.eye(4)), themapfile)
    args, dummy = _run_parser(["--nodelayfit", "--initialdelay", themapfile], local=local)
    assert args["initialdelayvalue"] == themapfile
    assert (args["lagmin"], args["lagmax"]) == (-2.0 - margin, 40.0 + margin)

    # a map with no finite delays falls back to a window around zero
    theemptyfile = os.path.join(ttroot, "parsertestemptydelaymap.nii.gz")
    nib.save(nib.Nifti1Image(np.full((2, 2, 2), np.nan), np.eye(4)), theemptyfile)
    assert rp.fixeddelaywindow(theemptyfile) == (-margin, margin)
    assert rp.fixeddelaywindow(5.0, margin=2.0) == (3.0, 7.0)

    # without --nodelayfit the search range stands and the initial delay is dropped
    args, dummy = _run_parser(["--initialdelay", "5.0"], local=local)
    assert not args["fixdelay"]
    assert args["initialdelayvalue"] is None
    assert (args["lagmin"], args["lagmax"]) == (rp.DEFAULT_LAGMIN, rp.DEFAULT_LAGMAX)


def test_presets_keep_the_users_denoising_and_filter_choices(local=False):
    """
    Presets must not override --nodenoise or --filterband (audit M11). --denoising
    forced regression filtering on and --CVR forced it off, whatever the user asked for,
    and --CVR installed its passband over a --filterband the user had chosen.

    Parameters
    ----------
    local : bool
        Use the local mode of the test harness.
    """
    exroot = _resolve_examples_path(local)
    regfile = f"{exroot}/sub-RAPIDTIDETEST_desc-oversampledmovingregressor_timeseries.json:pass3"
    cvr = ["--CVR", "--regressor", regfile]

    # regression filtering: each preset's own setting, unless the user turned it off
    for theargs, theexpected in (
        ([], True),
        (["--nodenoise"], False),
        (["--noglm"], False),
        (["--delaymapping"], True),
        (["--denoising"], True),
        (["--denoising", "--nodenoise"], False),
        (["--denoising", "--noglm"], False),
        (cvr, False),
        (cvr + ["--nodenoise"], False),
        (["--globalpreselect"], False),
        (["--globalpreselect", "--nodenoise"], False),
    ):
        args, dummy = _run_parser(theargs, local=local)
        assert args["dolinfitfilt"] is theexpected, theargs

    def _passband(theband):
        """The pass frequencies of a predefined band."""
        thefilter = tide_filt.NoncausalFilter(theband)
        dummy, lowerpass, upperpass, dummy2 = thefilter.getfreqs()
        return lowerpass, upperpass

    # with no filter given, --CVR uses its own passband
    args, theprefilter = _run_parser(cvr, local=local)
    thecvrband = (rp.DEFAULT_CVRMAPPING_FILTER_LOWERPASS, rp.DEFAULT_CVRMAPPING_FILTER_UPPERPASS)
    assert tuple(args["passvec"]) == thecvrband
    assert args["filterband"] == "None"
    assert (args["lowerpass"], args["upperpass"]) == thecvrband

    # a band the user chose survives, even when it is the default band
    for theband in ("vlf", "lfo", "None"):
        args, theprefilter = _run_parser(cvr + ["--filterband", theband], local=local)
        assert args["passvec"] is None, theband
        assert args["filterband"] == theband
        assert theprefilter.getfreqs() == tide_filt.NoncausalFilter(theband).getfreqs()
    args, dummy = _run_parser(cvr + ["--filterband", "vlf"], local=local)
    assert (args["lowerpass"], args["upperpass"]) == _passband("vlf")

    # so do the user's own frequencies
    args, dummy = _run_parser(cvr + ["--filterfreqs", "0.02", "0.05"], local=local)
    assert tuple(args["passvec"]) == (0.02, 0.05)
    assert (args["lowerpass"], args["upperpass"]) == (0.02, 0.05)

    # outside --CVR, giving the band is recorded and the default is not
    args, dummy = _run_parser([], local=local)
    assert args["filterband"] == "lfo"
    assert "filterband_nondefault" not in args
    args, dummy = _run_parser(["--filterband", "vlf"], local=local)
    assert args["filterband_nondefault"]


def test_nirs_keeps_the_users_preservefiltering(local=False):
    """
    --nirs sets preservefiltering to False and despeckle_passes to 0, but must keep
    values the user gave for them (audit M12), while still overriding a preset's.

    Parameters
    ----------
    local : bool
        Use the local mode of the test harness.
    """
    exroot = _resolve_examples_path(local)
    regfile = f"{exroot}/sub-RAPIDTIDETEST_desc-oversampledmovingregressor_timeseries.json:pass3"
    cvr = ["--CVR", "--regressor", regfile]

    for theargs, thepreserve, thedespeckle in (
        (["--nirs"], False, 0),
        (["--nirs", "--preservefiltering"], True, 0),
        (["--nirs", "--despecklepasses", "3"], False, 3),
        (["--nirs", "--preservefiltering", "--despecklepasses", "3"], True, 3),
        # --CVR's preset values give way to the macro, as before
        (cvr + ["--nirs"], False, 0),
        (cvr + ["--nirs", "--preservefiltering"], True, 0),
        # without --nirs, nothing changes
        (["--preservefiltering"], True, rp.DEFAULT_DESPECKLE_PASSES),
        ([], False, rp.DEFAULT_DESPECKLE_PASSES),
    ):
        args, dummy = _run_parser(theargs, local=local)
        assert args["preservefiltering"] is thepreserve, theargs
        assert args["despeckle_passes"] == thedespeckle, theargs

    # the macro's other settings are unchanged
    args, dummy = _run_parser(["--nirs", "--preservefiltering"], local=local)
    assert args["nothresh"] is True
    assert args["dataiszeromean"] is True
    assert args["refineprenorm"] == "var"
    assert args["ampthresh"] == 0.7
    assert args["lagminthresh"] == 0.1


def test_nolimitoutput_saves_everything(local=False):
    """
    --nolimitoutput sets outputlevel to "max", but without marking it as set, so the
    "auto" resolution reset it to the default unless a preset had already marked it
    (audit M13).

    Parameters
    ----------
    local : bool
        Use the local mode of the test harness.
    """
    exroot = _resolve_examples_path(local)
    regfile = f"{exroot}/sub-RAPIDTIDETEST_desc-oversampledmovingregressor_timeseries.json:pass3"
    for theargs in (
        ["--nolimitoutput"],
        ["--nolimitoutput", "--outputlevel", "min"],
        ["--delaymapping", "--nolimitoutput"],
        ["--denoising", "--nolimitoutput"],
        ["--CVR", "--regressor", regfile, "--nolimitoutput"],
        ["--globalpreselect", "--nolimitoutput"],
    ):
        args, dummy = _run_parser(theargs, local=local)
        assert not args["limitoutput"], theargs
        assert args["outputlevel"] == "max", theargs

    # without it, the level is the default, or the user's or preset's
    args, dummy = _run_parser([], local=local)
    assert args["limitoutput"]
    assert args["outputlevel"] == rp.DEFAULT_OUTPUTLEVEL
    args, dummy = _run_parser(["--outputlevel", "min"], local=local)
    assert args["outputlevel"] == "min"


def test_cleanrefined_is_gone(local=False):
    """
    --cleanrefined refined every voxel in the location mask and "cleaned" against the
    never-shifted rows, so it ignored the refine thresholds and removed nothing (audit M20).
    Done as designed it regressed the LFO signal itself out of the refined regressor, and
    removing only what the rejected voxels have beyond the probe signal was no net gain, so
    the option is removed: it must now be refused, and no cleanrefined key may remain.

    Parameters
    ----------
    local : bool
        Use the local mode of the test harness.
    """
    with pytest.raises(SystemExit):
        _run_parser(["--cleanrefined"], local=local)
    args, dummy = _run_parser(local=local)
    assert "cleanrefined" not in args


if __name__ == "__main__":
    test_rapidtideparser(debug=True, local=True)
    test_auto_defaults(local=True)
    test_explicit_flags_without_preset(local=True)
    test_delaymapping_user_overrides(local=True)
    test_denoising_user_overrides(local=True)
    test_cvr_user_overrides(local=True)
    test_globalpreselect_user_overrides(local=True)
    test_venousrefine_macro(local=True)
    test_nirs_macro(local=True)
    test_delaymapping_nofitfilt_interaction(local=True)
    test_denoising_preserves_unrelated_user_flags(local=True)
    test_nohistzero_follows_zerooutbadfit(local=True)
    test_despeckle_thresh_activates_despeckle_passes(local=True)
    test_zeropadding_sets_the_correlation_padding(local=True)
    test_savelags_survives_every_output_level(local=True)
    test_resolvedelays_rejects_text_and_cifti_input(local=True)
    test_sigmalimit_sets_the_fitters_width_limit(local=True)
    test_padtype_reaches_rapidtides_prefilter(local=True)
    test_slicetimes_needs_nifti_input(local=True)
    test_disablecontainermemfix_is_gone(local=True)
    test_cleanrefined_is_gone(local=True)
    test_thread_counts_take_negative_values(local=True)
    test_nodelayfit_sets_the_lag_window(local=True)
    test_presets_keep_the_users_denoising_and_filter_choices(local=True)
    test_nirs_keeps_the_users_preservefiltering(local=True)
    test_nolimitoutput_saves_everything(local=True)
