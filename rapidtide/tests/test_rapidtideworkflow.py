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
"""Tests for rapidtide.workflows.rapidtide.

The full-run tests drive rapidtide_main end to end on the example dataset and check the
maps it produces.  They are slow, and because they only exercise runs that succeed, they
never reach the input validation that rejects a bad run.  This file covers the two things
they leave out: the module's small helper routines, tested directly, and the guard
clauses in rapidtide_main, driven with a tiny synthetic dataset so that a run which is
supposed to fail costs a couple of seconds rather than a minute and a half.
"""

import os
import sys

import nibabel as nb
import numpy as np
import pytest

import rapidtide.calcnullsimfunc as tide_nullsimfunc
import rapidtide.io as tide_io
import rapidtide.resample as tide_resample
import rapidtide.workflows.rapidtide_parser as rapidtide_parser
from rapidtide.tests.utils import run_rapidtide, run_retroregress
from rapidtide.workflows.rapidtide import (
    checkforzeromean,
    computesynctime,
    echocancel,
    getregressorstarttime,
    makepseudodata,
    maketemporalmasks,
    regressortimeaxis,
    setautosyncoffset,
    setpassoptions,
)

# ==================== checkforzeromean ====================


@pytest.mark.unit
def test_checkforzeromean_separates_demeaned_data_from_bold():
    """The routine decides whether a dataset has already been demeaned, which is how
    rapidtide knows a percentage change conversion would divide by roughly zero.

    Real BOLD sits on a large positive baseline, so its means dwarf its standard
    deviations; demeaned data has means near zero and therefore smaller than its
    standard deviations.  Both directions are checked, since a routine that always
    returned one answer would satisfy either case alone.
    """
    thedemeaned = np.random.RandomState(0).normal(0.0, 1.0, (10, 200))
    thebold = 1000.0 + np.random.RandomState(1).normal(0.0, 5.0, (10, 200))

    assert checkforzeromean(thedemeaned) is True
    assert checkforzeromean(thebold) is False


@pytest.mark.unit
def test_checkforzeromean_compares_means_not_individual_voxels():
    """The comparison is between the mean std and the mean mean over all voxels, so a
    single loud voxel does not flip the answer for an otherwise unambiguous dataset."""
    therng = np.random.RandomState(2)
    thedata = 1000.0 + therng.normal(0.0, 5.0, (20, 200))
    # one voxel with a huge standard deviation, but not enough to move the mean of
    # the standard deviations above the mean of the means
    thedata[0, :] = 1000.0 + therng.normal(0.0, 500.0, 200)

    assert checkforzeromean(thedata) is False


@pytest.mark.unit
def test_checkforzeromean_matches_its_own_docstring_example():
    """The docstring promises False for this input; a reader will believe it."""
    assert checkforzeromean(np.array([[1, 2, 3], [4, 5, 6]])) is False


# ==================== setpassoptions ====================


@pytest.mark.unit
def test_setpassoptions_copies_into_the_second_argument():
    """The pass dictionary is the source and the option dictionary is the destination.

    Getting the direction backwards would silently discard the per-pass settings, so
    both dictionaries are checked: one gains the keys, the other is left alone.
    """
    thepassdict = {"passnumber": 2, "refinetype": "pca"}
    theoptiondict = {"debug": False}

    theresult = setpassoptions(thepassdict, theoptiondict)

    assert theresult is None, "the update is in place, so nothing is returned"
    assert theoptiondict == {"debug": False, "passnumber": 2, "refinetype": "pca"}
    assert thepassdict == {"passnumber": 2, "refinetype": "pca"}, "the source was modified"


@pytest.mark.unit
def test_setpassoptions_overwrites_existing_keys():
    """A later pass has to be able to change a setting an earlier pass established."""
    thepassdict = {"passnumber": 3}
    theoptiondict = {"passnumber": 1, "untouched": "yes"}

    setpassoptions(thepassdict, theoptiondict)

    assert theoptiondict["passnumber"] == 3
    assert theoptiondict["untouched"] == "yes"


@pytest.mark.unit
def test_setpassoptions_with_nothing_to_pass_is_a_no_op():
    """An empty pass dictionary must not clear the options."""
    theoptiondict = {"kept": 1}
    setpassoptions({}, theoptiondict)
    assert theoptiondict == {"kept": 1}


# ==================== echocancel ====================


def _makelfo(numpoints, samplerate, seed=5, numfreqs=30):
    """Build a deterministic broadband signal in the LFO band.

    Parameters
    ----------
    numpoints : int
        Length of the signal.
    samplerate : float
        Sample rate in Hz.
    seed : int, optional
        Seed for the frequency and phase draws.
    numfreqs : int, optional
        Number of sinusoids to sum.

    Returns
    -------
    NDArray
        The generated signal.
    """
    therng = np.random.RandomState(seed)
    thetimes = np.arange(numpoints) / samplerate
    thesignal = np.zeros(numpoints, dtype=np.float64)
    for dummy in range(numfreqs):
        thefreq = therng.uniform(0.01, 0.2)
        thephase = therng.uniform(0.0, 2.0 * np.pi)
        thesignal += np.sin(2.0 * np.pi * thefreq * (thetimes - 0.0) + thephase)
    return thesignal


def _makeechoed(thebase, theoffset, thetimestep, thestrength):
    """Add a delayed copy of a signal to itself.

    Parameters
    ----------
    thebase : NDArray
        The clean signal.
    theoffset : float
        Echo delay in seconds.
    thetimestep : float
        Sample spacing in seconds.
    thestrength : float
        Amplitude of the echo relative to the signal.

    Returns
    -------
    NDArray
        The signal with an echo added.
    """
    theshift = int(round(theoffset / thetimestep))
    theecho = np.roll(thebase, theshift)
    theecho[:theshift] = 0.0
    return thebase + thestrength * theecho


def test_echocancel_subtracts_the_fitted_echo(tmp_path):
    """
    The returned timecourse must be the input minus the fitted echo.

    This is the relationship the docstring describes, and it is checked exactly rather
    than approximately: the echo is rebuilt here with the same resampler the routine
    uses, so the arithmetic has to agree to floating point.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for files created by the test.
    """
    thetimestep, thenumpoints = 1.0, 256
    theoffset = 4.0
    theinput = _makeechoed(_makelfo(thenumpoints, 1.0 / thetimestep), theoffset, thetimestep, 0.4)

    theoutput, thefit, theR2 = echocancel(
        theinput, theoffset, thetimestep, str(tmp_path / "ec"), 20
    )

    # rebuild the echo the way the routine does
    theechotc, dummy, dummy2, dummy3 = tide_resample.timeshift(
        theinput, theoffset / thetimestep, 20
    )
    theechotc[0 : int(np.ceil(theoffset / thetimestep))] = 0.0

    np.testing.assert_allclose(theoutput, theinput - thefit[0, 1] * theechotc, atol=1e-10)


def test_echocancel_leaves_a_residual_orthogonal_to_the_echo(tmp_path):
    """
    Least squares removal means the leftover signal carries no more of the echo.

    If the fit used the wrong coefficient - or the wrong sign - some echo would survive
    and this correlation would move away from zero.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for files created by the test.
    """
    thetimestep, thenumpoints = 1.0, 256
    theoffset = 4.0
    theinput = _makeechoed(_makelfo(thenumpoints, 1.0 / thetimestep), theoffset, thetimestep, 0.4)

    theoutput, thefit, theR2 = echocancel(
        theinput, theoffset, thetimestep, str(tmp_path / "ec"), 20
    )
    theechotc, dummy, dummy2, dummy3 = tide_resample.timeshift(
        theinput, theoffset / thetimestep, 20
    )
    theechotc[0 : int(np.ceil(theoffset / thetimestep))] = 0.0

    thecorrelation = np.corrcoef(theoutput, theechotc)[0, 1]
    assert abs(thecorrelation) < 1e-8, f"echo survives in the output, r={thecorrelation}"


def test_echocancel_scales_its_estimate_with_the_echo_strength(tmp_path):
    """
    A stronger echo has to produce a larger fitted coefficient.

    A routine returning a constant, or ignoring its input entirely, would still satisfy
    a single-value check; requiring the estimate to track the injected strength does
    not let that pass.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for files created by the test.
    """
    thetimestep, thenumpoints = 1.0, 256
    theoffset = 4.0
    thebase = _makelfo(thenumpoints, 1.0 / thetimestep)

    thecoefficients = []
    thestrengths = [0.0, 0.2, 0.4, 0.6]
    for thestrength in thestrengths:
        theinput = _makeechoed(thebase, theoffset, thetimestep, thestrength)
        dummy, thefit, dummy2 = echocancel(
            theinput, theoffset, thetimestep, str(tmp_path / f"ec{thestrength}"), 20
        )
        thecoefficients.append(thefit[0, 1])

    assert thecoefficients == sorted(thecoefficients), f"not monotonic: {thecoefficients}"
    # with no echo present there is nothing to remove
    assert abs(thecoefficients[0]) < 0.1, f"found an echo that was not there: {thecoefficients[0]}"
    # and the strongest echo is clearly detected
    assert thecoefficients[-1] > 0.2


def test_echocancel_writes_all_three_timecourses(tmp_path):
    """
    The output file documents what was removed, so it has to hold the input, the
    echo that was estimated, and the result - in that order, appended to one file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for files created by the test.
    """
    thetimestep, thenumpoints = 1.0, 256
    theoffset = 4.0
    theinput = _makeechoed(_makelfo(thenumpoints, 1.0 / thetimestep), theoffset, thetimestep, 0.4)

    theroot = str(tmp_path / "ec")
    theoutput, thefit, theR2 = echocancel(theinput, theoffset, thetimestep, theroot, 20)

    (
        thesamplerate,
        thestarttime,
        thecolumns,
        thedata,
        dummy,
        dummy2,
        dummy3,
    ) = tide_io.readbidstsv(f"{theroot}_desc-echocancellation_timeseries")

    assert thecolumns == ["original", "echo", "filtered"]
    assert thesamplerate == pytest.approx(1.0 / thetimestep)
    np.testing.assert_allclose(thedata[0, :], theinput, atol=1e-10)
    np.testing.assert_allclose(thedata[2, :], theoutput, atol=1e-10)


def test_echocancel_blanks_the_wrapped_in_samples(tmp_path):
    """
    The first samples of the shifted copy have no real data behind them, so they are
    zeroed before fitting.  Leaving them in would let wrapped-around signal drive the
    regression.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for files created by the test.
    """
    thetimestep, thenumpoints = 1.0, 256
    theoffset = 6.0
    theinput = _makeechoed(_makelfo(thenumpoints, 1.0 / thetimestep), theoffset, thetimestep, 0.4)

    theroot = str(tmp_path / "ec")
    echocancel(theinput, theoffset, thetimestep, theroot, 20)

    dummy, dummy2, thecolumns, thedata, dummy3, dummy4, dummy5 = tide_io.readbidstsv(
        f"{theroot}_desc-echocancellation_timeseries"
    )
    theecho = thedata[thecolumns.index("echo"), :]
    thenumblanked = int(np.ceil(theoffset / thetimestep))

    np.testing.assert_allclose(theecho[:thenumblanked], 0.0, atol=1e-12)
    assert np.any(theecho[thenumblanked:] != 0.0), "the whole echo was blanked"


# ==================== rapidtide_main guard clauses ====================
#
# These drive the real workflow on a 6x6x2 synthetic dataset.  A run that is rejected
# costs a fraction of a second because the guard fires before any correlation is done;
# the few tests that run to completion take a handful of seconds.

THEAFFINE = np.diag([3.0, 3.0, 3.0, 1.0])


# ==================== regressor start time (audit H2) ====================


@pytest.mark.unit
def test_getregressorstarttime_negates_a_bids_starttime():
    """A BIDS StartTime is the time of the first sample; rapidtide's inputstarttime is the
    delay into the file at the first TR, so the file's value must be negated."""
    assert getregressorstarttime(None, 3.0) == -3.0
    assert getregressorstarttime(None, -2.5) == 2.5


@pytest.mark.unit
def test_getregressorstarttime_prefers_regressorstart():
    """--regressorstart is already in the internal convention and overrides the file,
    including an explicit zero."""
    assert getregressorstarttime(1.5, 3.0) == 1.5
    assert getregressorstarttime(0.0, 3.0) == 0.0
    assert getregressorstarttime(-1.5, None) == -1.5


@pytest.mark.unit
def test_getregressorstarttime_defaults_to_zero():
    """With no start time from either source, the regressor starts with the data."""
    assert getregressorstarttime(None, None) == 0.0


@pytest.mark.unit
def test_computesynctime_honours_the_regressor_start():
    """A regressor whose file starts later than the data must sync like the aligned one.

    The external regressor is the global mean with its first two samples dropped, so its
    first sample is truly at +2 TR - the BIDS StartTime it would carry.  Its synctime must
    match that of the unshifted copy; comparing the two cancels any fixed offset in the
    cross-correlation itself.  Passing the start time with the wrong sign moves the
    result by twice the start time.
    """
    thetr = 1.5
    thefreq = 1.0 / thetr
    themean = _makelfo(400, thefreq, seed=11)
    theshifted = themean[2:]
    thestart = getregressorstarttime(None, 2 * thetr)

    thealigned = computesynctime(themean, thefreq, themean.copy(), thefreq, 0.0)
    thesync = computesynctime(themean, thefreq, theshifted, thefreq, thestart)

    np.testing.assert_allclose(thesync, thealigned, atol=0.1 * thetr)


@pytest.mark.unit
def test_autosync_offset_cancels_a_misdeclared_start():
    """Offsetting the regressor by its synctime must put it back where it belongs.

    The regressor is the global mean itself, but its start is declared 3 s (2 TR) wrong
    in each direction.  `setautosyncoffset` turns the synctime into the offset that
    `regressortimeaxis` applies; the resulting axis must start at 0, the true time of the first sample.  The
    opposite sign, used before, doubled the error to 6 s.  Odd lengths keep this
    independent of arbcorr's even-length zero-lag handling.
    """
    thetr = 1.5
    thefreq = 1.0 / thetr
    themean = _makelfo(401, thefreq, seed=11)
    for thedeclared in [-3.0, 3.0]:
        thesync = computesynctime(themean, thefreq, themean.copy(), thefreq, thedeclared)
        np.testing.assert_allclose(thesync, thedeclared, atol=1e-9)
        thenone = regressortimeaxis(len(themean), thetr, thedeclared, 0.0)
        theoptions = {}
        setautosyncoffset(theoptions, thesync)
        assert theoptions["offsettime_total"] == theoptions["offsettime"]
        theaxis = regressortimeaxis(len(themean), thetr, thedeclared, theoptions["offsettime"])
        np.testing.assert_allclose(thenone[0], -thedeclared)
        np.testing.assert_allclose(theaxis, np.arange(len(themean)) * thetr, atol=1e-9)


def _savevolume(thepath, thedata, thetr=None):
    """Write a NIfTI volume on the shared test grid.

    Parameters
    ----------
    thepath : str
        Where to write.
    thedata : NDArray
        3D or 4D array to save.
    thetr : float, optional
        If given, written into pixdim[4].

    Returns
    -------
    str
        The path written.
    """
    theimage = nb.Nifti1Image(thedata, THEAFFINE)
    theimage.header.set_xyzt_units("mm", "sec")
    if thetr is not None:
        theimage.header["pixdim"][4] = thetr
    nb.save(theimage, thepath)
    return thepath


@pytest.fixture(scope="module")
def thetinydataset(tmp_path_factory):
    """
    Build a small delayed-sinusoid dataset and the masks the guard tests need.

    The volume is deliberately tiny so that a full run takes seconds rather than the
    minute and a half the example dataset needs.  Module scoped because none of the
    tests modify it.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Create a temporary directory for fixture files.

    Returns
    -------
    dict
        Paths keyed by role, plus the containing directory under "dir".
    """
    thedir = tmp_path_factory.mktemp("rapidtideguards")
    thexsize, theysize, thenumslices, thetimepoints, thetr = 6, 6, 2, 100, 1.5
    thetimes = np.arange(thetimepoints) * thetr
    therng = np.random.RandomState(0)
    thedata = np.zeros((thexsize, theysize, thenumslices, thetimepoints), dtype=np.float32)
    for thex in range(thexsize):
        for they in range(theysize):
            for thez in range(thenumslices):
                thedata[thex, they, thez, :] = (
                    100.0
                    + 10.0 * np.sin(2.0 * np.pi * 0.05 * (thetimes - 0.3 * (thex + they)))
                    + therng.normal(0.0, 0.5, thetimepoints)
                )

    theshape = (thexsize, theysize, thenumslices)
    theleft = np.zeros(theshape, dtype=np.float32)
    theleft[:3] = 1.0
    theright = np.zeros(theshape, dtype=np.float32)
    theright[3:] = 1.0
    theterritories = np.zeros(theshape, dtype=np.float32)
    theterritories[:3] = 1.0
    theterritories[3:] = 2.0

    thepaths = {"dir": str(thedir), "tr": thetr, "shape": theshape}
    thepaths["fmri"] = _savevolume(str(thedir / "tiny.nii.gz"), thedata, thetr=thetr)
    thepaths["fullmask"] = _savevolume(
        str(thedir / "full.nii.gz"), np.ones(theshape, dtype=np.float32)
    )
    thepaths["emptymask"] = _savevolume(
        str(thedir / "empty.nii.gz"), np.zeros(theshape, dtype=np.float32)
    )
    thepaths["leftmask"] = _savevolume(str(thedir / "left.nii.gz"), theleft)
    thepaths["rightmask"] = _savevolume(str(thedir / "right.nii.gz"), theright)
    thepaths["territories"] = _savevolume(str(thedir / "terr.nii.gz"), theterritories)
    # deliberately on a different grid than the fmri data
    thepaths["wronggrid"] = _savevolume(
        str(thedir / "wronggrid.nii.gz"), np.ones((4, 4, 2), dtype=np.float32)
    )
    thepaths["constantdelay"] = _savevolume(
        str(thedir / "delay.nii.gz"), np.full(theshape, 1.5, dtype=np.float32)
    )
    thelabelfile = thedir / "onelabel.txt"
    thelabelfile.write_text("only_one_label\n")
    thepaths["onelabel"] = str(thelabelfile)
    return thepaths


def _runtiny(thedataset, theoutputname, theextraargs):
    """Run rapidtide on the tiny dataset with a single pass.

    Parameters
    ----------
    thedataset : dict
        The fixture dictionary.
    theoutputname : str
        Basename for this run's outputs.
    theextraargs : list of str
        Arguments appended to the standard set.

    Returns
    -------
    str
        The output root, so the caller can read results back.
    """
    theoutputroot = os.path.join(thedataset["dir"], theoutputname)
    run_rapidtide(
        [thedataset["fmri"], theoutputroot, "--passes", "1", "--nprocs", "1", "--nodenoise"]
        + theextraargs
    )
    return theoutputroot


def test_a_lagmin_longer_than_the_run_is_rejected(thetinydataset):
    """
    A search range wider than half the acquisition cannot be satisfied, and saying
    so beats correlating against lags that do not exist.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    with pytest.raises(ValueError, match="magnitude of lagmin exceeds"):
        _runtiny(
            thetinydataset,
            "lagmin",
            ["--corrmask", thetinydataset["fullmask"], "--searchrange", "-500", "10"],
        )


def test_a_lagmax_longer_than_the_run_is_rejected(thetinydataset):
    """
    The upper end of the search range is checked the same way as the lower end.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    with pytest.raises(ValueError, match="magnitude of lagmax exceeds"):
        _runtiny(
            thetinydataset,
            "lagmax",
            ["--corrmask", thetinydataset["fullmask"], "--searchrange", "-10", "500"],
        )


def test_an_empty_correlation_mask_is_rejected(thetinydataset):
    """
    With no voxels to process there is nothing to compute; the run has to stop
    rather than produce empty maps.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    with pytest.raises(ValueError, match="no voxels in the correlation mask"):
        _runtiny(thetinydataset, "emptymask", ["--corrmask", thetinydataset["emptymask"]])


def test_a_refine_include_mask_disjoint_from_the_corrmask_is_rejected(thetinydataset):
    """
    Both masks have voxels, but they do not overlap.

    An earlier check in maskutil only rejects a refine mask that is empty outright, so
    this condition - two perfectly valid masks that share no voxels - is caught here or
    not at all.  Refinement would otherwise proceed with nothing to refine from.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    with pytest.raises(ValueError, match="refine include mask does not leave any voxels"):
        _runtiny(
            thetinydataset,
            "incdisjoint",
            [
                "--corrmask",
                thetinydataset["leftmask"],
                "--refineinclude",
                thetinydataset["rightmask"],
            ],
        )


def test_a_refine_exclude_mask_covering_the_corrmask_is_rejected(thetinydataset):
    """
    The exclude mask leaves plenty of voxels in the volume, just none of the ones
    being processed.  maskutil only complains when the exclude mask covers everything.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    with pytest.raises(ValueError, match="refine exclude mask does not leave any voxels"):
        _runtiny(
            thetinydataset,
            "exccovers",
            [
                "--corrmask",
                thetinydataset["leftmask"],
                "--refineexclude",
                thetinydataset["leftmask"],
            ],
        )


def test_refine_include_and_exclude_masks_are_checked_together(thetinydataset):
    """
    When both are supplied it is their combination that has to leave voxels; each
    one alone is satisfiable here.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    with pytest.raises(ValueError, match="refine include and exclude masks"):
        _runtiny(
            thetinydataset,
            "bothmasks",
            [
                "--corrmask",
                thetinydataset["leftmask"],
                "--refineinclude",
                thetinydataset["fullmask"],
                "--refineexclude",
                thetinydataset["leftmask"],
            ],
        )


def test_a_territory_map_on_the_wrong_grid_is_rejected(thetinydataset):
    """
    Region averaging indexes the fmri data with the template, so a mismatched grid
    would silently average the wrong voxels together.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    with pytest.raises(SystemExit):
        _runtiny(
            thetinydataset,
            "terrgrid",
            [
                "--corrmask",
                thetinydataset["fullmask"],
                "--territorymap",
                thetinydataset["wronggrid"],
            ],
        )


def test_a_territory_label_count_mismatch_is_rejected(thetinydataset):
    """
    The template here has two regions but the label file names one, so the labels
    cannot be trusted to identify the columns that would be written.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    with pytest.raises(SystemExit):
        _runtiny(
            thetinydataset,
            "terrlabels",
            [
                "--corrmask",
                thetinydataset["fullmask"],
                "--territorymap",
                thetinydataset["territories"],
                "--territorylabels",
                thetinydataset["onelabel"],
            ],
        )


def test_territory_timecourses_are_written_and_named(thetinydataset):
    """
    The happy path for the territory option.

    The two regions are the two halves of the volume, which carry different delays, so
    the extracted timecourses have to differ - averaging the whole volume for both
    regions would produce identical columns and still look like a working feature.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    theoutputroot = _runtiny(
        thetinydataset,
        "terrok",
        [
            "--corrmask",
            thetinydataset["fullmask"],
            "--territorymap",
            thetinydataset["territories"],
        ],
    )

    (
        thesamplerate,
        thestarttime,
        thecolumns,
        thedata,
        dummy,
        dummy2,
        dummy3,
    ) = tide_io.readbidstsv(f"{theoutputroot}_desc-territory_timeseries")

    # two regions in the template, so two default labels, zero padded to one digit
    assert thecolumns == ["region_1", "region_2"]
    assert thedata.shape[0] == 2
    assert thesamplerate == pytest.approx(1.0 / thetinydataset["tr"])
    assert not np.allclose(thedata[0, :], thedata[1, :]), "both regions gave the same timecourse"


def test_a_fixed_delay_map_on_the_wrong_grid_is_rejected(thetinydataset):
    """
    A delay map is applied voxel by voxel, so its grid has to match the data.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    with pytest.raises(ValueError, match="fixed delay map dimensions do not match"):
        _runtiny(
            thetinydataset,
            "delaygrid",
            [
                "--corrmask",
                thetinydataset["fullmask"],
                "--nodelayfit",
                "--initialdelay",
                thetinydataset["wronggrid"],
            ],
        )


def test_a_fixed_delay_map_is_actually_applied(thetinydataset):
    """
    Reading the map is not enough - the delays in it have to end up in the output.

    The map here is a constant 1.5 seconds, and with fitting disabled every voxel's
    reported delay must be exactly that.  Without this check the map could be read and
    discarded and the dimension test above would still pass.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    theoutputroot = _runtiny(
        thetinydataset,
        "delayok",
        [
            "--corrmask",
            thetinydataset["fullmask"],
            "--nodelayfit",
            "--initialdelay",
            thetinydataset["constantdelay"],
        ],
    )

    dummy, thelagtimes, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
        f"{theoutputroot}_desc-maxtime_map.nii.gz"
    )

    np.testing.assert_allclose(thelagtimes, 1.5, atol=1e-5)


@pytest.mark.parametrize("thekind", ["constant", "map"])
def test_fixed_delays_outside_the_search_range_run(thetinydataset, thekind):
    """
    --nodelayfit must cover its fixed delays, even ones outside the default search range.

    The lag window built around the delays never reached lagmin and lagmax, so they kept
    the default -30 to 30 s, and a delay beyond 30 s indexed past the end of the lag axis
    (audit M10). Each voxel must now report exactly its fixed delay.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    thekind : str
        "constant" for a single delay of 40 s, "map" for delays from -25 to 35 s.
    """
    theshape = thetinydataset["shape"]
    if thekind == "constant":
        thedelay = "40.0"
        theexpected = np.full(theshape, 40.0)
        thewindow = (30.0, 50.0)
    else:
        theexpected = np.linspace(-25.0, 35.0, int(np.prod(theshape))).reshape(theshape)
        thedelay = _savevolume(
            os.path.join(thetinydataset["dir"], "widedelay.nii.gz"),
            theexpected.astype(np.float32),
        )
        thewindow = (-35.0, 45.0)
    theoutputroot = _runtiny(
        thetinydataset,
        f"widedelay{thekind}",
        ["--corrmask", thetinydataset["fullmask"], "--nodelayfit", "--initialdelay", thedelay],
    )

    np.testing.assert_allclose(_readmap(theoutputroot, "maxtime"), theexpected, atol=1e-4)
    assert np.all(np.isfinite(_readmap(theoutputroot, "maxcorr")))
    theoptions = _readrunoptions(theoutputroot)
    np.testing.assert_allclose((theoptions["lagmin"], theoptions["lagmax"]), thewindow)


def _readrunoptions(theoutputroot: str) -> dict:
    """Read a run's options file.

    Parameters
    ----------
    theoutputroot : str
        The run's output root.

    Returns
    -------
    dict
        The run options.
    """
    return tide_io.readoptionsfile(f"{theoutputroot}_desc-runoptions_info")


def test_convergence_mode_runs_past_its_first_pass(thetinydataset):
    """A --convergencethresh run must carry on past pass 1 and report why it stopped.

    A pass that had not converged used to leave refinestopreason unset, so every
    convergence run with more than one allowed pass died with an UnboundLocalError at
    the end of pass 1.  An unreachable threshold makes the run use all its passes.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    theoutputroot = _runtiny(
        thetinydataset,
        "converge",
        [
            "--numnull",
            "0",
            "--convergencethresh",
            "1e-12",
            "--maxpasses",
            "3",
            "--corrmask",
            thetinydataset["fullmask"],
        ],
    )

    theoptions = _readrunoptions(theoutputroot)
    assert theoptions["refinestopreason"] == "maxpassesreached"
    assert theoptions["actual_passes"] == 3
    assert {"regressormse_pass01", "regressormse_pass02", "regressormse_pass03"} <= set(theoptions)

    # each pass is compared with the previous pass's refined regressor (it used to be
    # compared with the initial one, so convergence almost never triggered)
    dummy, dummy2, thecolumns, thedata, dummy3, dummy4, dummy5 = tide_io.readbidstsv(
        f"{theoutputroot}_desc-refinedmovingregressor_timeseries.json"
    )
    therefined = {thename: thedata[i] for i, thename in enumerate(thecolumns)}
    for thepass in [2, 3]:
        np.testing.assert_allclose(
            theoptions[f"regressormse_pass{thepass:02d}"],
            np.mean(
                np.square(
                    therefined[f"filtered_pass{thepass - 1}"]
                    - therefined[f"filtered_pass{thepass}"]
                )
            ),
            rtol=1e-5,
        )


def test_a_final_refinement_is_not_reported_as_a_failure(thetinydataset):
    """Stopping after the last pass of --dofinalrefine is normal, and keeps the refine mask.

    An else attached to the wrong if used to label every stop "emptymask", log
    "refinement failed", and so skip writing the refine mask.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    theoutputroot = _runtiny(
        thetinydataset,
        "finalrefine",
        [
            "--numnull",
            "0",
            "--passes",
            "2",
            "--dofinalrefine",
            "--corrmask",
            thetinydataset["fullmask"],
        ],
    )

    theoptions = _readrunoptions(theoutputroot)
    assert theoptions["refinestopreason"] == "passesreached"
    assert os.path.exists(f"{theoutputroot}_desc-refine_mask.nii.gz")


@pytest.mark.unit
def test_makepseudodata_adds_each_voxels_mean_to_its_moving_signal():
    """The pseudofile is the voxel mean plus the removed sLFO signal, voxel by voxel."""
    themean = np.arange(24, dtype=np.float64).reshape((2, 3, 4)) * 10.0
    thevalid = np.array([1, 5, 23])
    themoving = np.arange(15, dtype=np.float64).reshape((3, 5))
    thepseudo = makepseudodata(themean, themoving, thevalid)
    assert thepseudo.shape == (3, 5)
    np.testing.assert_array_equal(thepseudo, themoving + np.array([[10.0], [50.0], [230.0]]))


@pytest.mark.parametrize("thestalemap", [False, True], ids=["freshdir", "stalemeanmap"])
def test_makepseudofile_uses_this_runs_mean(thetinydataset, thestalemap):
    """--makepseudofile must use this run's mean, whatever is in the output folder (audit M44).

    The pseudofile used to be built by rereading desc-mean_map from disk, but that map
    is only written later in the run.  In a fresh folder the run crashed; in a reused
    one it silently used the previous run's mean.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    thestalemap : bool
        Plant a wrong desc-mean_map in the output folder before the run.
    """
    theoutputroot = os.path.join(thetinydataset["dir"], f"pseudofile_{thestalemap}")
    if thestalemap:
        _savevolume(
            f"{theoutputroot}_desc-mean_map.nii.gz",
            np.full(thetinydataset["shape"], -1.0e4, dtype=np.float32),
        )
    run_rapidtide(
        [
            thetinydataset["fmri"],
            theoutputroot,
            "--passes",
            "1",
            "--nprocs",
            "1",
            "--numnull",
            "0",
            "--corrmask",
            thetinydataset["fullmask"],
            "--outputlevel",
            "more",
            "--makepseudofile",
        ]
    )

    # the mean map this run wrote (after its spatial filtering) is the one the
    # pseudofile is meant to be built on; a planted stale map must have been replaced
    dummy, themean, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
        f"{theoutputroot}_desc-mean_map.nii.gz"
    )
    dummy, thepseudo, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
        f"{theoutputroot}_desc-pseudofile_bold.nii.gz"
    )
    dummy, theremoved, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
        f"{theoutputroot}_desc-lfofilterRemoved_bold.nii.gz"
    )
    thefitted = np.any(theremoved != 0.0, axis=-1)
    assert np.sum(thefitted) > 0
    assert np.all(np.abs(themean[thefitted] - 100.0) < 5.0)
    thebaseline = (thepseudo - theremoved)[thefitted]
    np.testing.assert_allclose(
        thebaseline,
        np.repeat(themean[thefitted][:, None], thepseudo.shape[-1], axis=1),
        rtol=1e-5,
    )


@pytest.fixture(scope="module")
def thetwosideddataset(tmp_path_factory):
    """
    Build a small dataset whose delays straddle zero, from -1.5 s to +1.5 s along x.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Create a temporary directory for fixture files.

    Returns
    -------
    dict
        Paths keyed by role, the containing directory under "dir", and the true
        delay of every voxel under "delays".
    """
    thedir = tmp_path_factory.mktemp("twosided")
    thexsize, theysize, thenumslices, thetimepoints, thetr = 8, 4, 2, 120, 1.0
    thetimes = np.arange(thetimepoints) * thetr
    therng = np.random.RandomState(3)
    thebase = _makelfo(thetimepoints + 40, 1.0 / thetr, seed=11)
    thebasetimes = (np.arange(thetimepoints + 40) - 20) * thetr
    thedelays = np.zeros((thexsize, theysize, thenumslices), dtype=np.float64)
    thedata = np.zeros((thexsize, theysize, thenumslices, thetimepoints), dtype=np.float32)
    for thex in range(thexsize):
        thedelays[thex] = 3.0 * thex / (thexsize - 1) - 1.5
        for they in range(theysize):
            for thez in range(thenumslices):
                thedata[thex, they, thez, :] = (
                    100.0
                    + 10.0
                    * np.interp(thetimes - thedelays[thex, they, thez], thebasetimes, thebase)
                    + therng.normal(0.0, 0.2, thetimepoints)
                )
    theshape = (thexsize, theysize, thenumslices)
    return {
        "dir": str(thedir),
        "delays": thedelays,
        "fmri": _savevolume(str(thedir / "twosided.nii.gz"), thedata, thetr=thetr),
        "fullmask": _savevolume(str(thedir / "full.nii.gz"), np.ones(theshape, dtype=np.float32)),
    }


def test_refine_side_options_restrict_the_refine_mask(thetwosideddataset):
    """--refineupperlag and --refinelowerlag must reach the refiner (audit M1).

    They were parsed into lagmaskside and recorded in the run options, but never
    passed on, so every run refined from a two-sided mask.  On delays that straddle
    zero the one-sided masks must be disjoint, each on its own side, and together
    make up the two-sided mask.

    Parameters
    ----------
    thetwosideddataset : dict
        Paths to the two-sided synthetic dataset and its true delays.
    """
    themasks = {}
    for theside, theflag in (
        ("both", []),
        ("upper", ["--refineupperlag"]),
        ("lower", ["--refinelowerlag"]),
    ):
        theoutputroot = os.path.join(thetwosideddataset["dir"], f"side_{theside}")
        run_rapidtide(
            [
                thetwosideddataset["fmri"],
                theoutputroot,
                "--passes",
                "2",
                "--nprocs",
                "1",
                "--numnull",
                "0",
                "--nodenoise",
                "--corrmask",
                thetwosideddataset["fullmask"],
                "--norefineoffset",
                "--lagminthresh",
                "0.5",
                "--lagmaxthresh",
                "3.0",
                "--ampthresh",
                "0.1",
            ]
            + theflag
        )
        dummy, themask, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
            f"{theoutputroot}_desc-refine_mask.nii.gz"
        )
        themasks[theside] = themask > 0
    thedelays = thetwosideddataset["delays"]
    assert np.any(themasks["upper"]) and np.any(themasks["lower"])
    assert np.all(thedelays[themasks["upper"]] > 0.0)
    assert np.all(thedelays[themasks["lower"]] < 0.0)
    np.testing.assert_array_equal(themasks["both"], themasks["upper"] | themasks["lower"])


def test_sigmalimit_rejects_wider_fits(thetinydataset):
    """--sigmalimit must reach the fitter and fail fits wider than it (audit M2).

    The limit is set at the median width of an unlimited run, so roughly half the
    voxels that fit there must fail here, and every voxel that still fits must be
    within the limit.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    theextra = ["--numnull", "0", "--corrmask", thetinydataset["fullmask"]]
    theroots = {}
    thewidths = {}
    themasks = {}
    for thename, thelimit in (("nolimit", []), ("limited", None)):
        if thelimit is None:
            thelimit = ["--sigmalimit", f"{thelimitvalue:.4f}"]
        theroots[thename] = _runtiny(thetinydataset, f"sigmalimit_{thename}", theextra + thelimit)
        dummy, thewidths[thename], dummy2, dummy3, dummy4 = tide_io.readfromnifti(
            f"{theroots[thename]}_desc-maxwidth_map.nii.gz"
        )
        dummy, themask, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
            f"{theroots[thename]}_desc-corrfit_mask.nii.gz"
        )
        themasks[thename] = themask > 0
        if thename == "nolimit":
            thelimitvalue = float(np.median(thewidths["nolimit"][themasks["nolimit"]]))
    assert np.sum(themasks["limited"]) < np.sum(themasks["nolimit"])
    assert np.all(thewidths["limited"][themasks["limited"]] <= thelimitvalue + 1e-4)


@pytest.fixture(scope="module")
def theslicetimeddataset(tmp_path_factory):
    """
    Build a dataset with no real delays, whose slices are each sampled at a different
    point in the TR, as uncorrected multislice data is.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Create a temporary directory for fixture files.

    Returns
    -------
    dict
        Paths keyed by role, the containing directory under "dir", and the acquisition
        time of each slice in seconds under "slicetimes".
    """
    thedir = tmp_path_factory.mktemp("slicetimed")
    thexsize, theysize, thenumslices, thetimepoints, thetr = 4, 4, 4, 120, 1.5
    thefractions = np.array([0.0, 0.5, 0.25, 0.75])
    theslicetimes = thefractions * thetr
    thetimes = np.arange(thetimepoints) * thetr
    therng = np.random.RandomState(7)
    thebase = _makelfo(2 * thetimepoints + 40, 2.0 / thetr, seed=13)
    thebasetimes = (np.arange(2 * thetimepoints + 40) - 20) * thetr / 2.0
    thedata = np.zeros((thexsize, theysize, thenumslices, thetimepoints), dtype=np.float32)
    for thez in range(thenumslices):
        # every voxel carries the same signal; slice z just samples it slicetimes[z] late
        thesampled = np.interp(thetimes + theslicetimes[thez], thebasetimes, thebase)
        for thex in range(thexsize):
            for they in range(theysize):
                thedata[thex, they, thez, :] = (
                    100.0 + 10.0 * thesampled + therng.normal(0.0, 0.2, thetimepoints)
                )
    theshape = (thexsize, theysize, thenumslices)
    thefractionfile = thedir / "slicefractions.txt"
    thefractionfile.write_text("\n".join(f"{x}" for x in thefractions) + "\n")
    thesidecar = str(thedir / "slicetiming.json")
    tide_io.writedicttojson({"SliceTiming": list(theslicetimes)}, thesidecar)
    return {
        "dir": str(thedir),
        "tr": thetr,
        "shape": theshape,
        "slicetimes": theslicetimes,
        "fractionfile": str(thefractionfile),
        "sidecar": thesidecar,
        "fmri": _savevolume(str(thedir / "slicetimed.nii.gz"), thedata, thetr=thetr),
        "fullmask": _savevolume(str(thedir / "full.nii.gz"), np.ones(theshape, dtype=np.float32)),
    }


def _readmap(theoutputroot: str, thename: str) -> np.ndarray:
    """
    Read one of a run's 3D maps.

    Parameters
    ----------
    theoutputroot : str
        The run's output root.
    thename : str
        The map's desc, e.g. "maxtime".

    Returns
    -------
    np.ndarray
        The map.
    """
    dummy, themap, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
        f"{theoutputroot}_desc-{thename}_map.nii.gz"
    )
    return themap


def test_slicetimes_put_the_delays_in_acquisition_time(theslicetimeddataset):
    """--slicetimes must remove slice timing stripes from the delay maps (audit M6).

    It used to be parsed and never read.  Every voxel here sees the same signal, and only
    the slice acquisition times differ, so the corrected delays must be the same in every
    slice, exactly the uncorrected ones plus each slice's time, and saved alongside them.
    The text file (fractions of a TR) and the BIDS sidecar (seconds) must agree.
    """
    thedataset = theslicetimeddataset
    # no spatial filtering, which would blend neighbouring slices' timing together
    theextra = ["--numnull", "0", "--corrmask", thedataset["fullmask"], "--spatialfilt", "0"]
    theroots = {
        thename: _runtiny(thedataset, f"slicetimes_{thename}", theextra + theslicetimeargs)
        for thename, theslicetimeargs in (
            ("none", []),
            ("fractions", ["--slicetimes", thedataset["fractionfile"]]),
            ("sidecar", ["--slicetimes", thedataset["sidecar"]]),
            ("norefine", ["--slicetimes", thedataset["fractionfile"], "--norefinedelay"]),
        )
    }
    theslicetimes = np.broadcast_to(thedataset["slicetimes"], thedataset["shape"])
    themaxtimes = {thename: _readmap(theroot, "maxtime") for thename, theroot in theroots.items()}

    # uncorrected, each slice looks early by its acquisition time
    theuncorrectedmeans = np.mean(themaxtimes["none"], axis=(0, 1))
    np.testing.assert_allclose(
        theuncorrectedmeans - theuncorrectedmeans[0], -thedataset["slicetimes"], atol=0.1
    )
    for thename in ("fractions", "sidecar", "norefine"):
        np.testing.assert_allclose(_readmap(theroots[thename], "sliceoffset"), theslicetimes)
        np.testing.assert_allclose(
            themaxtimes[thename], themaxtimes["none"] + theslicetimes, atol=1e-5
        )
        assert np.ptp(np.mean(themaxtimes[thename], axis=(0, 1))) < 0.1
    assert not os.path.exists(f"{theroots['none']}_desc-sliceoffset_map.nii.gz")
    # without delay refinement there is no refined map, and maxtime is still corrected
    assert os.path.exists(f"{theroots['fractions']}_desc-maxtimerefined_map.nii.gz")
    assert not os.path.exists(f"{theroots['norefine']}_desc-maxtimerefined_map.nii.gz")


def test_slice_offsets_come_back_out_downstream(theslicetimeddataset, tmp_path):
    """Tools that regress against the data must undo the slice timing offsets (audit M6).

    removesliceoffsets must return a --slicetimes run's delays to the data's own grid, and
    retroregress must clean the data exactly as it does for the uncorrected run, while
    writing its delays in acquisition time with the offset map beside them.
    """
    thedataset = theslicetimeddataset
    theextra = ["--numnull", "0", "--corrmask", thedataset["fullmask"], "--spatialfilt", "0"]
    theroots = {
        "none": _runtiny(thedataset, "slicetimes_roundtripnone", theextra),
        "slicetimes": _runtiny(
            thedataset,
            "slicetimes_roundtrip",
            theextra + ["--slicetimes", thedataset["fractionfile"]],
        ),
    }
    theuncorrected = _readmap(theroots["none"], "maxtime")
    thefile = f"{theroots['slicetimes']}_desc-maxtime_map.nii.gz"
    dummy, thecorrected, theheader, dummy2, dummy3 = tide_io.readfromnifti(thefile)
    np.testing.assert_allclose(
        tide_io.removesliceoffsets(thecorrected, thefile, theheader), theuncorrected, atol=1e-5
    )
    # a delay map without an offset map beside it is left alone
    thelonely = str(tmp_path / "lonely_desc-maxtime_map.nii.gz")
    _savevolume(thelonely, theuncorrected.astype(np.float32))
    assert tide_io.removesliceoffsets(theuncorrected, thelonely, theheader) is theuncorrected
    # an offset map on another grid is refused rather than misapplied
    themismatched = str(tmp_path / "mismatched_desc-maxtime_map.nii.gz")
    _savevolume(themismatched, theuncorrected.astype(np.float32))
    _savevolume(
        str(tmp_path / "mismatched_desc-sliceoffset_map.nii.gz"),
        np.zeros((2, 2, 2), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="does not match the grid of"):
        tide_io.removesliceoffsets(theuncorrected, themismatched, theheader)

    theretro = {}
    for thename, theroot in theroots.items():
        theretro[thename] = str(tmp_path / f"retro_{thename}")
        run_retroregress(
            [thedataset["fmri"], theroot, "--alternateoutput", theretro[thename], "--nprocs", "1"]
        )
    dummy, thecleannone, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
        f"{theretro['none']}_desc-lfofilterCleaned_bold.nii.gz"
    )
    dummy, thecleanslice, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
        f"{theretro['slicetimes']}_desc-lfofilterCleaned_bold.nii.gz"
    )
    np.testing.assert_allclose(thecleanslice, thecleannone, atol=1e-4)
    theoffsets = _readmap(theretro["slicetimes"], "sliceoffset")
    np.testing.assert_allclose(
        theoffsets, np.broadcast_to(thedataset["slicetimes"], thedataset["shape"])
    )
    np.testing.assert_allclose(
        _readmap(theretro["slicetimes"], "maxtimerefined"),
        _readmap(theretro["none"], "maxtimerefined") + theoffsets,
        atol=1e-5,
    )


def test_a_slice_time_count_mismatch_is_rejected(theslicetimeddataset, tmp_path):
    """A slice timing file for a different number of slices must stop the run."""
    thebadfile = tmp_path / "threeslices.txt"
    thebadfile.write_text("0.0\n0.33\n0.66\n")
    with pytest.raises(ValueError, match="gives 3 slice times, but the data has 4 slices"):
        _runtiny(
            theslicetimeddataset,
            "slicetimes_mismatch",
            ["--numnull", "0", "--corrmask", theslicetimeddataset["fullmask"]]
            + ["--slicetimes", str(thebadfile)],
        )


@pytest.mark.parametrize("thedispersioncalc", [False, True], ids=["default", "dispersioncalc"])
def test_dispersioncalc_reaches_the_refiner(thetinydataset, thedispersioncalc):
    """--dispersioncalc must make refinement write its dispersion files (audit M7).

    It used to be parsed and never passed to the regressor refiner, so nothing was
    written.  The delay bins span the search range, one spectrum per bin.
    """
    theroot = _runtiny(
        thetinydataset,
        f"dispersioncalc_{thedispersioncalc}",
        ["--numnull", "0", "--corrmask", thetinydataset["fullmask"], "--passes", "2"]
        + (["--dispersioncalc"] if thedispersioncalc else []),
    )
    thefiles = [
        f"{theroot}_dispersioncalc{thename}_pass1.txt"
        for thename in ("vecs", "specmag", "specphase", "freqs")
    ]
    thewritten = [os.path.isfile(thefile) for thefile in thefiles]
    assert all(thewritten) if thedispersioncalc else not any(thewritten)
    if thedispersioncalc:
        therunoptions = _readrunoptions(theroot)
        thenumbins = len(
            np.arange(
                therunoptions["dispersioncalc_lower"],
                therunoptions["dispersioncalc_upper"],
                therunoptions["dispersioncalc_step"],
            )
        )
        thefreqs = np.loadtxt(thefiles[3])
        themags = np.loadtxt(thefiles[1], ndmin=2)
        assert themags.shape == (len(thefreqs), thenumbins)


def test_a_written_regressor_reads_back_with_the_same_alignment(thetinydataset, tmp_path):
    """Rapidtide's own regressor output must round-trip (audit H2).

    The first run takes an external regressor with --regressorstart 3.0, so rapidtide
    writes it back out with StartTime -3.0.  Passing that file in again, with no
    --regressorstart, must place the regressor exactly as the first run did, so the two
    delay maps match.  Reading StartTime with the wrong sign moves every delay by 6 s.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    tmp_path : pathlib.Path
        Directory for the external regressor.
    """
    dummy, thedata, thehdr, dummy2, dummy3 = tide_io.readfromnifti(thetinydataset["fmri"])
    themean = np.mean(thedata.reshape((-1, thedata.shape[-1])), axis=0)
    theregressor = str(tmp_path / "meanregressor")
    tide_io.writebidstsv(
        theregressor,
        themean,
        1.0 / thetinydataset["tr"],
        starttime=0.0,
        columns=["mean"],
        append=False,
    )
    thecommon = ["--corrmask", thetinydataset["fullmask"], "--numnull", "0"]

    thefirstroot = _runtiny(
        thetinydataset,
        "roundtrip_first",
        thecommon + ["--regressor", f"{theregressor}.json", "--regressorstart", "3.0"],
    )
    thewritten = f"{thefirstroot}_desc-initialmovingregressor_timeseries"
    dummy, thewrittenstart, dummy2, dummy3, dummy4, dummy5, dummy6 = tide_io.readbidstsv(
        thewritten
    )
    assert thewrittenstart == -3.0

    thesecondroot = _runtiny(
        thetinydataset,
        "roundtrip_second",
        thecommon + ["--regressor", f"{thewritten}.json:prefilt"],
    )

    thefirstlags = tide_io.readfromnifti(f"{thefirstroot}_desc-maxtime_map.nii.gz")[1]
    thesecondlags = tide_io.readfromnifti(f"{thesecondroot}_desc-maxtime_map.nii.gz")[1]
    np.testing.assert_allclose(np.median(thesecondlags - thefirstlags), 0.0, atol=0.1)


def test_initialdelay_is_discarded_without_nodelayfit(thetinydataset):
    """
    --initialdelay on its own is silently dropped by the parser.

    rapidtide_parser sets initialdelayvalue back to None whenever fixdelay is false, and
    fixdelay is only set by --nodelayfit.  Nothing in the help for --initialdelay says
    so, and no warning is issued, so a run asking for an initial delay map quietly gets
    an ordinary unconstrained fit instead.

    Pinned rather than fixed: the sensible repair could be either to have --initialdelay
    imply --nodelayfit or to honour an initial delay while still fitting, and those are
    different features.  Note that two of the three configurations in
    test_fullrunrapidtide_v1 pass --initialdelay without --nodelayfit and are therefore
    not testing the delay handling they appear to.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    """
    thebaseargs = [
        thetinydataset["fmri"],
        os.path.join(thetinydataset["dir"], "parseronly"),
        "--initialdelay",
        thetinydataset["constantdelay"],
    ]

    thedropped, dummy = rapidtide_parser.process_args(inputargs=thebaseargs)
    thekept, dummy2 = rapidtide_parser.process_args(inputargs=thebaseargs + ["--nodelayfit"])

    assert thedropped["fixdelay"] is False
    assert thedropped["initialdelayvalue"] is None, "the option appears to be honoured now"
    assert thekept["fixdelay"] is True
    assert thekept["initialdelayvalue"] == thetinydataset["constantdelay"]


# ==================== the preparation pass ====================


@pytest.fixture(scope="module")
def thepreppassdataset(tmp_path_factory):
    """
    Build a dataset large enough for the preparation pass to rebuild the regressor.

    The rebuild only happens when at least fifty voxels survive selection, so this
    volume is bigger than the one the guard tests use.  The delays are drawn from a
    small set of values so that a modal lag exists, and the noise is low so that the
    fits are good enough to pass the R2 threshold.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Create a temporary directory for fixture files.

    Returns
    -------
    dict
        Paths keyed by role, plus the containing directory under "dir".
    """
    thedir = tmp_path_factory.mktemp("preppass")
    thexsize, theysize, thenumslices, thetimepoints, thetr = 10, 10, 2, 100, 1.5
    thetimes = np.arange(thetimepoints) * thetr
    therng = np.random.RandomState(7)

    thesignal = np.zeros(thetimepoints, dtype=np.float64)
    for dummy in range(30):
        thefreq = therng.uniform(0.01, 0.15)
        thephase = therng.uniform(0.0, 2.0 * np.pi)
        thesignal += np.sin(2.0 * np.pi * thefreq * thetimes + thephase)
    thesignal /= np.std(thesignal)

    theshape = (thexsize, theysize, thenumslices)
    thedata = np.zeros(theshape + (thetimepoints,), dtype=np.float32)
    for thex in range(thexsize):
        for they in range(theysize):
            for thez in range(thenumslices):
                thedelay = 0.5 * ((thex + they) % 5)
                theshifted = np.interp(
                    thetimes - thedelay,
                    thetimes,
                    thesignal,
                    left=thesignal[0],
                    right=thesignal[-1],
                )
                thedata[thex, they, thez, :] = (
                    100.0 + 8.0 * theshifted + therng.normal(0.0, 0.3, thetimepoints)
                )

    thepaths = {"dir": str(thedir)}
    thepaths["fmri"] = _savevolume(str(thedir / "prep.nii.gz"), thedata, thetr=thetr)
    thepaths["fullmask"] = _savevolume(
        str(thedir / "prepmask.nii.gz"), np.ones(theshape, dtype=np.float32)
    )
    return thepaths


def _readregressorcolumns(theoutputroot):
    """Return the column names of the oversampled moving regressor file.

    Parameters
    ----------
    theoutputroot : str
        Output root of a completed run.

    Returns
    -------
    thecolumns : list of str
        The column names, one per regressor entry written.
    thedata : NDArray
        The regressor data, one row per column.
    """
    (
        dummy,
        dummy2,
        thecolumns,
        thedata,
        dummy3,
        dummy4,
        dummy5,
    ) = tide_io.readbidstsv(f"{theoutputroot}_desc-oversampledmovingregressor_timeseries")
    return thecolumns, thedata


@pytest.mark.slow
def test_preppass_rebuilds_the_regressor_from_clean_voxels(thepreppassdataset):
    """
    The whole point of --preppass is to replace the starting regressor with one
    built from voxels that fitted cleanly at a short delay.

    The rebuilt regressor is written as an extra entry in the moving regressor file, so
    its presence is what distinguishes a preparation pass that did something from one
    that ran and gave up.  It also has to differ from the regressor it replaced, which
    rules out the rebuild simply copying what was already there.

    Parameters
    ----------
    thepreppassdataset : object
        Value supplied as ``thepreppassdataset`` by the test case.
    """
    theoutputroot = os.path.join(thepreppassdataset["dir"], "prepdone")
    run_rapidtide(
        [
            thepreppassdataset["fmri"],
            theoutputroot,
            "--passes",
            "1",
            "--nprocs",
            "1",
            "--nodenoise",
            "--corrmask",
            thepreppassdataset["fullmask"],
            "--preppass",
            "--preppass-lag-window",
            "100",
            "--preppass-r2-threshold",
            "0.0",
        ]
    )

    thecolumns, thedata = _readregressorcolumns(theoutputroot)

    assert "pass1_preppass" in thecolumns, f"no rebuilt regressor was written: {thecolumns}"
    theoriginal = thedata[thecolumns.index("pass1"), :]
    therebuilt = thedata[thecolumns.index("pass1_preppass"), :]
    assert not np.allclose(theoriginal, therebuilt), "the rebuild reproduced the input regressor"


def _readgoodvoxelcount(theoutputroot):
    """Pull the number of voxels the preparation pass selected out of the run log.

    Parameters
    ----------
    theoutputroot : str
        Output root of a completed run.

    Returns
    -------
    int
        The count the preparation pass reported.

    Raises
    ------
    AssertionError
        If the log does not contain the line the preparation pass writes.
    """
    with open(f"{theoutputroot}_log.txt") as thefile:
        for theline in thefile:
            if "good voxels=" in theline:
                return int(theline.strip().split("good voxels=")[1].split()[0])
    raise AssertionError("the preparation pass did not report a voxel count")


@pytest.fixture(scope="module")
def thebimodaldataset(tmp_path_factory):
    """
    Build a dataset with two well separated delay populations.

    Half the voxels carry no delay and half are delayed by six seconds, which is far
    outside the selection window.  This makes the effect of the upper lag bound
    visible: only the early population may be selected.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Create a temporary directory for fixture files.

    Returns
    -------
    dict
        Paths keyed by role, the voxel counts, and the containing directory.
    """
    thedir = tmp_path_factory.mktemp("bimodal")
    thexsize, theysize, thenumslices, thetimepoints, thetr = 10, 10, 2, 100, 1.5
    thetimes = np.arange(thetimepoints) * thetr
    therng = np.random.RandomState(7)

    thesignal = np.zeros(thetimepoints, dtype=np.float64)
    for dummy in range(30):
        thefreq = therng.uniform(0.01, 0.15)
        thephase = therng.uniform(0.0, 2.0 * np.pi)
        thesignal += np.sin(2.0 * np.pi * thefreq * thetimes + thephase)
    thesignal /= np.std(thesignal)

    theshape = (thexsize, theysize, thenumslices)
    thedata = np.zeros(theshape + (thetimepoints,), dtype=np.float32)
    thenumlate = 0
    for thex in range(thexsize):
        for they in range(theysize):
            for thez in range(thenumslices):
                theislate = thex >= thexsize // 2
                thenumlate += 1 if theislate else 0
                thedelay = 6.0 if theislate else 0.0
                theshifted = np.interp(
                    thetimes - thedelay,
                    thetimes,
                    thesignal,
                    left=thesignal[0],
                    right=thesignal[-1],
                )
                thedata[thex, they, thez, :] = (
                    100.0 + 8.0 * theshifted + therng.normal(0.0, 0.3, thetimepoints)
                )

    thepaths = {
        "dir": str(thedir),
        "numvoxels": thexsize * theysize * thenumslices,
        "numlate": thenumlate,
    }
    thepaths["fmri"] = _savevolume(str(thedir / "bimodal.nii.gz"), thedata, thetr=thetr)
    thepaths["fullmask"] = _savevolume(
        str(thedir / "bimodalmask.nii.gz"), np.ones(theshape, dtype=np.float32)
    )
    return thepaths


@pytest.mark.slow
def test_preppass_excludes_voxels_delayed_past_the_modal_lag(thebimodaldataset):
    """
    Selection keeps voxels at or before the modal lag, never after it.

    That upper bound is what makes the rebuilt regressor an early, arterial one rather
    than an average over the whole vascular tree.  Half of this dataset is delayed six
    seconds, well past the mode, so those voxels must not be counted - with the bound
    removed the count would be the whole volume.  The lag window and R2 threshold are
    opened up so that the upper bound is the only thing doing the rejecting.

    Parameters
    ----------
    thebimodaldataset : object
        Value supplied as ``thebimodaldataset`` by the test case.
    """
    theoutputroot = os.path.join(thebimodaldataset["dir"], "bimodal")
    run_rapidtide(
        [
            thebimodaldataset["fmri"],
            theoutputroot,
            "--passes",
            "1",
            "--nprocs",
            "1",
            "--nodenoise",
            "--corrmask",
            thebimodaldataset["fullmask"],
            "--preppass",
            "--preppass-lag-window",
            "100",
            "--preppass-r2-threshold",
            "0.0",
        ]
    )

    thegoodcount = _readgoodvoxelcount(theoutputroot)
    theearlycount = thebimodaldataset["numvoxels"] - thebimodaldataset["numlate"]

    assert thegoodcount > 0, "nothing was selected at all"
    assert thegoodcount <= theearlycount, (
        f"{thegoodcount} voxels selected out of {thebimodaldataset['numvoxels']}, but only "
        f"{theearlycount} are at or before the modal lag - late voxels are being included"
    )


@pytest.mark.slow
def test_preppass_skips_the_rebuild_when_no_voxels_qualify(thepreppassdataset):
    """
    An R2 threshold no voxel can meet leaves nothing to rebuild from.

    The run has to continue with the regressor it already had rather than fail or write
    an empty one, so the extra entry must be absent while the run still completes.

    Parameters
    ----------
    thepreppassdataset : object
        Value supplied as ``thepreppassdataset`` by the test case.
    """
    theoutputroot = os.path.join(thepreppassdataset["dir"], "prepskip")
    run_rapidtide(
        [
            thepreppassdataset["fmri"],
            theoutputroot,
            "--passes",
            "1",
            "--nprocs",
            "1",
            "--nodenoise",
            "--corrmask",
            thepreppassdataset["fullmask"],
            "--preppass",
            "--preppass-r2-threshold",
            "1.5",
        ]
    )

    thecolumns, dummy = _readregressorcolumns(theoutputroot)

    assert thecolumns == ["pass1"], f"a regressor was rebuilt after all: {thecolumns}"
    # the run still produced its usual output
    assert os.path.exists(f"{theoutputroot}_desc-maxtime_map.nii.gz")


if __name__ == "__main__":
    thisfile = os.path.abspath(__file__)
    reporoot = os.path.abspath(os.path.join(os.path.dirname(thisfile), "..", ".."))
    if reporoot not in sys.path:
        sys.path.insert(0, reporoot)
    sys.exit(pytest.main([thisfile, "-v", "--import-mode=importlib"]))


# ==================== the pass 1 null fit uses the run's similarity metric ====================


@pytest.mark.parametrize(
    "themetric, thefunctype",
    [
        ("correlation", "correlation"),
        ("mutualinfo", "mutualinfo"),
        ("hybrid", "hybrid"),
        ("riptide", "correlation"),
    ],
)
def test_the_pass_one_null_fit_uses_the_similarity_metric(
    thetinydataset: dict, monkeypatch: pytest.MonkeyPatch, themetric: str, thefunctype: str
) -> None:
    """The fitter is built with the run's similarity metric (audit M16).

    It used to be built as a correlation fitter and only told the metric when the first
    delay fit started, so pass 1's null functions - mutual information ones included -
    were fit with the correlation rules. A hybrid fitter could not be built at all.

    Parameters
    ----------
    thetinydataset : dict
        The tiny dataset fixture.
    monkeypatch : pytest.MonkeyPatch
        Wraps the null distribution calculation to record the fitter it is given.
    themetric : str
        The --similaritymetric value to run with.
    thefunctype : str
        The function type the fitter should have; riptide's null functions are
        correlations.
    """
    thefunctypes = []
    therealgetnull = tide_nullsimfunc.getNullDistributionData

    def _recordinggetnull(*args, **kwargs):
        """Record the fitter's function type, then compute the nulls as usual."""
        thefunctypes.append(args[2].functype)
        return therealgetnull(*args, **kwargs)

    monkeypatch.setattr(tide_nullsimfunc, "getNullDistributionData", _recordinggetnull)
    _runtiny(
        thetinydataset,
        f"nullfunctype_{themetric}",
        [
            "--similaritymetric",
            themetric,
            "--numnull",
            "20",
            "--corrmask",
            thetinydataset["fullmask"],
        ],
    )
    assert thefunctypes == [thefunctype]


# ==================== --bipolar refinement keeps anticorrelated voxels ====================


def test_bipolar_refinement_adds_anticorrelated_voxels(tmp_path) -> None:
    """With --bipolar, anticorrelated voxels add to the refined regressor (audit M18).

    The refinement weighting already carries each voxel's sign, and the refiner used to
    flip the negative voxels a second time, so they were subtracted. Here two thirds of
    the voxels see the signal inverted, so a double flip turns the pass 2 regressor
    upside down. Every voxel has zero delay, so --lagminthresh 0 lets them all into the
    refine mask.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the synthetic dataset and the outputs.
    """
    thexsize, theysize, thenumslices, thetimepoints, thetr = 6, 6, 2, 200, 1.5
    thesignal = _makelfo(thetimepoints, 1.0 / thetr, seed=3)
    thesignal /= np.std(thesignal)
    therng = np.random.RandomState(1)
    thedata = np.zeros((thexsize, theysize, thenumslices, thetimepoints), dtype=np.float32)
    thesigns = np.where(np.arange(thexsize * theysize * thenumslices) % 3 == 0, 1.0, -1.0)
    for theindex, (thex, they, thez) in enumerate(np.ndindex(thexsize, theysize, thenumslices)):
        thedata[thex, they, thez, :] = (
            100.0 + 5.0 * thesigns[theindex] * thesignal + therng.normal(0.0, 0.5, thetimepoints)
        )
    thefmri = _savevolume(str(tmp_path / "bipolar.nii.gz"), thedata, thetr=thetr)
    themask = _savevolume(
        str(tmp_path / "full.nii.gz"),
        np.ones((thexsize, theysize, thenumslices), dtype=np.float32),
    )
    theregressor = str(tmp_path / "signal")
    tide_io.writebidstsv(
        theregressor, thesignal, 1.0 / thetr, starttime=0.0, columns=["signal"], append=False
    )

    theoutputroot = str(tmp_path / "bipolarrun")
    run_rapidtide(
        [
            thefmri,
            theoutputroot,
            "--passes",
            "2",
            "--nprocs",
            "1",
            "--nodenoise",
            "--numnull",
            "0",
            "--bipolar",
            "--lagminthresh",
            "0.0",
            "--corrmask",
            themask,
            "--regressor",
            f"{theregressor}.json",
        ]
    )

    dummy, dummy2, thecolumns, theregressors, dummy3, dummy4, dummy5 = tide_io.readbidstsv(
        f"{theoutputroot}_desc-movingregressor_timeseries"
    )
    thepass1 = theregressors[thecolumns.index("pass1")]
    thepass2 = theregressors[thecolumns.index("pass2")]
    # pass 1 is the supplied signal, band-pass filtered
    assert np.corrcoef(thepass1, thesignal)[0, 1] > 0.9
    # pass 2 is refined from the voxels, two thirds of them anticorrelated
    assert np.corrcoef(thepass2, thepass1)[0, 1] > 0.95


# ==================== --bipolar significance uses the correlation's magnitude ====================


def test_bipolar_significance_counts_anticorrelated_voxels(tmp_path) -> None:
    """With --bipolar, nulls and p values are on the magnitude of the correlation (audit M19).

    The null fit's thresholds used two tailed percentiles on what was already a fit of the
    magnitude, and the p value map looked up the signed correlation, so every
    anticorrelated voxel came out at p = 1 however strong it was.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the synthetic dataset and the outputs.
    """
    thexsize, theysize, thenumslices, thetimepoints, thetr = 6, 6, 2, 200, 1.5
    thesignal = _makelfo(thetimepoints, 1.0 / thetr, seed=3)
    thesignal /= np.std(thesignal)
    therng = np.random.RandomState(1)
    thedata = np.zeros((thexsize, theysize, thenumslices, thetimepoints), dtype=np.float32)
    thesigns = np.where(np.arange(thexsize * theysize * thenumslices) % 3 == 0, 1.0, -1.0)
    for theindex, (thex, they, thez) in enumerate(np.ndindex(thexsize, theysize, thenumslices)):
        thedata[thex, they, thez, :] = (
            100.0 + 5.0 * thesigns[theindex] * thesignal + therng.normal(0.0, 5.0, thetimepoints)
        )
    thefmri = _savevolume(str(tmp_path / "bipolar.nii.gz"), thedata, thetr=thetr)
    themask = _savevolume(
        str(tmp_path / "full.nii.gz"),
        np.ones((thexsize, theysize, thenumslices), dtype=np.float32),
    )
    theregressor = str(tmp_path / "signal")
    tide_io.writebidstsv(
        theregressor, thesignal, 1.0 / thetr, starttime=0.0, columns=["signal"], append=False
    )

    theoutputroot = str(tmp_path / "bipolarsig")
    run_rapidtide(
        [
            thefmri,
            theoutputroot,
            "--passes",
            "1",
            "--nprocs",
            "1",
            "--nodenoise",
            "--numnull",
            "1000",
            "--bipolar",
            "--corrmask",
            themask,
            "--regressor",
            f"{theregressor}.json",
        ]
    )

    thecorr = _readmap(theoutputroot, "maxcorr").ravel()
    theneglogp = _readmap(theoutputroot, "neglog10p").ravel()
    theoptions = _readrunoptions(theoutputroot)
    thepositive, thenegative = thesigns > 0.0, thesigns < 0.0
    assert np.all(thecorr[thepositive] > 0.0)
    assert np.all(thecorr[thenegative] < 0.0)
    # the voxels' strengths match in magnitude, so their p values must too
    assert np.median(theneglogp[thenegative]) > 1.3
    assert np.median(theneglogp[thenegative]) == pytest.approx(
        np.median(theneglogp[thepositive]), abs=0.3
    )
    # and the fitted threshold agrees with the one read straight from the nulls
    assert theoptions["p_lt_0p050_pass1_fitthresh"] == pytest.approx(
        theoptions["p_lt_0p050_pass1_thresh.txt"], abs=0.02
    )


# ==================== temporal masks ====================


def _writetext(thepath, thelines: list[str]) -> str:
    """Write lines to a text file and return its path.

    Parameters
    ----------
    thepath : pathlib.Path
        Where to write the file.
    thelines : list of str
        The lines to write.

    Returns
    -------
    str
        The file's path.
    """
    thepath.write_text("\n".join(thelines) + "\n")
    return str(thepath)


@pytest.mark.unit
def test_maketemporalmasks_without_files_returns_none():
    """No mask files means no temporal masking at all."""
    thex = np.arange(10) * 2.0
    assert maketemporalmasks(None, None, thex, np.arange(37) * 0.5) == (None, None)


@pytest.mark.unit
def test_maketemporalmasks_builds_an_exclude_only_mask_on_the_fmri_axes(tmp_path):
    """An exclude-only mask zeroes its epoch on both the TR and the oversampled axis."""
    thex = np.arange(20) * 2.0
    theosx = np.arange(77) * 0.5
    theexclude = _writetext(tmp_path / "exclude.txt", ["10.0 9.0"])

    tmask_y, tmaskos_y = maketemporalmasks(None, theexclude, thex, theosx)

    assert tmask_y.shape == thex.shape
    assert tmaskos_y.shape == theosx.shape
    np.testing.assert_array_equal(tmask_y[5:10], 0.0)
    np.testing.assert_array_equal(np.delete(tmask_y, range(5, 10)), 1.0)
    # the oversampled mask follows the TR mask, with no spline over- or undershoot
    np.testing.assert_allclose(tmaskos_y, np.interp(theosx, thex, tmask_y))
    assert np.all((tmaskos_y >= 0.0) & (tmaskos_y <= 1.0))


@pytest.mark.unit
def test_maketemporalmasks_combines_include_and_exclude(tmp_path):
    """A point is used only if it is in an include epoch and in no exclude epoch."""
    thex = np.arange(20) * 2.0
    theinclude = _writetext(tmp_path / "include.txt", ["4.0 21.0"])
    theexclude = _writetext(tmp_path / "exclude.txt", ["10.0 5.0"])

    tmask_y, dummy = maketemporalmasks(theinclude, theexclude, thex, np.arange(77) * 0.5)

    theexpected = np.zeros(20)
    theexpected[2:13] = 1.0
    theexpected[5:8] = 0.0
    np.testing.assert_array_equal(tmask_y, theexpected)


@pytest.mark.unit
def test_maketemporalmasks_takes_one_value_per_fmri_timepoint(tmp_path):
    """A per-timepoint mask file has one value per TR, whatever the regressor's rate."""
    thex = np.arange(20) * 2.0
    thevalues = ["1"] * 20
    thevalues[3] = "0"
    theinclude = _writetext(tmp_path / "pertr.txt", thevalues)

    tmask_y, dummy = maketemporalmasks(theinclude, None, thex, np.arange(77) * 0.5)
    assert tmask_y[3] == 0.0
    assert np.sum(tmask_y) == 19.0

    with pytest.raises(ValueError):
        maketemporalmasks(theinclude, None, np.arange(25) * 2.0, np.arange(97) * 0.5)


def _readmovingregressors(theoutputroot: str) -> dict:
    """Read the probe regressor used in each pass, on the fMRI time axis.

    Parameters
    ----------
    theoutputroot : str
        The run's output root.

    Returns
    -------
    dict
        The regressors, keyed by column name (pass1, pass2, ...).
    """
    dummy, dummy2, thecolumns, thedata, dummy3, dummy4, dummy5 = tide_io.readbidstsv(
        f"{theoutputroot}_desc-movingregressor_timeseries.json"
    )
    return {thename: thedata[i] for i, thename in enumerate(thecolumns)}


def test_an_exclude_only_temporal_mask_applies_to_refined_regressors(thetinydataset, tmp_path):
    """--texcludemask alone must blank its epoch in the refined regressors too.

    The refiner used to apply the temporal mask only when --tincludemask was given, so
    an exclude-only mask shaped pass 1 and was then silently dropped.

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    tmp_path : pathlib.Path
        Directory for the mask file.
    """
    theexclude = _writetext(tmp_path / "exclude.txt", ["30.0 30.0"])
    theoutputroot = _runtiny(
        thetinydataset,
        "texcludeonly",
        [
            "--numnull",
            "0",
            "--passes",
            "2",
            "--corrmask",
            thetinydataset["fullmask"],
            "--texcludemask",
            theexclude,
        ],
    )

    theregressors = _readmovingregressors(theoutputroot)
    thetimes = np.arange(len(theregressors["pass1"])) * thetinydataset["tr"]
    theexcluded = (thetimes >= 30.0) & (thetimes < 60.0)
    for thepass in ["pass1", "pass2"]:
        # masked points are flat (zero before normalization), the rest still vary
        assert np.ptp(theregressors[thepass][theexcluded]) < 1e-5
        assert np.ptp(theregressors[thepass][~theexcluded]) > 1.0


def test_a_temporal_mask_works_with_an_external_regressor_at_another_rate(
    thetinydataset, tmp_path
):
    """A temporal mask must line up with the fMRI data when the regressor is not at 1/TR.

    The mask used to be built on the regressor's own time axis and multiplied into the
    fMRI-rate regressors, which crashed on a shape mismatch (or, for a per-timepoint
    file, refused a file with one value per TR).

    Parameters
    ----------
    thetinydataset : dict
        Paths to the small synthetic dataset, masks, and output directory.
    tmp_path : pathlib.Path
        Directory for the regressor and mask files.
    """
    theregressorfreq = 10.0
    thetimes = np.arange(int(100 * thetinydataset["tr"] * theregressorfreq)) / theregressorfreq
    theregressor = tmp_path / "regressor.txt"
    np.savetxt(theregressor, np.sin(2.0 * np.pi * 0.05 * thetimes))
    thevalues = ["1"] * 100
    for i in range(20, 40):
        thevalues[i] = "0"
    theinclude = _writetext(tmp_path / "pertr.txt", thevalues)

    theoutputroot = _runtiny(
        thetinydataset,
        "tmaskexternal",
        [
            "--numnull",
            "0",
            "--passes",
            "2",
            "--corrmask",
            thetinydataset["fullmask"],
            "--regressor",
            str(theregressor),
            "--regressorfreq",
            str(theregressorfreq),
            "--tincludemask",
            theinclude,
        ],
    )

    theregressors = _readmovingregressors(theoutputroot)
    for thepass in ["pass1", "pass2"]:
        assert len(theregressors[thepass]) == 100
        assert np.ptp(theregressors[thepass][20:40]) < 1e-5
        assert np.ptp(np.delete(theregressors[thepass], range(20, 40))) > 1.0


# ==================== confound regression in the final sLFO filter ====================


@pytest.fixture(scope="module")
def theconfoundeddataset(tmp_path_factory) -> dict:
    """
    Build a small delayed-sinusoid dataset with a broadband confound in every voxel.

    The confound is white noise, so it has power outside the LFO band and survives
    the sLFO filter unless the motion/confound regression removes it.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Create a temporary directory for fixture files.

    Returns
    -------
    dict
        Paths keyed by role, the containing directory under "dir", and the confound
        timecourse under "confound".
    """
    thedir = tmp_path_factory.mktemp("rapidtideconfounds")
    thexsize, theysize, thenumslices, thetimepoints, thetr = 6, 6, 2, 100, 1.5
    thetimes = np.arange(thetimepoints) * thetr
    therng = np.random.RandomState(1)
    theconfound = therng.normal(0.0, 1.0, thetimepoints)
    thedata = np.zeros((thexsize, theysize, thenumslices, thetimepoints), dtype=np.float32)
    for thex in range(thexsize):
        for they in range(theysize):
            for thez in range(thenumslices):
                thedata[thex, they, thez, :] = (
                    100.0
                    + 10.0 * np.sin(2.0 * np.pi * 0.05 * (thetimes - 0.3 * (thex + they)))
                    + 5.0 * theconfound
                    + therng.normal(0.0, 0.5, thetimepoints)
                )
    theshape = (thexsize, theysize, thenumslices)
    thepaths = {"dir": str(thedir), "confound": theconfound}
    thepaths["fmri"] = _savevolume(str(thedir / "confounded.nii.gz"), thedata, thetr=thetr)
    thepaths["fullmask"] = _savevolume(
        str(thedir / "full.nii.gz"), np.ones(theshape, dtype=np.float32)
    )
    thepaths["confoundfile"] = str(thedir / "confound.txt")
    np.savetxt(thepaths["confoundfile"], theconfound)
    return thepaths


@pytest.mark.parametrize(
    "thereadoption",
    [["--spatialfilt", "1.0"], ["--denoisesourcefile", None]],
    ids=["spatialfilt", "denoisesourcefile"],
)
def test_the_final_sLFO_filter_keeps_the_confound_regression(
    theconfoundeddataset: dict, thereadoption: list
) -> None:
    """
    Data reread for the final sLFO filter must still have the confounds regressed out.

    With spatial smoothing or a denoise source file, the unsmoothed data are read back
    from disk for the final regression.  That reread used to skip the motion/confound
    regression, so the confound came back in lfofilterCleaned.

    The data the final filter worked on are lfofilterCleaned + lfofilterRemoved.  That
    sum is checked rather than lfofilterCleaned alone: once the LFO signal is removed,
    the small residual is dominated by the chance projection of the LFO signal onto the
    confound, which the confound regression took out first and the sLFO fit then
    removes a second time.

    Parameters
    ----------
    theconfoundeddataset : dict
        Paths to the confounded dataset, its confound file, and the output directory.
    thereadoption : list
        The option that makes the final regression reread the data.  A None value is
        replaced by the input fMRI file.
    """
    theextraargs = [
        theconfoundeddataset["fmri"] if thearg is None else thearg for thearg in thereadoption
    ]
    theoutputroot = os.path.join(theconfoundeddataset["dir"], f"reread_{thereadoption[0][2:]}")
    run_rapidtide(
        [
            theconfoundeddataset["fmri"],
            theoutputroot,
            "--passes",
            "1",
            "--nprocs",
            "1",
            "--corrmask",
            theconfoundeddataset["fullmask"],
            "--confoundfile",
            theconfoundeddataset["confoundfile"],
            "--noconfoundderiv",
            "--outputlevel",
            "more",
        ]
        + theextraargs
    )
    dummy, thecleaned, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
        f"{theoutputroot}_desc-lfofilterCleaned_bold.nii.gz"
    )
    dummy, theremoved, dummy2, dummy3, dummy4 = tide_io.readfromnifti(
        f"{theoutputroot}_desc-lfofilterRemoved_bold.nii.gz"
    )
    thefilterinput = (thecleaned + theremoved).reshape((-1, thecleaned.shape[-1]))
    theconfound = theconfoundeddataset["confound"]
    thecorrs = np.array([np.corrcoef(thetc, theconfound)[0, 1] for thetc in thefilterinput])
    assert np.max(np.fabs(thecorrs)) < 1e-3, "the final sLFO filter ran on unregressed data"


# ==================== confound regression in the initial regressor ====================


@pytest.fixture(scope="module")
def thelfoconfoundeddataset(tmp_path_factory):
    """
    Build a small delayed-LFO dataset with one strong confound added to every voxel.

    The confound is itself an LFO band signal, independent of the moving signal and
    twice its amplitude, so a probe regressor built before confound regression is
    dominated by it, while one built from the confound-cleaned data cannot contain it.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Create a temporary directory for fixture files.

    Returns
    -------
    dict
        Paths keyed by role, the confound timecourse under "confound", and the
        containing directory under "dir".
    """
    thedir = tmp_path_factory.mktemp("lfoconfounded")
    thexsize, theysize, thenumslices, thetimepoints, thetr = 6, 6, 2, 120, 1.5
    thetimes = np.arange(thetimepoints) * thetr
    therng = np.random.RandomState(1)
    thefreqs = therng.uniform(0.01, 0.2, 30)
    thephases = therng.uniform(0.0, 2.0 * np.pi, 30)
    theconfound = 20.0 * _makelfo(thetimepoints, 1.0 / thetr, seed=11) / np.sqrt(15.0)
    thedata = np.zeros((thexsize, theysize, thenumslices, thetimepoints), dtype=np.float32)
    for thex in range(thexsize):
        for they in range(theysize):
            thedelay = 0.3 * (thex + they)
            thesignal = np.sum(
                np.sin(
                    2.0 * np.pi * thefreqs[:, None] * (thetimes[None, :] - thedelay)
                    + thephases[:, None]
                ),
                axis=0,
            )
            for thez in range(thenumslices):
                thedata[thex, they, thez, :] = (
                    1000.0
                    + 10.0 * thesignal / np.sqrt(15.0)
                    + theconfound
                    + therng.normal(0.0, 0.5, thetimepoints)
                )

    theshape = (thexsize, theysize, thenumslices)
    theterritories = np.zeros(theshape, dtype=np.float32)
    theterritories[:3] = 1.0
    theterritories[3:] = 2.0
    thepaths = {"dir": str(thedir), "confound": theconfound}
    thepaths["fmri"] = _savevolume(str(thedir / "confounded.nii.gz"), thedata, thetr=thetr)
    thepaths["fullmask"] = _savevolume(
        str(thedir / "full.nii.gz"), np.ones(theshape, dtype=np.float32)
    )
    thepaths["territories"] = _savevolume(str(thedir / "terr.nii.gz"), theterritories)
    theconfoundfile = thedir / "confound.txt"
    np.savetxt(theconfoundfile, theconfound)
    thepaths["confoundfile"] = str(theconfoundfile)
    return thepaths


def _confoundedrun(thedataset: dict, theoutputname: str, theextraargs: list) -> str:
    """Run rapidtide once on the confounded dataset.

    Parameters
    ----------
    thedataset : dict
        The confounded fixture dictionary.
    theoutputname : str
        Basename for this run's outputs.
    theextraargs : list of str
        Arguments appended to the standard set.

    Returns
    -------
    str
        The output root, so the caller can read results back.
    """
    theoutputroot = os.path.join(thedataset["dir"], theoutputname)
    run_rapidtide(
        [
            thedataset["fmri"],
            theoutputroot,
            "--passes",
            "1",
            "--nprocs",
            "1",
            "--nodenoise",
            "--numnull",
            "0",
            "--corrmask",
            thedataset["fullmask"],
            "--territorymap",
            thedataset["territories"],
        ]
        + theextraargs
    )
    return theoutputroot


def _readtsvcolumns(thefilename: str) -> dict:
    """Read a BIDS tsv file into a dictionary of columns.

    Parameters
    ----------
    thefilename : str
        File name, without the .tsv/.json extension.

    Returns
    -------
    dict
        Column name mapped to its timecourse.
    """
    (
        dummy,
        dummy2,
        thecolumns,
        thedata,
        dummy3,
        dummy4,
        dummy5,
    ) = tide_io.readbidstsv(thefilename)
    return dict(zip(thecolumns, np.atleast_2d(thedata)))


def _corr(thefirst: np.ndarray, thesecond: np.ndarray) -> float:
    """Pearson correlation of two equal-length timecourses.

    Parameters
    ----------
    thefirst, thesecond : NDArray
        The timecourses.

    Returns
    -------
    float
        Their correlation coefficient.
    """
    return float(np.corrcoef(thefirst, thesecond)[0, 1])


def test_initial_regressor_is_free_of_the_confounds(thelfoconfoundeddataset):
    """
    The default probe regressor is built from the confound-cleaned data.

    With --confoundfile, the global mean used to be taken from the data before confound
    regression, so it carried the confound and the sLFO fit put part of the confound
    back into the denoised data.  The initial regressor, the moving regressor written
    from it, and the territory timecourses all have to be uncorrelated with the
    confound once it has been regressed out.  Without the confound file the same
    regressor is dominated by the confound, which shows the test can tell the two apart.

    Parameters
    ----------
    thelfoconfoundeddataset : dict
        Paths to the confounded synthetic dataset and the injected confound.
    """
    theconfound = thelfoconfoundeddataset["confound"]
    theclean = _confoundedrun(
        thelfoconfoundeddataset,
        "withconfounds",
        ["--confoundfile", thelfoconfoundeddataset["confoundfile"], "--noconfoundderiv"],
    )
    theregional = _readtsvcolumns(f"{theclean}_desc-regionalprefilter_timeseries")
    theinitial = _readtsvcolumns(f"{theclean}_desc-initialmovingregressor_timeseries")
    theterritories = _readtsvcolumns(f"{theclean}_desc-territory_timeseries")
    assert abs(_corr(theregional["startregressormask_LFO"], theconfound)) < 0.05
    assert abs(_corr(theinitial["prefilt"], theconfound)) < 0.05
    for thename in ["region_1", "region_2"]:
        assert abs(_corr(theterritories[thename], theconfound)) < 1e-6, thename

    theraw = _confoundedrun(thelfoconfoundeddataset, "noconfounds", [])
    theregional = _readtsvcolumns(f"{theraw}_desc-regionalprefilter_timeseries")
    assert abs(_corr(theregional["startregressormask_LFO"], theconfound)) > 0.8
