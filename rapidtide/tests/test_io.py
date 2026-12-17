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
import copy
import json
import os
import tempfile

import nibabel as nib
import numpy as np
import pytest

import rapidtide.fit as tide_fit
import rapidtide.io as tide_io
from rapidtide.tests.utils import create_dir, get_examples_path, get_test_temp_path, mse


def test_io(debug=True, local=False, displayplots=False):
    # set input and output directories
    """
    Verify io.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    local : bool, optional
        Use the local mode of the test harness.
    displayplots : bool, optional
        Display plots from the test.
    """
    exampleroot = get_examples_path(local)
    testtemproot = get_test_temp_path(local)

    # create outputdir if it doesn't exist
    create_dir(testtemproot)

    # test checkifnifti
    assert tide_io.checkifnifti("test.nii") == True
    assert tide_io.checkifnifti("test.nii.gz") == True
    assert tide_io.checkifnifti("test.txt") == False

    # test checkiftext
    assert tide_io.checkiftext("test.nii") == False
    assert tide_io.checkiftext("test.nii.gz") == False
    assert tide_io.checkiftext("test.txt") == True

    # test getniftiroot
    assert tide_io.getniftiroot("test.nii") == "test"
    assert tide_io.getniftiroot("test.nii.gz") == "test"
    assert tide_io.getniftiroot("test.txt") == "test.txt"

    # test parsefilespec
    thefile, thespec = tide_io.parsefilespec("mymask.nii.gz:1,3,4-8,APARC_SUBCORTGRAY")
    assert thefile == "mymask.nii.gz"
    assert thespec == "1,3,4-8,APARC_SUBCORTGRAY"
    assert tide_io.colspectolist(thespec) == [
        1,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        17,
        18,
        19,
        20,
        26,
        27,
        28,
        47,
        48,
        49,
        50,
        51,
        52,
        53,
        54,
        55,
        56,
        58,
        59,
        60,
        96,
        97,
    ]

    # test fmritimeinfo
    fmritimeinfothresh = 1e-2
    tr, timepoints = tide_io.fmritimeinfo(os.path.join(exampleroot, "sub-HAPPYTEST.nii.gz"))
    assert np.fabs(tr - 1.16) < fmritimeinfothresh
    assert timepoints == 110
    tr, timepoints = tide_io.fmritimeinfo(os.path.join(exampleroot, "sub-RAPIDTIDETEST.nii.gz"))
    assert np.fabs(tr - 1.5) < fmritimeinfothresh
    assert timepoints == 260

    # test niftifile reading
    sizethresh = 1e-3
    happy_img, happy_data, happy_hdr, happydims, happysizes = tide_io.readfromnifti(
        os.path.join(exampleroot, "sub-HAPPYTEST.nii.gz")
    )
    fmri_img, fmri_data, fmri_hdr, fmridims, fmrisizes = tide_io.readfromnifti(
        os.path.join(exampleroot, "sub-RAPIDTIDETEST.nii.gz")
    )
    targetdims = [4, 65, 89, 64, 110, 1, 1, 1]
    targetsizes = [-1.00, 2.39583, 2.395830, 2.4, 1.16, 0.00, 0.00, 0.00]
    if debug:
        print("happydims:", happydims)
        print("targetdims:", targetdims)
        print("happysizes:", happysizes)
        print("targetsizes:", targetsizes)
    for i in range(len(targetdims)):
        assert targetdims[i] == happydims[i]
    assert mse(np.array(targetsizes), np.array(happysizes)) < sizethresh

    # test file writing
    datathresh = 2e-3  # relaxed threshold because sub-RAPIDTIDETEST has been converted to INT16
    tide_io.savetonifti(
        fmri_data, fmri_hdr, os.path.join(testtemproot, "sub-RAPIDTIDETEST_copy.nii.gz")
    )
    (
        fmricopy_img,
        fmricopy_data,
        fmricopy_hdr,
        fmricopydims,
        fmricopysizes,
    ) = tide_io.readfromnifti(os.path.join(testtemproot, "sub-RAPIDTIDETEST_copy.nii.gz"))
    assert tide_io.checkspacematch(fmri_hdr, fmricopy_hdr)
    assert tide_io.checktimematch(fmridims, fmridims)
    assert mse(fmri_data, fmricopy_data) < datathresh

    # test file header comparisons
    assert tide_io.checkspacematch(happy_hdr, happy_hdr)
    assert not tide_io.checkspacematch(happy_hdr, fmri_hdr)
    assert tide_io.checktimematch(happydims, happydims)
    assert not tide_io.checktimematch(happydims, fmridims)

    # test writing and reading text files
    debug = False
    DESTDIR = testtemproot
    SOURCEDIR = exampleroot
    EPSILON = 1e-5
    numpoints = 100
    the2darray = np.zeros((6, numpoints), dtype=float)
    the2darray[0, :] = np.linspace(0, 1.0, numpoints, endpoint=False)
    the2darray[1, :] = np.sin(the2darray[0, :] * 2.0 * np.pi)
    the2darray[2, :] = np.cos(the2darray[0, :] * 2.0 * np.pi)
    the2darray[3, :] = np.cos(2.0 * the2darray[0, :] * 2.0 * np.pi)
    the2darray[4, :] = np.cos(3.0 * the2darray[0, :] * 2.0 * np.pi)
    the2darray[5, :] = np.cos(4.0 * the2darray[0, :] * 2.0 * np.pi)

    thecols = [
        "RotX",
        "RotY",
        "RotZ",
        "X",
        "Y",
        "Z",
    ]

    inputsamplerate = 10.0
    inputstarttime = 0.5

    thetests = [
        ["text", False, ".txt"],
        ["csv", False, ".csv"],
        ["bidscontinuous", False, ".tsv"],
        ["bidscontinuous", True, ".tsv.gz"],
        ["plaintsv", False, ".tsv"],
        ["plaintsv", True, ".tsv.gz"],
    ]

    print("writing files as a unit")
    for thistest in thetests:
        thetype = thistest[0]
        compressed = thistest[1]
        if compressed:
            compname = "compressed"
        else:
            compname = "uncompressed"

        thefileroot = os.path.join(DESTDIR, f"testout_withcol_{thetype}_{compname}")
        if thetype == "text":
            thefileroot += ".par"
        if thetype == "csv":
            thefileroot += ".csv"
        print(f"\t writing: {thefileroot}")
        tide_io.writevectorstotextfile(
            the2darray,
            thefileroot,
            samplerate=inputsamplerate,
            starttime=inputstarttime,
            columns=thecols,
            compressed=compressed,
            filetype=thetype,
            lineend="",
            debug=debug,
        )
        thefileroot = os.path.join(DESTDIR, f"testout_nocol_{thetype}_{compname}")
        if thetype == "text":
            thefileroot += ".par"
        if thetype == "csv":
            thefileroot += ".csv"
        print(f"\t writing: {thefileroot}")
        tide_io.writevectorstotextfile(
            the2darray,
            thefileroot,
            samplerate=inputsamplerate,
            starttime=inputstarttime,
            columns=None,
            compressed=compressed,
            filetype=thetype,
            lineend="",
            debug=debug,
        )

    theappendtests = [
        ["bidscontinuous", False, ".tsv"],
        ["bidscontinuous", True, ".tsv.gz"],
    ]

    print("writing files with append")
    for thistest in theappendtests:
        thetype = thistest[0]
        compressed = thistest[1]
        if compressed:
            compname = "compressed"
        else:
            compname = "uncompressed"

        print(f"{the2darray.shape=}")
        thefileroot = os.path.join(DESTDIR, f"testout_withcol_{thetype}_{compname}")
        print(f"\t writing: {thefileroot}")
        tide_io.writebidstsv(
            thefileroot + "_append",
            the2darray[:5, :],
            inputsamplerate,
            starttime=inputstarttime,
            columns=thecols[:5],
            compressed=compressed,
            debug=debug,
        )
        tide_io.writebidstsv(
            thefileroot + "_append",
            the2darray[5, :],
            inputsamplerate,
            starttime=inputstarttime,
            columns=[thecols[5]],
            compressed=compressed,
            append=True,
            debug=debug,
        )

    print("reading complete files")
    for thistest in thetests:
        thetype = thistest[0]
        compressed = thistest[1]
        if compressed:
            compname = "compressed"
        else:
            compname = "uncompressed"

        for colspec in ["withcol", "nocol"]:
            if debug:
                print("\n\n\n")
            thefileroot = os.path.join(DESTDIR, f"testout_{colspec}_{thetype}_{compname}")

            if thetype == "text":
                theextension = ".par"
                if colspec == "nocol":
                    motionfilename = thefileroot + theextension
            elif thetype == "csv":
                theextension = ".csv"
            else:
                if compressed:
                    theextension = ".tsv.gz"
                else:
                    theextension = ".tsv"

            print("reading:", thetype, compressed, thefileroot)
            (
                thesamplerate,
                thestarttime,
                thecolumns,
                thedata,
                compressed,
                filetype,
            ) = tide_io.readvectorsfromtextfile(
                thefileroot + theextension, onecol=False, debug=debug
            )
            """
            print(f"\t{thesamplerate=}")
            print(f"\t{thestarttime=}")
            print(f"\t{thecolumns=}")
            print(f"\t{thedata=}")
            print(f"\t{compressed=}")
            print(f"\t{filetype=}")
            """

            if thetype == "text":
                assert thesamplerate is None
                assert thestarttime is None
                assert thecolumns is None
                assert filetype == "text"
            elif thetype == "csv":
                assert thesamplerate is None
                assert thestarttime is None
                if thefileroot.find("nocol") > 0:
                    assert len(thecolumns) == len(thecols)
                    for i in range(6):
                        assert thecolumns[i] == tide_io.makecolname(i, 0)
                else:
                    assert len(thecolumns) == len(thecols)
                    for i in range(6):
                        assert thecolumns[i] == thecols[i]
                assert filetype == "csv"
            elif thetype == "bidscontinuous":
                assert thesamplerate == inputsamplerate
                assert thestarttime == inputstarttime
                if thefileroot.find("nocol") > 0:
                    assert len(thecolumns) == len(thecols)
                    for i in range(6):
                        assert thecolumns[i] == tide_io.makecolname(i, 0)
                else:
                    assert len(thecolumns) == len(thecols)
                    for i in range(6):
                        assert thecolumns[i] == thecols[i]
                assert filetype == "bidscontinuous"
            elif thetype == "plaintsv":
                assert thesamplerate == None
                assert thestarttime == None
                if thefileroot.find("nocol") > 0:
                    assert len(thecolumns) == len(thecols)
                    for i in range(6):
                        assert thecolumns[i] == tide_io.makecolname(i, 0)
                else:
                    assert len(thecolumns) == len(thecols)
                    for i in range(6):
                        assert thecolumns[i] == thecols[i]
                assert filetype == "plaintsv"
            assert np.max(np.fabs(thedata - the2darray)) < EPSILON

    print("reading single columns")
    for thistest in thetests:
        print()
        thetype = thistest[0]
        compressed = thistest[1]
        if compressed:
            compname = "compressed"
        else:
            compname = "uncompressed"

        for colspec in ["withcol", "nocol"]:
            if debug:
                print("\n\n\n")
            thefileroot = os.path.join(DESTDIR, f"testout_{colspec}_{thetype}_{compname}")

            if thetype == "text":
                theextension = ".par"
                if colspec == "nocol":
                    motionfilename = thefileroot + theextension
            elif thetype == "csv":
                theextension = ".csv"
            else:
                if compressed:
                    theextension = ".tsv.gz"
                else:
                    theextension = ".tsv"

            if thetype == "text":
                thespec = ":4"
            elif thetype == "csv":
                if colspec == "nocol":
                    thespec = ":4"
                else:
                    thespec = ":Y"
            elif thetype == "bidscontinuous":
                if colspec == "nocol":
                    thespec = ":4"
                else:
                    thespec = ":Y"
            elif thetype == "plaintsv":
                if colspec == "nocol":
                    thespec = ":4"
                else:
                    thespec = ":Y"
            else:
                raise ValueError("illegal file type")
            print("reading:", thetype, compressed, thefileroot)
            (
                thesamplerate,
                thestarttime,
                thecolumns,
                thedata,
                compressed,
                filetype,
            ) = tide_io.readvectorsfromtextfile(
                thefileroot + theextension + thespec, onecol=True, debug=debug
            )
            if thetype == "text":
                assert thesamplerate is None
                assert thestarttime is None
                assert thecolumns is None
                assert filetype == "text"
            elif thetype == "csv":
                assert thesamplerate is None
                assert thestarttime is None
                assert filetype == "csv"
            elif thetype == "bidscontinuous":
                assert thesamplerate == inputsamplerate
                assert thestarttime == inputstarttime
                assert filetype == "bidscontinuous"
            elif thetype == "plaintsv":
                assert thesamplerate == None
                assert thestarttime == None
                assert filetype == "plaintsv"
            assert np.max(np.fabs(thedata - the2darray[4, :])) < EPSILON

    # now check motion file routines
    assert not tide_io.checkifparfile("afilename.txt")
    assert tide_io.checkifparfile("afilename.par")

    othermotiondict = tide_io.readparfile(motionfilename)
    theinitmotiondict = tide_io.readmotion(motionfilename)
    theexpandedmotionregressors, thelabels = tide_fit.calcexpandedregressors(
        theinitmotiondict,
        labels=["xtrans", "ytrans", "ztrans", "xrot", "yrot", "zrot"],
        deriv=True,
    )
    if debug:
        print(theexpandedmotionregressors.shape)
        print(theexpandedmotionregressors)
    assert np.max(np.fabs(theexpandedmotionregressors[3, :] - the2darray[0, :])) < EPSILON
    assert np.max(np.fabs(theexpandedmotionregressors[4, :] - the2darray[1, :])) < EPSILON
    assert np.max(np.fabs(theexpandedmotionregressors[5, :] - the2darray[2, :])) < EPSILON
    assert np.max(np.fabs(theexpandedmotionregressors[0, :] - the2darray[3, :])) < EPSILON
    assert np.max(np.fabs(theexpandedmotionregressors[1, :] - the2darray[4, :])) < EPSILON
    assert np.max(np.fabs(theexpandedmotionregressors[2, :] - the2darray[5, :])) < EPSILON
    assert np.max(np.fabs(theexpandedmotionregressors[3, :] - the2darray[0, :])) < EPSILON

    # test fmriheaderinfo
    fmritimeinfothresh = 1e-2
    thesizes, thedims = tide_io.fmriheaderinfo(os.path.join(SOURCEDIR, "sub-HAPPYTEST.nii.gz"))
    if debug:
        print(thedims)
        print(thesizes)
    targetdims = [4, 65, 89, 64, 110, 1, 1, 1]
    targetsizes = [-1.000000, 2.395830, 2.395830, 2.400000, 1.160000, 0.000000, 0.000000, 0.000000]
    for i in range(len(targetdims)):
        assert targetdims[i] == thedims[i]
        assert np.fabs(targetsizes[i] - thesizes[i]) < EPSILON

    tide_io.niftisplit(
        os.path.join(SOURCEDIR, "sub-HAPPYTEST.nii.gz"), os.path.join(DESTDIR, "splittest"), axis=3
    )

    mergelist = []
    for i in range(10):
        mergelist.append(os.path.join(DESTDIR, "splittest" + str(i).zfill(4)))
    if debug:
        print(mergelist)
    tide_io.niftimerge(mergelist, os.path.join(DESTDIR, "merged"))

    tide_io.niftiroi(
        os.path.join(SOURCEDIR, "sub-HAPPYTEST.nii.gz"), os.path.join(DESTDIR, "roi"), 2, 9
    )

    dummy, dataarray, theheader, thedims, thesizes = tide_io.readfromnifti(
        os.path.join(DESTDIR, "roi")
    )
    thetypes = [
        np.uint8,
        np.int16,
        np.int32,
        np.float32,
        np.complex64,
        np.float64,
        np.int8,
        np.uint16,
        np.uint32,
        np.int64,
        np.uint64,
        np.complex128,
    ]
    for thedtype in thetypes:
        tide_io.savetonifti(
            dataarray.astype(thedtype), theheader, os.path.join(DESTDIR, "dtypetest"), debug=debug
        )


# ==================== Helpers for test_io2 ====================

EPSILON = 1e-5


def _make_4d_nifti(tmpdir, shape=(4, 5, 3, 10), name="test4d"):
    """
    Create a 4D NIfTI file with random data and return path, data, header.

    Parameters
    ----------
    tmpdir : py.path.local
        Temporary directory for files created by the test.
    shape : tuple of int, optional
        Dimensions of the test array.
    name : str, optional
        Value supplied as ``name`` by the test case.

    Returns
    -------
    tuple
        Values supplied together for the test case.
    """
    data = np.random.RandomState(42).randn(*shape).astype(np.float64)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    filepath = os.path.join(tmpdir, name + ".nii.gz")
    nib.save(img, filepath)
    return filepath, data, img.header.copy()


def _make_3d_nifti(tmpdir, shape=(4, 5, 3), name="test3d"):
    """
    Create a 3D NIfTI file with random data and return path, data, header.

    Parameters
    ----------
    tmpdir : py.path.local
        Temporary directory for files created by the test.
    shape : tuple of int, optional
        Dimensions of the test array.
    name : str, optional
        Value supplied as ``name`` by the test case.

    Returns
    -------
    tuple
        Values supplied together for the test case.
    """
    data = np.random.RandomState(42).randn(*shape).astype(np.float64)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    filepath = os.path.join(tmpdir, name + ".nii.gz")
    nib.save(img, filepath)
    return filepath, data, img.header.copy()


def _make_text_vec(tmpdir, data, name="testvec.txt"):
    """
    Write a 1D array to a text file, one value per line.

    Parameters
    ----------
    tmpdir : py.path.local
        Temporary directory for files created by the test.
    data : array-like
        Data passed to the test helper.
    name : str, optional
        Value supplied as ``name`` by the test case.

    Returns
    -------
    str
        The ``filepath`` value supplied to the caller.
    """
    filepath = os.path.join(tmpdir, name)
    np.savetxt(filepath, data)
    return filepath


def _make_par_file(tmpdir, npoints=20, name="motion.par"):
    """
    Create a .par file with 6 columns of motion data.

    Parameters
    ----------
    tmpdir : py.path.local
        Temporary directory for files created by the test.
    npoints : int, optional
        Value supplied as ``npoints`` by the test case.
    name : str, optional
        Value supplied as ``name`` by the test case.

    Returns
    -------
    tuple
        Values supplied together for the test case.
    """
    rng = np.random.RandomState(42)
    data = rng.randn(npoints, 6)
    filepath = os.path.join(tmpdir, name)
    np.savetxt(filepath, data)
    return filepath, data


def _make_2d_array(nrows=6, ncols=100):
    """
    Create a 2D test array.

    Parameters
    ----------
    nrows : int, optional
        Value supplied as ``nrows`` by the test case.
    ncols : int, optional
        Value supplied as ``ncols`` by the test case.

    Returns
    -------
    numpy.ndarray
        Output values supplied to the caller.
    """
    arr = np.zeros((nrows, ncols), dtype=float)
    t = np.linspace(0, 1.0, ncols, endpoint=False)
    arr[0, :] = t
    arr[1, :] = np.sin(t * 2 * np.pi)
    arr[2, :] = np.cos(t * 2 * np.pi)
    arr[3, :] = np.sin(2 * t * 2 * np.pi)
    arr[4, :] = np.cos(2 * t * 2 * np.pi)
    arr[5, :] = np.sin(3 * t * 2 * np.pi)
    return arr


# ==================== parseniftidims tests ====================


def parseniftidims_basic(debug=False):
    """
    Test parseniftidims extracts correct dimensions.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("parseniftidims_basic")
    dims = np.array([4, 64, 80, 32, 100, 1, 1, 1])
    nx, ny, nz, nt = tide_io.parseniftidims(dims)
    assert nx == 64
    assert ny == 80
    assert nz == 32
    assert nt == 100


def parseniftidims_3d(debug=False):
    """
    Test parseniftidims with 3D data (nt=1).

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("parseniftidims_3d")
    dims = np.array([3, 10, 20, 30, 1, 1, 1, 1])
    nx, ny, nz, nt = tide_io.parseniftidims(dims)
    assert nx == 10
    assert ny == 20
    assert nz == 30
    assert nt == 1


# ==================== parseniftisizes tests ====================


def parseniftisizes_basic(debug=False):
    """
    Test parseniftisizes extracts correct sizes.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("parseniftisizes_basic")
    sizes = np.array([-1.0, 2.0, 2.0, 3.0, 1.5, 0.0, 0.0, 0.0])
    dx, dy, dz, dt = tide_io.parseniftisizes(sizes)
    assert dx == 2.0
    assert dy == 2.0
    assert dz == 3.0
    assert dt == 1.5


# ==================== niftifromarray tests ====================


def niftifromarray_basic(debug=False):
    """
    Test niftifromarray creates valid NIfTI image.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("niftifromarray_basic")
    data = np.random.randn(10, 10, 10)
    img = tide_io.niftifromarray(data)
    assert isinstance(img, nib.Nifti1Image)
    assert img.shape == (10, 10, 10)
    np.testing.assert_array_almost_equal(img.affine, np.eye(4))


def niftifromarray_4d(debug=False):
    """
    Test niftifromarray with 4D data.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("niftifromarray_4d")
    data = np.zeros((3, 4, 5, 6))
    img = tide_io.niftifromarray(data)
    assert img.shape == (3, 4, 5, 6)


# ==================== niftihdrfromarray tests ====================


def niftihdrfromarray_basic(debug=False):
    """
    Test niftihdrfromarray creates valid NIfTI header.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("niftihdrfromarray_basic")
    data = np.random.randn(5, 5, 5)
    hdr = tide_io.niftihdrfromarray(data)
    assert isinstance(hdr, nib.Nifti1Header)
    dims = hdr["dim"]
    assert dims[1] == 5
    assert dims[2] == 5
    assert dims[3] == 5


# ==================== niftisplitext tests ====================


def niftisplitext_niigz(debug=False):
    """
    Test niftisplitext with .nii.gz extension.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("niftisplitext_niigz")
    name, ext = tide_io.niftisplitext("myimage.nii.gz")
    assert name == "myimage"
    assert ext == ".nii.gz"


def niftisplitext_nii(debug=False):
    """
    Test niftisplitext with .nii extension.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("niftisplitext_nii")
    name, ext = tide_io.niftisplitext("myimage.nii")
    assert name == "myimage"
    assert ext == ".nii"


def niftisplitext_path(debug=False):
    """
    Test niftisplitext with full path.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("niftisplitext_path")
    name, ext = tide_io.niftisplitext("/data/sub-01/func/bold.nii.gz")
    assert name == "/data/sub-01/func/bold"
    assert ext == ".nii.gz"


# ==================== checkifcifti tests ====================


def checkifcifti_nifti(debug=False):
    """
    Test checkifcifti returns False for standard NIfTI file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkifcifti_nifti")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath, _, _ = _make_3d_nifti(tmpdir)
        assert not tide_io.checkifcifti(filepath)


# ==================== checkspaceresmatch tests ====================


def checkspaceresmatch_same(debug=False):
    """
    Test checkspaceresmatch with identical resolutions.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkspaceresmatch_same")
    sizes = np.array([-1.0, 2.0, 2.0, 2.0, 1.0])
    assert tide_io.checkspaceresmatch(sizes, sizes)


def checkspaceresmatch_different(debug=False):
    """
    Test checkspaceresmatch with different resolutions.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkspaceresmatch_different")
    sizes1 = np.array([-1.0, 2.0, 2.0, 2.0, 1.0])
    sizes2 = np.array([-1.0, 3.0, 2.0, 2.0, 1.0])
    assert not tide_io.checkspaceresmatch(sizes1, sizes2)


def checkspaceresmatch_within_tolerance(debug=False):
    """
    Test checkspaceresmatch with sizes within tolerance.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkspaceresmatch_within_tolerance")
    sizes1 = np.array([-1.0, 2.0, 2.0, 2.0, 1.0])
    sizes2 = np.array([-1.0, 2.0001, 2.0001, 2.0001, 1.0])
    assert tide_io.checkspaceresmatch(sizes1, sizes2, tolerance=1e-3)


# ==================== checkspacedimmatch tests ====================


def checkspacedimmatch_same(debug=False):
    """
    Test checkspacedimmatch with identical dimensions.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkspacedimmatch_same")
    dims = np.array([4, 64, 64, 32, 100, 1, 1, 1])
    assert tide_io.checkspacedimmatch(dims, dims)


def checkspacedimmatch_different(debug=False):
    """
    Test checkspacedimmatch with different dimensions.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkspacedimmatch_different")
    dims1 = np.array([4, 64, 64, 32, 100, 1, 1, 1])
    dims2 = np.array([4, 64, 64, 33, 100, 1, 1, 1])
    assert not tide_io.checkspacedimmatch(dims1, dims2)


# ==================== checktimematch tests (with skip) ====================


def checktimematch_with_skip(debug=False):
    """
    Test checktimematch with skip parameters.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checktimematch_with_skip")
    dims1 = np.array([4, 64, 64, 32, 100, 1, 1, 1])
    dims2 = np.array([4, 64, 64, 32, 95, 1, 1, 1])
    assert tide_io.checktimematch(dims1, dims2, numskip1=5, numskip2=0)
    assert not tide_io.checktimematch(dims1, dims2, numskip1=0, numskip2=0)


# ==================== checkdatamatch tests ====================


def checkdatamatch_identical(debug=False):
    """
    Test checkdatamatch with identical data.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkdatamatch_identical")
    data = np.array([1.0, 2.0, 3.0, 4.0])
    msematch, absmatch = tide_io.checkdatamatch(data, data)
    assert msematch
    assert absmatch


def checkdatamatch_different(debug=False):
    """
    Test checkdatamatch with very different data.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkdatamatch_different")
    data1 = np.array([1.0, 2.0, 3.0])
    data2 = np.array([10.0, 20.0, 30.0])
    msematch, absmatch = tide_io.checkdatamatch(data1, data2)
    assert not msematch
    assert not absmatch


def checkdatamatch_close(debug=False):
    """
    Test checkdatamatch with close but not identical data.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkdatamatch_close")
    data1 = np.array([1.0, 2.0, 3.0])
    data2 = np.array([1.0 + 1e-14, 2.0, 3.0])
    msematch, absmatch = tide_io.checkdatamatch(data1, data2)
    assert msematch
    assert absmatch


# ==================== checkniftifilematch tests ====================


def checkniftifilematch_same(debug=False):
    """
    Test checkniftifilematch with identical files.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkniftifilematch_same")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath, data, hdr = _make_3d_nifti(tmpdir)
        assert tide_io.checkniftifilematch(filepath, filepath)


def checkniftifilematch_different(debug=False):
    """
    Test checkniftifilematch with different files.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("checkniftifilematch_different")
    with tempfile.TemporaryDirectory() as tmpdir:
        f1, _, _ = _make_3d_nifti(tmpdir, shape=(4, 5, 3), name="a")
        f2, _, _ = _make_3d_nifti(tmpdir, shape=(6, 7, 3), name="b")
        assert not tide_io.checkniftifilematch(f1, f2)


# ==================== makedestarray tests ====================


def makedestarray_nifti_3d(debug=False):
    """
    Test makedestarray for 3D NIFTI output.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makedestarray_nifti_3d")
    arr, iss = tide_io.makedestarray((4, 5, 3), filetype="nifti")
    assert arr.shape == (60,)
    assert iss == 60


def makedestarray_nifti_4d(debug=False):
    """
    Test makedestarray for 4D NIFTI output.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makedestarray_nifti_4d")
    arr, iss = tide_io.makedestarray((4, 5, 3, 10), filetype="nifti")
    assert arr.shape == (60, 10)
    assert iss == 60


def makedestarray_text_1d(debug=False):
    """
    Test makedestarray for 1D text output.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makedestarray_text_1d")
    arr, iss = tide_io.makedestarray(100, filetype="text")
    assert arr.shape == (100,)
    assert iss == 100


def makedestarray_text_2d(debug=False):
    """
    Test makedestarray for 2D text output.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makedestarray_text_2d")
    arr, iss = tide_io.makedestarray((100, 5), filetype="text")
    assert arr.shape == (100, 5)
    assert iss == 100


def makedestarray_cifti(debug=False):
    """
    Test makedestarray for CIFTI output.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makedestarray_cifti")
    arr, iss = tide_io.makedestarray((10, 50), filetype="cifti")
    assert arr.shape == (50, 10)
    assert iss == 50


# ==================== populatemap tests ====================


def populatemap_1d_validvoxels(debug=False):
    """
    Test populatemap with 1D array and valid voxels.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("populatemap_1d_validvoxels")
    themap = np.array([10.0, 20.0, 30.0])
    validvoxels = np.array([1, 3, 5])
    outarray = np.zeros(8)
    result = tide_io.populatemap(themap, 8, validvoxels, outarray)
    assert result[1] == 10.0
    assert result[3] == 20.0
    assert result[5] == 30.0
    assert result[0] == 0.0
    assert result[2] == 0.0


def populatemap_1d_no_validvoxels(debug=False):
    """
    Test populatemap with 1D array and no mask.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("populatemap_1d_no_validvoxels")
    themap = np.array([1.0, 2.0, 3.0, 4.0])
    outarray = np.zeros(4)
    result = tide_io.populatemap(themap, 4, None, outarray)
    np.testing.assert_array_equal(result, themap)


def populatemap_2d_validvoxels(debug=False):
    """
    Test populatemap with 2D array and valid voxels.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("populatemap_2d_validvoxels")
    themap = np.array([[1.0, 2.0], [3.0, 4.0]])
    validvoxels = np.array([0, 2])
    outarray = np.zeros((4, 2))
    result = tide_io.populatemap(themap, 4, validvoxels, outarray)
    np.testing.assert_array_equal(result[0], [1.0, 2.0])
    np.testing.assert_array_equal(result[2], [3.0, 4.0])
    np.testing.assert_array_equal(result[1], [0.0, 0.0])


# ==================== makeMNI tests ====================


def makeMNI_res2(debug=False):
    """
    Test makeMNI at 2mm resolution.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makeMNI_res2")
    data, hdr, affine = tide_io.makeMNI(2)
    assert data.shape == (91, 109, 91, 1)
    assert affine[0][0] == -2.0


def makeMNI_res1(debug=False):
    """
    Test makeMNI at 1mm resolution.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makeMNI_res1")
    data, hdr, affine = tide_io.makeMNI(1)
    assert data.shape == (182, 218, 182, 1)


def makeMNI_timepoints(debug=False):
    """
    Test makeMNI with multiple timepoints.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makeMNI_timepoints")
    data, hdr, affine = tide_io.makeMNI(2, timepoints=5)
    assert data.shape == (91, 109, 91, 5)


def makeMNI_invalid_res(debug=False):
    """
    Test makeMNI raises ValueError for invalid resolution.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makeMNI_invalid_res")
    try:
        tide_io.makeMNI(3)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ==================== savemaplist tests ====================


def savemaplist_nifti(debug=False):
    """
    Test savemaplist writes NIFTI files with JSON sidecars.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("savemaplist_nifti")
    with tempfile.TemporaryDirectory() as tmpdir:
        destshape = (4, 5, 3)
        data = np.random.randn(60).astype(np.float64)
        hdr = tide_io.niftihdrfromarray(np.zeros(destshape))
        maplist = [
            (data, "lagtime", "stat", "seconds", "Lag time map"),
        ]
        bidsdict = {"Dataset": "test"}
        outname = os.path.join(tmpdir, "testoutput")
        tide_io.savemaplist(
            outname,
            maplist,
            None,
            destshape,
            hdr,
            bidsdict,
            filetype="nifti",
            savejson=True,
        )
        assert os.path.exists(os.path.join(tmpdir, "testoutput_desc-lagtime_stat.nii.gz"))
        assert os.path.exists(os.path.join(tmpdir, "testoutput_desc-lagtime_stat.json"))
        with open(os.path.join(tmpdir, "testoutput_desc-lagtime_stat.json"), "r") as f:
            jdata = json.load(f)
        assert jdata["Units"] == "seconds"
        assert jdata["Description"] == "Lag time map"


def savemaplist_text(debug=False):
    """
    Test savemaplist writes text files.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("savemaplist_text")
    with tempfile.TemporaryDirectory() as tmpdir:
        destshape = 10
        data = np.arange(10, dtype=np.float64)
        hdr = None  # not used for text
        maplist = [
            (data, "values", "stat", None, None),
        ]
        bidsdict = {}
        outname = os.path.join(tmpdir, "testtext")
        tide_io.savemaplist(
            outname,
            maplist,
            None,
            destshape,
            hdr,
            bidsdict,
            filetype="text",
            savejson=False,
        )
        assert os.path.exists(os.path.join(tmpdir, "testtext_values.txt"))


# ==================== writedicttojson / readdictfromjson tests ====================


def writedicttojson_basic(debug=False):
    """
    Test writedicttojson writes valid JSON.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writedicttojson_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "test.json")
        d = {"key1": "value1", "key2": 42, "key3": 3.14}
        tide_io.writedicttojson(d, filepath)
        assert os.path.exists(filepath)
        with open(filepath, "r") as f:
            result = json.load(f)
        assert result["key1"] == "value1"
        assert result["key2"] == 42
        assert abs(result["key3"] - 3.14) < 1e-10


def writedicttojson_numpy_types(debug=False):
    """
    Test writedicttojson handles numpy types.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writedicttojson_numpy_types")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "test.json")
        d = {
            "int_val": np.int32(42),
            "float_val": np.float64(3.14),
            "arr_val": np.array([1, 2, 3]),
        }
        tide_io.writedicttojson(d, filepath)
        with open(filepath, "r") as f:
            result = json.load(f)
        assert result["int_val"] == 42
        assert isinstance(result["int_val"], int)
        assert abs(result["float_val"] - 3.14) < 1e-10
        assert result["arr_val"] == [1, 2, 3]


def readdictfromjson_basic(debug=False):
    """
    Test readdictfromjson reads valid JSON.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readdictfromjson_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "test.json")
        d = {"a": 1, "b": "hello"}
        with open(filepath, "w") as f:
            json.dump(d, f)
        result = tide_io.readdictfromjson(filepath)
        assert result["a"] == 1
        assert result["b"] == "hello"


def readdictfromjson_no_extension(debug=False):
    """
    Test readdictfromjson with filename without .json extension.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readdictfromjson_no_extension")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "test.json")
        d = {"x": 99}
        with open(filepath, "w") as f:
            json.dump(d, f)
        result = tide_io.readdictfromjson(os.path.join(tmpdir, "test"))
        assert result["x"] == 99


def readdictfromjson_missing(debug=False):
    """
    Test readdictfromjson returns empty dict for missing file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readdictfromjson_missing")
    result = tide_io.readdictfromjson("/nonexistent/path/file.json")
    assert result == {}


# ==================== readbidssidecar tests ====================


def readbidssidecar_basic(debug=False):
    """
    Test readbidssidecar reads JSON sidecar.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidssidecar_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        # readbidssidecar uses os.path.splitext, so for "test.nii.gz" it strips ".gz"
        # and looks for "test.nii.json"
        jsonpath = os.path.join(tmpdir, "test.nii.json")
        d = {"RepetitionTime": 2.0, "TaskName": "rest"}
        with open(jsonpath, "w") as f:
            json.dump(d, f)
        result = tide_io.readbidssidecar(os.path.join(tmpdir, "test.nii.gz"))
        assert result["RepetitionTime"] == 2.0
        assert result["TaskName"] == "rest"


def readbidssidecar_missing(debug=False):
    """
    Test readbidssidecar returns empty dict when file missing.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidssidecar_missing")
    result = tide_io.readbidssidecar("/nonexistent/test.nii.gz")
    assert result == {}


# ==================== readlabelledtsv tests ====================


def readlabelledtsv_basic(debug=False):
    """
    Test readlabelledtsv reads labeled TSV file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readlabelledtsv_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "confounds.tsv")
        import pandas as pd

        df = pd.DataFrame(
            {
                "trans_x": [1.0, 2.0, 3.0],
                "trans_y": [4.0, 5.0, 6.0],
                "rot_z": [0.1, 0.2, 0.3],
            }
        )
        df.to_csv(filepath, sep="\t", index=False)
        result = tide_io.readlabelledtsv(os.path.join(tmpdir, "confounds"))
        assert "trans_x" in result
        assert "trans_y" in result
        assert "rot_z" in result
        np.testing.assert_array_almost_equal(result["trans_x"], [1.0, 2.0, 3.0])


def readlabelledtsv_nan_handling(debug=False):
    """
    Test readlabelledtsv replaces NaN with 0.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readlabelledtsv_nan_handling")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "data.tsv")
        import pandas as pd

        df = pd.DataFrame({"col1": [1.0, np.nan, 3.0]})
        df.to_csv(filepath, sep="\t", index=False)
        result = tide_io.readlabelledtsv(os.path.join(tmpdir, "data"))
        assert result["col1"][1] == 0.0


# ==================== readcsv tests ====================


def readcsv_with_header(debug=False):
    """
    Test readcsv with header line.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readcsv_with_header")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "data.csv")
        import pandas as pd

        df = pd.DataFrame({"signal": [1.0, 2.0, 3.0], "noise": [0.1, 0.2, 0.3]})
        df.to_csv(filepath, index=False)
        result = tide_io.readcsv(os.path.join(tmpdir, "data"))
        assert "signal" in result
        assert "noise" in result
        np.testing.assert_array_almost_equal(result["signal"], [1.0, 2.0, 3.0])


def readcsv_without_header(debug=False):
    """
    Test readcsv without header line (numeric first row).

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readcsv_without_header")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "data.csv")
        data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        np.savetxt(filepath, data, delimiter=",")
        result = tide_io.readcsv(os.path.join(tmpdir, "data"))
        assert "col_00" in result
        assert "col_01" in result


# ==================== readconfounds tests ====================


def readconfounds_basic(debug=False):
    """
    Test readconfounds reads and returns dict of arrays.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readconfounds_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "confounds.tsv")
        import pandas as pd

        df = pd.DataFrame({"csf": [0.1, 0.2, 0.3], "wm": [0.4, 0.5, 0.6]})
        df.to_csv(filepath, sep="\t", index=False)
        # Need a json file to make it a bidscontinuous file, or it will be plaintsv
        result = tide_io.readconfounds(filepath)
        assert len(result) == 2


# ==================== sliceinfo tests ====================


def sliceinfo_sequential(debug=False):
    """
    Test sliceinfo with sequential slice times.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("sliceinfo_sequential")
    slicetimes = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    tr = 0.5
    numsteps, stepsize, offsets = tide_io.sliceinfo(slicetimes, tr)
    assert numsteps == 5
    assert abs(stepsize - 0.1) < 1e-10


def sliceinfo_interleaved(debug=False):
    """
    Test sliceinfo with interleaved slice times.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("sliceinfo_interleaved")
    slicetimes = np.array([0.0, 0.2, 0.4, 0.1, 0.3])
    tr = 0.5
    numsteps, stepsize, offsets = tide_io.sliceinfo(slicetimes, tr)
    assert numsteps > 0


# ==================== getslicetimesfromfile tests ====================


def getslicetimesfromfile_json(debug=False):
    """
    Test getslicetimesfromfile with JSON file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("getslicetimesfromfile_json")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "slicetimes.json")
        d = {"SliceTiming": [0.0, 0.1, 0.2, 0.3]}
        with open(filepath, "w") as f:
            json.dump(d, f)
        times, normalized, isbids = tide_io.getslicetimesfromfile(filepath)
        assert len(times) == 4
        assert abs(times[0] - 0.0) < 1e-10
        assert abs(times[2] - 0.2) < 1e-10
        assert not normalized
        assert isbids


def getsliceoffsets_converts_to_seconds(debug=False):
    """
    Slice times must come back in seconds whatever form the file gives them in (audit M6).

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("getsliceoffsets_converts_to_seconds")
    with tempfile.TemporaryDirectory() as tmpdir:
        thetext = os.path.join(tmpdir, "slicetimes.txt")
        np.savetxt(thetext, [0.0, 0.5, 0.25, 0.75])
        thejson = os.path.join(tmpdir, "slicetimes.json")
        with open(thejson, "w") as f:
            json.dump({"SliceTiming": [0.0, 1.0, 0.5, 1.5]}, f)
        theexpected = np.array([0.0, 1.0, 0.5, 1.5])
        np.testing.assert_allclose(tide_io.getsliceoffsets(thetext, 2.0), theexpected)
        np.testing.assert_allclose(tide_io.getsliceoffsets(thejson, 2.0), theexpected)
        # a sidecar is always in seconds, even when told so
        np.testing.assert_allclose(
            tide_io.getsliceoffsets(thejson, 2.0, inseconds=True), theexpected
        )
        np.savetxt(thetext, theexpected)
        np.testing.assert_allclose(
            tide_io.getsliceoffsets(thetext, 2.0, inseconds=True), theexpected
        )
        # seconds read as fractions of a TR land past the end of the TR
        with pytest.raises(ValueError, match="--slicetimesareinseconds"):
            tide_io.getsliceoffsets(thetext, 2.0)


def sliceoffsetmap_follows_the_slice_axis(debug=False):
    """
    The per-slice times must be laid along the slice axis the header records (audit M6).

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("sliceoffsetmap_follows_the_slice_axis")
    theheader = nib.Nifti1Header()
    assert tide_io.getsliceaxis(theheader) == 2
    theheader.set_dim_info(slice=0)
    assert tide_io.getsliceaxis(theheader) == 0
    assert tide_io.getsliceaxis(object()) == 2

    themap = tide_io.makesliceoffsetmap(np.array([0.0, 0.5, 1.0]), (2, 3, 4), sliceaxis=1)
    assert themap.shape == (2, 3, 4)
    np.testing.assert_array_equal(themap[1, :, 2], [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(np.ptp(themap, axis=(0, 2)), 0.0)
    with pytest.raises(ValueError, match="gives 3 slice times, but the data has 4 slices"):
        tide_io.makesliceoffsetmap(np.array([0.0, 0.5, 1.0]), (2, 3, 4))

    for theending in ("maxtime", "maxtimerefined"):
        assert tide_io.sliceoffsetmapname(
            os.path.join("out", f"sub-01_desc-{theending}_map.nii.gz")
        ) == os.path.join("out", "sub-01_desc-sliceoffset_map.nii.gz")
    # a delay map named some other way gets the map that would sit beside it
    assert tide_io.sliceoffsetmapname(os.path.join("out", "mydelays.nii.gz")) == os.path.join(
        "out", "mydelays_desc-sliceoffset_map.nii.gz"
    )


def getslicetimesfromfile_text(debug=False):
    """
    Test getslicetimesfromfile with text file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("getslicetimesfromfile_text")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "slicetimes.txt")
        np.savetxt(filepath, [0.0, 0.1, 0.2, 0.3])
        times, normalized, isbids = tide_io.getslicetimesfromfile(filepath)
        assert len(times) == 4
        assert normalized
        assert not isbids


# ==================== writedict / readdict tests ====================


def writedict_readdict_roundtrip(debug=False):
    """
    Test writedict and readdict roundtrip.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writedict_readdict_roundtrip")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "testdict.txt")
        d = {"name": "test", "value": "42", "param": "3.14"}
        tide_io.writedict(d, filepath)
        result = tide_io.readdict(filepath)
        assert result["name"] == "test"
        assert result["value"] == "42"
        assert result["param"] == "3.14"


def writedict_machinereadable(debug=False):
    """
    Test writedict with machinereadable format.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writedict_machinereadable")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "testdict.txt")
        d = {"key1": "val1"}
        tide_io.writedict(d, filepath, machinereadable=True)
        with open(filepath, "r") as f:
            content = f.read()
        assert "{" in content
        assert "}" in content
        assert '"key1"' in content


def readdict_missing(debug=False):
    """
    Test readdict returns empty dict for missing file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readdict_missing")
    result = tide_io.readdict("/nonexistent/file.txt")
    assert result == {}


# ==================== writevec / readvec tests ====================


def writevec_readvec_roundtrip(debug=False):
    """
    Test writevec and readvec roundtrip.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writevec_readvec_roundtrip")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "vec.txt")
        data = np.array([1.0, 2.5, 3.7, 4.1, 5.9])
        tide_io.writevec(data, filepath)
        result = tide_io.readvec(filepath)
        np.testing.assert_array_almost_equal(result, data, decimal=5)


def writevec_lineendings(debug=False):
    """
    Test writevec with different line endings.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writevec_lineendings")
    with tempfile.TemporaryDirectory() as tmpdir:
        for le in ["mac", "win", "linux"]:
            filepath = os.path.join(tmpdir, f"vec_{le}.txt")
            data = np.array([1.0, 2.0, 3.0])
            tide_io.writevec(data, filepath, lineend=le)
            assert os.path.exists(filepath)


# ==================== writenpvecs tests ====================


def writenpvecs_2d(debug=False):
    """
    Test writenpvecs with 2D array.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writenpvecs_2d")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "vecs.txt")
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        tide_io.writenpvecs(data, filepath)
        result = tide_io.readvecs(filepath)
        np.testing.assert_array_almost_equal(result, data, decimal=5)


def writenpvecs_1d(debug=False):
    """
    Test writenpvecs with 1D array.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writenpvecs_1d")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "vec1d.txt")
        data = np.array([1.0, 2.0, 3.0, 4.0])
        tide_io.writenpvecs(data, filepath)
        assert os.path.exists(filepath)


def writenpvecs_csv_headers(debug=False):
    """
    Test writenpvecs with CSV format and headers.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writenpvecs_csv_headers")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "vecs.csv")
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        tide_io.writenpvecs(data, filepath, ascsv=True, headers=["A", "B"])
        with open(filepath, "r") as f:
            first_line = f.readline().strip()
        assert "A" in first_line
        assert "B" in first_line


def writenpvecs_altmethod_false(debug=False):
    """
    Test writenpvecs with altmethod=False.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writenpvecs_altmethod_false")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "vecs_alt.txt")
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        tide_io.writenpvecs(data, filepath, altmethod=False)
        assert os.path.exists(filepath)


# ==================== readvecs tests ====================


def readvecs_basic(debug=False):
    """
    Test readvecs reads multi-column text file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readvecs_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "data.txt")
        data = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        np.savetxt(filepath, data)
        result = tide_io.readvecs(filepath)
        assert result.shape == (2, 3)
        np.testing.assert_array_almost_equal(result[0], [1.0, 2.0, 3.0])
        np.testing.assert_array_almost_equal(result[1], [4.0, 5.0, 6.0])


def readvecs_colspec(debug=False):
    """
    Test readvecs with column specification.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readvecs_colspec")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "data.txt")
        data = np.array([[1.0, 4.0, 7.0], [2.0, 5.0, 8.0], [3.0, 6.0, 9.0]])
        np.savetxt(filepath, data)
        result = tide_io.readvecs(filepath, colspec="1")
        assert result.shape == (1, 3)
        np.testing.assert_array_almost_equal(result[0], [4.0, 5.0, 6.0])


def readvecs_with_header(debug=False):
    """
    Test readvecs auto-detects header line.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readvecs_with_header")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "data.txt")
        with open(filepath, "w") as f:
            f.write("col1 col2\n")
            f.write("1.0 2.0\n")
            f.write("3.0 4.0\n")
        result = tide_io.readvecs(filepath)
        assert result.shape == (2, 2)
        np.testing.assert_array_almost_equal(result[0], [1.0, 3.0])


# ==================== readtc tests ====================


def readtc_text_singlecol(debug=False):
    """
    Test readtc reads single-column text file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readtc_text_singlecol")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "tc.txt")
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        # Write as a single row (space-separated) so readvecs returns (1, N) and
        # transpose gives (N, 1), which is 2D. Use colnum=0 to select the column.
        np.savetxt(filepath, data)
        tc, freq, start = tide_io.readtc(filepath, colnum=0)
        np.testing.assert_array_almost_equal(tc, data)
        assert freq is None
        assert start is None


def readtc_text_multicol(debug=False):
    """
    Test readtc reads specific column from multi-column file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readtc_text_multicol")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "tc.txt")
        data = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        np.savetxt(filepath, data)
        tc, freq, start = tide_io.readtc(filepath, colnum=1)
        np.testing.assert_array_almost_equal(tc, [10.0, 20.0, 30.0])


# ==================== readlabels tests ====================


def readlabels_basic(debug=False):
    """
    Test readlabels reads lines from file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readlabels_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "labels.txt")
        with open(filepath, "w") as f:
            f.write("label1\n")
            f.write("label2\n")
            f.write("label3\n")
        result = tide_io.readlabels(filepath)
        assert result == ["label1", "label2", "label3"]


# ==================== readcolfromtextfile tests ====================


def readcolfromtextfile_basic(debug=False):
    """
    Test readcolfromtextfile reads a single column.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readcolfromtextfile_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "data.txt")
        data = np.array([10.0, 20.0, 30.0])
        np.savetxt(filepath, data.reshape(-1, 1))
        result = tide_io.readcolfromtextfile(filepath)
        np.testing.assert_array_almost_equal(result, data)


# ==================== unique tests ====================


def unique_basic(debug=False):
    """
    Test unique removes duplicates preserving order.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("unique_basic")
    result = tide_io.unique([3, 1, 2, 1, 3, 4])
    assert result == [3, 1, 2, 4]


def unique_no_duplicates(debug=False):
    """
    Test unique with no duplicates.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("unique_no_duplicates")
    result = tide_io.unique([1, 2, 3])
    assert result == [1, 2, 3]


def unique_empty(debug=False):
    """
    Test unique with empty list.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("unique_empty")
    result = tide_io.unique([])
    assert result == []


# ==================== makecolname tests ====================


def makecolname_basic(debug=False):
    """
    Test makecolname generates correct names.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("makecolname_basic")
    assert tide_io.makecolname(0, 0) == "col_00"
    assert tide_io.makecolname(5, 10) == "col_15"
    assert tide_io.makecolname(1, 2) == "col_03"
    assert tide_io.makecolname(99, 1) == "col_100"


# ==================== processnamespec tests ====================


def processnamespec_with_colspec(debug=False):
    """
    Test processnamespec with column specification.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("processnamespec_with_colspec")
    name, vals = tide_io.processnamespec("data.txt:1,3,5", "mask", "regions")
    assert name == "data.txt"
    assert vals == [1, 3, 5]


def processnamespec_without_colspec(debug=False):
    """
    Test processnamespec without column specification.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("processnamespec_without_colspec")
    name, vals = tide_io.processnamespec("data.txt", "mask", "regions")
    assert name == "data.txt"
    assert vals is None


# ==================== readoptionsfile tests ====================


def readoptionsfile_json(debug=False):
    """
    Test readoptionsfile reads JSON options file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_json")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "opts.json")
        d = {"filtertype": "lfo", "lowerpass": 0.01, "upperpass": 0.15}
        with open(filepath, "w") as f:
            json.dump(d, f)
        result = tide_io.readoptionsfile(os.path.join(tmpdir, "opts"))
        assert result["filtertype"] == "lfo"
        assert result["lowerpass"] == 0.01


def readoptionsfile_txt(debug=False):
    """
    Test readoptionsfile reads TXT options file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_txt")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "opts.txt")
        d = {"filtertype": "lfo", "lowerpass": "0.01"}
        tide_io.writedict(d, filepath)
        result = tide_io.readoptionsfile(os.path.join(tmpdir, "opts"))
        assert result["filtertype"] == "lfo"


def readoptionsfile_backwards_compat(debug=False):
    """
    Test readoptionsfile fills default filter limits for old files.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_backwards_compat")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "opts.json")
        d = {"filtertype": "lfo"}  # no lowerpass key
        with open(filepath, "w") as f:
            json.dump(d, f)
        result = tide_io.readoptionsfile(os.path.join(tmpdir, "opts"))
        assert result["lowerstop"] == 0.009
        assert result["lowerpass"] == 0.010
        assert result["upperpass"] == 0.15
        assert result["upperstop"] == 0.20


def readoptionsfile_missing(debug=False):
    """
    Test readoptionsfile raises FileNotFoundError.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_missing")
    try:
        tide_io.readoptionsfile("/nonexistent/opts")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


# ==================== readbidstsv tests ====================


def readbidstsv_basic(debug=False):
    """
    Test readbidstsv reads BIDS TSV with JSON sidecar.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test_physio")
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        tide_io.writebidstsv(
            root, data, samplerate=10.0, starttime=0.5, columns=["sig1", "sig2"], compressed=True
        )
        sr, st, cols, rd, comp, colsrc, extra = tide_io.readbidstsv(root + ".json")
        assert sr == 10.0
        assert st == 0.5
        assert "sig1" in cols
        assert "sig2" in cols
        assert rd.shape == (2, 3)
        assert comp


def readbidstsv_neednotexist(debug=False):
    """
    Test readbidstsv with neednotexist=True for missing file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_neednotexist")
    result = tide_io.readbidstsv("/nonexistent/file.json", neednotexist=True)
    assert result[0] is None
    assert result[3] is None


def readbidstsv_colspec(debug=False):
    """
    Test readbidstsv with column specification.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_colspec")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test_physio")
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        tide_io.writebidstsv(
            root, data, samplerate=10.0, columns=["a", "b", "c"], compressed=False
        )
        sr, st, cols, rd, comp, colsrc, extra = tide_io.readbidstsv(
            root + ".json", colspec="b", warn=False
        )
        assert cols == ["b"]
        assert rd.shape == (1, 3)
        np.testing.assert_array_almost_equal(rd[0], [4.0, 5.0, 6.0])


# ==================== readcolfrombidstsv tests ====================


def readcolfrombidstsv_by_name(debug=False):
    """
    Test readcolfrombidstsv by column name.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readcolfrombidstsv_by_name")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test_physio")
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        tide_io.writebidstsv(
            root, data, samplerate=10.0, columns=["sig1", "sig2"], compressed=True
        )
        sr, st, col_data = tide_io.readcolfrombidstsv(root + ".json", columnname="sig2")
        assert sr == 10.0
        np.testing.assert_array_almost_equal(col_data, [4.0, 5.0, 6.0])


def readcolfrombidstsv_by_number(debug=False):
    """
    Test readcolfrombidstsv by column number.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readcolfrombidstsv_by_number")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test_physio")
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        tide_io.writebidstsv(
            root, data, samplerate=10.0, columns=["sig1", "sig2"], compressed=True
        )
        sr, st, col_data = tide_io.readcolfrombidstsv(root + ".json", columnnum=1)
        np.testing.assert_array_almost_equal(col_data, [4.0, 5.0, 6.0])


# ==================== writebidstsv tests (extra coverage) ====================


def writebidstsv_1d_data(debug=False):
    """
    Test writebidstsv reshapes 1D data to 2D.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writebidstsv_1d_data")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([1.0, 2.0, 3.0, 4.0])
        tide_io.writebidstsv(root, data, samplerate=10.0, columns=["signal"])
        sr, st, cols, rd, comp, colsrc, extra = tide_io.readbidstsv(root + ".json")
        assert rd.shape == (1, 4)
        np.testing.assert_array_almost_equal(rd[0], data)


def writebidstsv_uncompressed(debug=False):
    """
    Test writebidstsv with uncompressed output.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writebidstsv_uncompressed")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        tide_io.writebidstsv(root, data, samplerate=5.0, compressed=False)
        assert os.path.exists(root + ".tsv")
        assert os.path.exists(root + ".json")


def writebidstsv_extraheaderinfo(debug=False):
    """
    Test writebidstsv with extra header info.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writebidstsv_extraheaderinfo")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0]])
        extra = {"TaskName": "rest", "Units": "mmHg"}
        tide_io.writebidstsv(root, data, samplerate=10.0, extraheaderinfo=extra)
        with open(root + ".json", "r") as f:
            d = json.load(f)
        assert d["TaskName"] == "rest"
        assert d["Units"] == "mmHg"


def writebidstsv_omitjson(debug=False):
    """
    Test writebidstsv with omitjson=True.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writebidstsv_omitjson")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, omitjson=True)
        assert os.path.exists(root + ".tsv.gz")
        assert not os.path.exists(root + ".json")


# ==================== savetonifti dtype tests ====================


def savetonifti_various_dtypes(debug=False):
    """
    Test savetonifti with various numpy dtypes.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("savetonifti_various_dtypes")
    with tempfile.TemporaryDirectory() as tmpdir:
        base_data = np.random.RandomState(42).randn(4, 5, 3).astype(np.float64)
        hdr = tide_io.niftihdrfromarray(base_data)
        dtypes = [
            np.uint8,
            np.int16,
            np.int32,
            np.float32,
            np.float64,
            np.int8,
            np.uint16,
            np.uint32,
            np.int64,
            np.uint64,
        ]
        for dtype in dtypes:
            outpath = os.path.join(tmpdir, f"test_{dtype.__name__}")
            typed_data = base_data.astype(dtype)
            tide_io.savetonifti(typed_data, copy.deepcopy(hdr), outpath)
            _, read_data, _, _, _ = tide_io.readfromnifti(outpath)
            assert read_data is not None


# ==================== readfromnifti headeronly test ====================


def readfromnifti_headeronly(debug=False):
    """
    Test readfromnifti with headeronly=True.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readfromnifti_headeronly")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath, _, _ = _make_3d_nifti(tmpdir)
        _, data, hdr, dims, sizes = tide_io.readfromnifti(filepath, headeronly=True)
        assert data is None
        assert hdr is not None


def readfromnifti_no_extension(debug=False):
    """
    Test readfromnifti finds file without extension.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readfromnifti_no_extension")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath, orig_data, _ = _make_3d_nifti(tmpdir, name="noext")
        # Remove the .nii.gz from the path
        noext_path = os.path.join(tmpdir, "noext")
        _, data, _, _, _ = tide_io.readfromnifti(noext_path)
        np.testing.assert_array_almost_equal(data, orig_data)


def readfromnifti_missing(debug=False):
    """
    Test readfromnifti raises FileNotFoundError for missing file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readfromnifti_missing")
    try:
        tide_io.readfromnifti("/nonexistent/file")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


# ==================== colspectolist additional tests ====================


def colspectolist_simple_range(debug=False):
    """
    Test colspectolist with simple range.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("colspectolist_simple_range")
    result = tide_io.colspectolist("1-5")
    assert result == [1, 2, 3, 4, 5]


def colspectolist_single(debug=False):
    """
    Test colspectolist with single value.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("colspectolist_single")
    result = tide_io.colspectolist("7")
    assert result == [7]


def colspectolist_macro(debug=False):
    """
    Test colspectolist with SSEG_CSF macro.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("colspectolist_macro")
    result = tide_io.colspectolist("SSEG_CSF")
    assert 4 in result
    assert 5 in result
    assert 14 in result
    assert 15 in result
    assert 24 in result
    assert 43 in result
    assert 44 in result


def colspectolist_none(debug=False):
    """
    Test colspectolist returns None for None input.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("colspectolist_none")
    result = tide_io.colspectolist(None)
    assert result is None


# ==================== parsefilespec additional tests ====================


def parsefilespec_no_colspec(debug=False):
    """
    Test parsefilespec without column spec.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("parsefilespec_no_colspec")
    name, spec = tide_io.parsefilespec("myfile.txt")
    assert name == "myfile.txt"
    assert spec is None


def parsefilespec_with_colspec(debug=False):
    """
    Test parsefilespec with column spec.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("parsefilespec_with_colspec")
    name, spec = tide_io.parsefilespec("data.nii.gz:1,3,5-8")
    assert name == "data.nii.gz"
    assert spec == "1,3,5-8"


# ==================== test_io2 main function ====================


def test_io2(debug=False):
    # parseniftidims
    """
    Verify io2.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("Running parseniftidims tests")
    parseniftidims_basic(debug=debug)
    parseniftidims_3d(debug=debug)

    # parseniftisizes
    if debug:
        print("Running parseniftisizes tests")
    parseniftisizes_basic(debug=debug)

    # niftifromarray
    if debug:
        print("Running niftifromarray tests")
    niftifromarray_basic(debug=debug)
    niftifromarray_4d(debug=debug)

    # niftihdrfromarray
    if debug:
        print("Running niftihdrfromarray tests")
    niftihdrfromarray_basic(debug=debug)

    # niftisplitext
    if debug:
        print("Running niftisplitext tests")
    niftisplitext_niigz(debug=debug)
    niftisplitext_nii(debug=debug)
    niftisplitext_path(debug=debug)

    # checkifcifti
    if debug:
        print("Running checkifcifti tests")
    checkifcifti_nifti(debug=debug)

    # checkspaceresmatch
    if debug:
        print("Running checkspaceresmatch tests")
    checkspaceresmatch_same(debug=debug)
    checkspaceresmatch_different(debug=debug)
    checkspaceresmatch_within_tolerance(debug=debug)

    # checkspacedimmatch
    if debug:
        print("Running checkspacedimmatch tests")
    checkspacedimmatch_same(debug=debug)
    checkspacedimmatch_different(debug=debug)

    # checktimematch with skip
    if debug:
        print("Running checktimematch tests")
    checktimematch_with_skip(debug=debug)

    # checkdatamatch
    if debug:
        print("Running checkdatamatch tests")
    checkdatamatch_identical(debug=debug)
    checkdatamatch_different(debug=debug)
    checkdatamatch_close(debug=debug)

    # checkniftifilematch
    if debug:
        print("Running checkniftifilematch tests")
    checkniftifilematch_same(debug=debug)
    checkniftifilematch_different(debug=debug)

    # makedestarray
    if debug:
        print("Running makedestarray tests")
    makedestarray_nifti_3d(debug=debug)
    makedestarray_nifti_4d(debug=debug)
    makedestarray_text_1d(debug=debug)
    makedestarray_text_2d(debug=debug)
    makedestarray_cifti(debug=debug)

    # populatemap
    if debug:
        print("Running populatemap tests")
    populatemap_1d_validvoxels(debug=debug)
    populatemap_1d_no_validvoxels(debug=debug)
    populatemap_2d_validvoxels(debug=debug)

    # makeMNI
    if debug:
        print("Running makeMNI tests")
    makeMNI_res2(debug=debug)
    makeMNI_res1(debug=debug)
    makeMNI_timepoints(debug=debug)
    makeMNI_invalid_res(debug=debug)

    # savemaplist
    if debug:
        print("Running savemaplist tests")
    savemaplist_nifti(debug=debug)
    savemaplist_text(debug=debug)

    # writedicttojson / readdictfromjson
    if debug:
        print("Running JSON dict tests")
    writedicttojson_basic(debug=debug)
    writedicttojson_numpy_types(debug=debug)
    readdictfromjson_basic(debug=debug)
    readdictfromjson_no_extension(debug=debug)
    readdictfromjson_missing(debug=debug)

    # readbidssidecar
    if debug:
        print("Running readbidssidecar tests")
    readbidssidecar_basic(debug=debug)
    readbidssidecar_missing(debug=debug)

    # readlabelledtsv
    if debug:
        print("Running readlabelledtsv tests")
    readlabelledtsv_basic(debug=debug)
    readlabelledtsv_nan_handling(debug=debug)

    # readcsv
    if debug:
        print("Running readcsv tests")
    readcsv_with_header(debug=debug)
    readcsv_without_header(debug=debug)

    # readconfounds
    if debug:
        print("Running readconfounds tests")
    readconfounds_basic(debug=debug)

    # sliceinfo
    if debug:
        print("Running sliceinfo tests")
    sliceinfo_sequential(debug=debug)
    sliceinfo_interleaved(debug=debug)

    # getslicetimesfromfile
    if debug:
        print("Running getslicetimesfromfile tests")
    getslicetimesfromfile_json(debug=debug)
    getsliceoffsets_converts_to_seconds(debug=debug)
    sliceoffsetmap_follows_the_slice_axis(debug=debug)
    getslicetimesfromfile_text(debug=debug)

    # writedict / readdict
    if debug:
        print("Running writedict/readdict tests")
    writedict_readdict_roundtrip(debug=debug)
    writedict_machinereadable(debug=debug)
    readdict_missing(debug=debug)

    # writevec / readvec
    if debug:
        print("Running writevec/readvec tests")
    writevec_readvec_roundtrip(debug=debug)
    writevec_lineendings(debug=debug)

    # writenpvecs
    if debug:
        print("Running writenpvecs tests")
    writenpvecs_2d(debug=debug)
    writenpvecs_1d(debug=debug)
    writenpvecs_csv_headers(debug=debug)
    writenpvecs_altmethod_false(debug=debug)

    # readvecs
    if debug:
        print("Running readvecs tests")
    readvecs_basic(debug=debug)
    readvecs_colspec(debug=debug)
    readvecs_with_header(debug=debug)

    # readtc
    if debug:
        print("Running readtc tests")
    readtc_text_singlecol(debug=debug)
    readtc_text_multicol(debug=debug)

    # readlabels
    if debug:
        print("Running readlabels tests")
    readlabels_basic(debug=debug)

    # readcolfromtextfile
    if debug:
        print("Running readcolfromtextfile tests")
    readcolfromtextfile_basic(debug=debug)

    # unique
    if debug:
        print("Running unique tests")
    unique_basic(debug=debug)
    unique_no_duplicates(debug=debug)
    unique_empty(debug=debug)

    # makecolname
    if debug:
        print("Running makecolname tests")
    makecolname_basic(debug=debug)

    # processnamespec
    if debug:
        print("Running processnamespec tests")
    processnamespec_with_colspec(debug=debug)
    processnamespec_without_colspec(debug=debug)

    # readoptionsfile
    if debug:
        print("Running readoptionsfile tests")
    readoptionsfile_json(debug=debug)
    readoptionsfile_txt(debug=debug)
    readoptionsfile_backwards_compat(debug=debug)
    readoptionsfile_missing(debug=debug)

    # readbidstsv
    if debug:
        print("Running readbidstsv tests")
    readbidstsv_basic(debug=debug)
    readbidstsv_neednotexist(debug=debug)
    readbidstsv_colspec(debug=debug)

    # readcolfrombidstsv
    if debug:
        print("Running readcolfrombidstsv tests")
    readcolfrombidstsv_by_name(debug=debug)
    readcolfrombidstsv_by_number(debug=debug)

    # writebidstsv extra
    if debug:
        print("Running writebidstsv extra tests")
    writebidstsv_1d_data(debug=debug)
    writebidstsv_uncompressed(debug=debug)
    writebidstsv_extraheaderinfo(debug=debug)
    writebidstsv_omitjson(debug=debug)

    # savetonifti dtypes
    if debug:
        print("Running savetonifti dtype tests")
    savetonifti_various_dtypes(debug=debug)

    # readfromnifti
    if debug:
        print("Running readfromnifti tests")
    readfromnifti_headeronly(debug=debug)
    readfromnifti_no_extension(debug=debug)
    readfromnifti_missing(debug=debug)

    # colspectolist
    if debug:
        print("Running colspectolist tests")
    colspectolist_simple_range(debug=debug)
    colspectolist_single(debug=debug)
    colspectolist_macro(debug=debug)
    colspectolist_none(debug=debug)

    # parsefilespec
    if debug:
        print("Running parsefilespec tests")
    parsefilespec_no_colspec(debug=debug)
    parsefilespec_with_colspec(debug=debug)


# ==================== readmotion TSV path tests ====================


def readmotion_tsv(debug=False):
    """
    Test readmotion with TSV file (fmriprep-style confounds).

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readmotion_tsv")
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "confounds.tsv")
        df = pd.DataFrame(
            {
                "trans_x": [1.0, 2.0, 3.0],
                "trans_y": [4.0, 5.0, 6.0],
                "trans_z": [7.0, 8.0, 9.0],
                "rot_x": [0.01, 0.02, 0.03],
                "rot_y": [0.04, 0.05, 0.06],
                "rot_z": [0.07, 0.08, 0.09],
            }
        )
        df.to_csv(filepath, sep="\t", index=False)
        result = tide_io.readmotion(filepath)
        assert "xtrans" in result
        assert "yrot" in result
        assert "maxtrans" in result
        assert "minrot" in result
        np.testing.assert_array_almost_equal(result["xtrans"], [1.0, 2.0, 3.0])


def readmotion_generic(debug=False):
    """
    Test readmotion with generic 6-column text file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readmotion_generic")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "motion.txt")
        data = np.arange(18).reshape(3, 6).astype(float)
        np.savetxt(filepath, data)
        result = tide_io.readmotion(filepath)
        assert "xtrans" in result
        assert "zrot" in result
        assert "maxtrans" in result


# ==================== readoptionsfile backward compat coverage ====================


def readoptionsfile_compat_none(debug=False):
    """
    Test readoptionsfile backward compat for filtertype None.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_compat_none")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "opts.json")
        with open(filepath, "w") as f:
            json.dump({"filtertype": "None"}, f)
        result = tide_io.readoptionsfile(os.path.join(tmpdir, "opts"))
        assert result["lowerpass"] == 0.0
        assert result["upperpass"] == -1.0


def readoptionsfile_compat_vlf(debug=False):
    """
    Test readoptionsfile backward compat for filtertype vlf.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_compat_vlf")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "opts.json")
        with open(filepath, "w") as f:
            json.dump({"filtertype": "vlf"}, f)
        result = tide_io.readoptionsfile(os.path.join(tmpdir, "opts"))
        assert result["upperpass"] == 0.009
        assert result["upperstop"] == 0.010


def readoptionsfile_compat_resp(debug=False):
    """
    Test readoptionsfile backward compat for filtertype resp.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_compat_resp")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "opts.json")
        with open(filepath, "w") as f:
            json.dump({"filtertype": "resp"}, f)
        result = tide_io.readoptionsfile(os.path.join(tmpdir, "opts"))
        assert result["lowerpass"] == 0.20
        assert result["upperpass"] == 0.4


def readoptionsfile_compat_card(debug=False):
    """
    Test readoptionsfile backward compat for filtertype card.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_compat_card")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "opts.json")
        with open(filepath, "w") as f:
            json.dump({"filtertype": "card"}, f)
        result = tide_io.readoptionsfile(os.path.join(tmpdir, "opts"))
        assert result["lowerpass"] == 0.5
        assert result["upperpass"] == 2.5


def readoptionsfile_compat_arb(debug=False):
    """
    Test readoptionsfile backward compat for filtertype arb.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_compat_arb")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "opts.json")
        d = {
            "filtertype": "arb",
            "arb_lowerstop": 0.05,
            "arb_lower": 0.1,
            "arb_upper": 0.3,
            "arb_upperstop": 0.4,
        }
        with open(filepath, "w") as f:
            json.dump(d, f)
        result = tide_io.readoptionsfile(os.path.join(tmpdir, "opts"))
        assert result["lowerpass"] == 0.1
        assert result["upperpass"] == 0.3


def readoptionsfile_compat_unknown(debug=False):
    """
    Test readoptionsfile backward compat for unknown filtertype.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readoptionsfile_compat_unknown")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "opts.json")
        with open(filepath, "w") as f:
            json.dump({"filtertype": "unknown_type"}, f)
        result = tide_io.readoptionsfile(os.path.join(tmpdir, "opts"))
        assert result["lowerpass"] == 0.0
        assert result["upperpass"] == -1.0


# ==================== readbidstsv missing fields tests ====================


def readbidstsv_no_samplerate(debug=False):
    """
    Test readbidstsv with JSON missing SamplingFrequency.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_no_samplerate")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        # Write a tsv.gz manually
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, columns=["a", "b"])
        # Overwrite JSON to remove SamplingFrequency
        with open(root + ".json", "r") as f:
            d = json.load(f)
        del d["SamplingFrequency"]
        with open(root + ".json", "w") as f:
            json.dump(d, f)
        sr, st, cols, rd, comp, colsrc, extra = tide_io.readbidstsv(root + ".json", warn=False)
        assert sr == 1.0  # default fallback


def readbidstsv_no_starttime(debug=False):
    """
    Test readbidstsv with JSON missing StartTime.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_no_starttime")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, starttime=5.0, columns=["a"])
        with open(root + ".json", "r") as f:
            d = json.load(f)
        del d["StartTime"]
        with open(root + ".json", "w") as f:
            json.dump(d, f)
        sr, st, cols, rd, comp, colsrc, extra = tide_io.readbidstsv(root + ".json", warn=False)
        assert st == 0.0  # default fallback


def readbidstsv_no_columns(debug=False):
    """
    Test readbidstsv with JSON missing Columns key.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_no_columns")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, columns=["a", "b"])
        with open(root + ".json", "r") as f:
            d = json.load(f)
        del d["Columns"]
        with open(root + ".json", "w") as f:
            json.dump(d, f)
        sr, st, cols, rd, comp, colsrc, extra = tide_io.readbidstsv(root + ".json", warn=False)
        assert cols is not None
        assert rd.shape[0] == 2


def readbidstsv_bad_colspec(debug=False):
    """
    Test readbidstsv with bad column specification returns None.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_bad_colspec")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, columns=["a", "b"])
        result = tide_io.readbidstsv(root + ".json", colspec="nonexistent", warn=False)
        assert result[3] is None


def readbidstsv_missing_raises(debug=False):
    """
    Test readbidstsv raises FileNotFoundError when file missing.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_missing_raises")
    try:
        tide_io.readbidstsv("/nonexistent/file.json", neednotexist=False)
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


# ==================== readcolfrombidstsv edge cases ====================


def readcolfrombidstsv_missing_file(debug=False):
    """
    Test readcolfrombidstsv with neednotexist=True for missing file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readcolfrombidstsv_missing_file")
    sr, st, data = tide_io.readcolfrombidstsv("/nonexistent/file.json", neednotexist=True)
    assert sr is None
    assert data is None


def readcolfrombidstsv_bad_colname(debug=False):
    """
    Test readcolfrombidstsv with nonexistent column name.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readcolfrombidstsv_bad_colname")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, columns=["a", "b"])
        sr, st, col_data = tide_io.readcolfrombidstsv(root + ".json", columnname="nonexistent")
        assert sr is None
        assert col_data is None


# ==================== writebidstsv append tests ====================


def writebidstsv_append(debug=False):
    """
    Test writebidstsv append mode.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writebidstsv_append")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data1 = np.array([[1.0, 2.0, 3.0]])
        tide_io.writebidstsv(root, data1, samplerate=10.0, columns=["sig1"])
        data2 = np.array([[4.0, 5.0, 6.0]])
        tide_io.writebidstsv(root, data2, samplerate=10.0, columns=["sig2"], append=True)
        sr, st, cols, rd, comp, colsrc, extra = tide_io.readbidstsv(root + ".json")
        assert "sig1" in cols
        assert "sig2" in cols
        assert rd.shape == (2, 3)


# ==================== colspectolist error cases ====================


def colspectolist_bad_range_order(debug=False):
    """
    Test colspectolist with end < start.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("colspectolist_bad_range_order")
    result = tide_io.colspectolist("5-3")
    assert result is None


def colspectolist_bad_format(debug=False):
    """
    Test colspectolist with too many hyphens.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("colspectolist_bad_format")
    result = tide_io.colspectolist("1-3-5")
    assert result is None


# ==================== parsefilespec error cases ====================


def parsefilespec_too_many_colons(debug=False):
    """
    Test parsefilespec with too many colons raises ValueError.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("parsefilespec_too_many_colons")
    try:
        tide_io.parsefilespec("file:col1:col2:col3")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ==================== readtc edge cases ====================


def readtc_json(debug=False):
    """
    Test readtc with JSON (BIDS) input file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readtc_json")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, columns=["sig1", "sig2"])
        tc, freq, start = tide_io.readtc(root + ".json", colname="sig2")
        np.testing.assert_array_almost_equal(tc, [4.0, 5.0, 6.0])
        assert freq == 10.0


def readtc_json_no_col(debug=False):
    """
    Test readtc JSON raises when no column specified.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readtc_json_no_col")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, columns=["sig1"])
        try:
            tide_io.readtc(root + ".json")
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


def readtc_json_both_cols(debug=False):
    """
    Test readtc JSON raises when both colnum and colname specified.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readtc_json_both_cols")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        data = np.array([[1.0, 2.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, columns=["sig1"])
        try:
            tide_io.readtc(root + ".json", colnum=0, colname="sig1")
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


def readtc_multicol_no_colnum(debug=False):
    """
    Test readtc with multi-column text file but no colnum raises TypeError.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readtc_multicol_no_colnum")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "data.txt")
        data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        np.savetxt(filepath, data)
        try:
            tide_io.readtc(filepath)
            assert False, "Should have raised TypeError"
        except TypeError:
            pass


# ==================== writedict line endings ====================


def writedict_line_endings(debug=False):
    """
    Test writedict with explicit line endings.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writedict_line_endings")
    with tempfile.TemporaryDirectory() as tmpdir:
        d = {"key1": "val1"}
        for le in ["mac", "win", "linux"]:
            filepath = os.path.join(tmpdir, f"dict_{le}.txt")
            tide_io.writedict(d, filepath, lineend=le)
            assert os.path.exists(filepath)


# ==================== writenpvecs line endings and header validation ====================


def writenpvecs_line_endings(debug=False):
    """
    Test writenpvecs with explicit line endings.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writenpvecs_line_endings")
    with tempfile.TemporaryDirectory() as tmpdir:
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        for le in ["mac", "win", "linux"]:
            filepath = os.path.join(tmpdir, f"vecs_{le}.txt")
            tide_io.writenpvecs(data, filepath, lineend=le)
            assert os.path.exists(filepath)


def writenpvecs_bad_header_count(debug=False):
    """
    Test writenpvecs raises ValueError when header count doesn't match.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writenpvecs_bad_header_count")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "vecs.txt")
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        try:
            tide_io.writenpvecs(data, filepath, headers=["A", "B", "C"])
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


def writenpvecs_bad_header_count_1d(debug=False):
    """
    Test writenpvecs raises ValueError when 1D data gets wrong header count.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("writenpvecs_bad_header_count_1d")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "vec.txt")
        data = np.array([1.0, 2.0, 3.0])
        try:
            tide_io.writenpvecs(data, filepath, headers=["A", "B"])
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


# ==================== dumparraytonifti tests ====================


def dumparraytonifti_basic(debug=False):
    """
    Test dumparraytonifti creates a valid NIfTI file.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("dumparraytonifti_basic")
    with tempfile.TemporaryDirectory() as tmpdir:
        data = np.random.randn(5, 5, 5).astype(np.float32)
        filepath = os.path.join(tmpdir, "dump_test")
        tide_io.dumparraytonifti(data, filepath)
        _, read_data, _, _, _ = tide_io.readfromnifti(filepath)
        assert read_data.shape == (5, 5, 5)


# ==================== niftisplit 5D test ====================


def niftisplit_along_axis4(debug=False):
    """
    Test niftisplit with 4D data along axis 3.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("niftisplit_along_axis4")
    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, "test4d.nii.gz")
        data = np.random.randn(4, 5, 3, 6).astype(np.float32)
        img = nib.Nifti1Image(data, np.eye(4))
        nib.save(img, filepath)
        outroot = os.path.join(tmpdir, "split")
        tide_io.niftisplit(filepath, outroot, axis=3)
        # Check first output file exists
        assert os.path.isfile(outroot + "0000.nii.gz")


# ==================== readbidstsv with header line in TSV ====================


def readbidstsv_with_header_line(debug=False):
    """
    Test readbidstsv handles TSV file with header line.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_with_header_line")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        # Manually create a BIDS TSV with a header line (non-compliant)
        with open(root + ".json", "w") as f:
            json.dump({"SamplingFrequency": 10.0, "StartTime": 0.0, "Columns": ["a", "b"]}, f)
        with open(root + ".tsv", "w") as f:
            f.write("a\tb\n")
            f.write("1.0\t2.0\n")
            f.write("3.0\t4.0\n")
        sr, st, cols, rd, comp, colsrc, extra = tide_io.readbidstsv(root + ".json", warn=False)
        assert sr == 10.0
        assert rd.shape[1] == 2


# ==================== readbidstsv columns from tsv ====================


def readbidstsv_columns_from_tsv(debug=False):
    """
    Test readbidstsv gets column names from TSV when JSON has none.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readbidstsv_columns_from_tsv")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, "test")
        # Write BIDS data, then strip Columns from JSON
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        tide_io.writebidstsv(root, data, samplerate=10.0, columns=["x", "y"])
        with open(root + ".json", "r") as f:
            d = json.load(f)
        del d["Columns"]
        with open(root + ".json", "w") as f:
            json.dump(d, f)
        sr, st, cols, rd, comp, colsrc, extra = tide_io.readbidstsv(root + ".json", warn=False)
        # Columns should come from the TSV auto-generated names
        assert cols is not None
        assert len(cols) == 2


# ==================== test_io3 main function ====================


def test_io3(debug=False):
    # readmotion
    """
    Verify io3.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("Running readmotion tests")
    readmotion_tsv(debug=debug)
    readmotion_generic(debug=debug)

    # readoptionsfile backward compat
    if debug:
        print("Running readoptionsfile backward compat tests")
    readoptionsfile_compat_none(debug=debug)
    readoptionsfile_compat_vlf(debug=debug)
    readoptionsfile_compat_resp(debug=debug)
    readoptionsfile_compat_card(debug=debug)
    readoptionsfile_compat_arb(debug=debug)
    readoptionsfile_compat_unknown(debug=debug)

    # readbidstsv missing fields
    if debug:
        print("Running readbidstsv missing fields tests")
    readbidstsv_no_samplerate(debug=debug)
    readbidstsv_no_starttime(debug=debug)
    readbidstsv_no_columns(debug=debug)
    readbidstsv_bad_colspec(debug=debug)
    readbidstsv_missing_raises(debug=debug)
    readbidstsv_with_header_line(debug=debug)
    readbidstsv_columns_from_tsv(debug=debug)

    # readcolfrombidstsv edge cases
    if debug:
        print("Running readcolfrombidstsv edge case tests")
    readcolfrombidstsv_missing_file(debug=debug)
    readcolfrombidstsv_bad_colname(debug=debug)

    # writebidstsv append
    if debug:
        print("Running writebidstsv append tests")
    writebidstsv_append(debug=debug)

    # colspectolist error cases
    if debug:
        print("Running colspectolist error tests")
    colspectolist_bad_range_order(debug=debug)
    colspectolist_bad_format(debug=debug)

    # parsefilespec error cases
    if debug:
        print("Running parsefilespec error tests")
    parsefilespec_too_many_colons(debug=debug)

    # readtc edge cases
    if debug:
        print("Running readtc edge case tests")
    readtc_json(debug=debug)
    readtc_json_no_col(debug=debug)
    readtc_json_both_cols(debug=debug)
    readtc_multicol_no_colnum(debug=debug)

    # writedict line endings
    if debug:
        print("Running writedict line endings tests")
    writedict_line_endings(debug=debug)

    # writenpvecs edge cases
    if debug:
        print("Running writenpvecs edge case tests")
    writenpvecs_line_endings(debug=debug)
    writenpvecs_bad_header_count(debug=debug)
    writenpvecs_bad_header_count_1d(debug=debug)

    # dumparraytonifti
    if debug:
        print("Running dumparraytonifti tests")
    dumparraytonifti_basic(debug=debug)

    # niftisplit
    if debug:
        print("Running niftisplit tests")
    niftisplit_along_axis4(debug=debug)


if __name__ == "__main__":
    test_io(debug=True, local=True, displayplots=True)
    test_io2(debug=True)
    test_io3(debug=True)
