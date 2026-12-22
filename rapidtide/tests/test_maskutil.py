#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
#   Copyright 2026-2026 Blaise Frederick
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
import sys
from unittest.mock import patch

import numpy as np
import pytest

_THISFILE = os.path.abspath(__file__)
_REPOROOT = os.path.abspath(os.path.join(os.path.dirname(_THISFILE), "..", ".."))
if _REPOROOT not in sys.path:
    sys.path.insert(0, _REPOROOT)

import rapidtide.fit as tide_fit
import rapidtide.maskutil as tide_maskutil


class DummyFilter:
    def apply(self, Fs, data):
        """
        Set up ``apply`` for the test.

        Parameters
        ----------
        Fs : object
            Value supplied as ``Fs`` by the test case.
        data : array-like
            Data passed to the test helper.

        Returns
        -------
        object
            Value returned to the caller in this test case.
        """
        return np.asarray(data) + 1.0


class DummyPCAFit:
    def __init__(self, n_components=1):
        """
        Initialize the test double for ``DummyPCAFit``.

        Parameters
        ----------
        n_components : int, optional
            Value supplied as ``n_components`` by the test case.
        """
        self.components_ = np.ones((n_components, 4))
        self.explained_variance_ratio_ = np.ones(n_components) / float(n_components)
        self.n_samples_ = 4
        self.n_features_in_ = 4

    def transform(self, x):
        """
        Set up ``transform`` for the test.

        Parameters
        ----------
        x : object
            Value supplied as ``x`` by the test case.

        Returns
        -------
        object
            Value returned to the caller in this test case.
        """
        return np.asarray(x)[:, : len(self.components_)]

    def inverse_transform(self, t):
        """
        Set up ``inverse_transform`` for the test.

        Parameters
        ----------
        t : object
            Value supplied as ``t`` by the test case.

        Returns
        -------
        object
            Value returned to the caller in this test case.
        """
        return np.tile(np.mean(np.asarray(t), axis=1, keepdims=True), (1, 4))


class DummyPCA:
    def __init__(self, n_components=0.8):
        """
        Initialize the test double for ``DummyPCA``.

        Parameters
        ----------
        n_components : float, optional
            Value supplied as ``n_components`` by the test case.
        """
        self.n_components = n_components

    def fit(self, x):
        """
        Set up ``fit`` for the test.

        Parameters
        ----------
        x : object
            Value supplied as ``x`` by the test case.

        Returns
        -------
        object
            Value returned to the caller in this test case.
        """
        if self.n_components == "mle":
            raise ValueError("forced mle failure")
        ncomp = 1 if isinstance(self.n_components, float) else int(self.n_components)
        return DummyPCAFit(n_components=max(1, ncomp))


def resampmask_and_makeepimask_tests(debug=False):
    """
    Check resampmask and makeepimask tests in the test harness.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("resampmask_and_makeepimask_tests")

    m = np.array([[0, 1], [1, 0]], dtype=np.uint16)
    out = tide_maskutil.resampmask(m, 2.0)
    assert np.array_equal(out, m)

    with patch("rapidtide.maskutil.masking.compute_epi_mask", return_value="epi_mask") as p_mask:
        ret = tide_maskutil.makeepimask("dummy_nim")
        assert ret == "epi_mask"
        p_mask.assert_called_once_with("dummy_nim")


def maketmask_tests(debug=False):
    """
    Check maketmask tests in the test harness.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("maketmask_tests")

    timeaxis = np.arange(0.0, 10.0, 1.0)
    base = np.zeros_like(timeaxis)

    with patch(
        "rapidtide.maskutil.tide_io.readvecs",
        return_value=np.array([[1, 0, 2, 0, 0, 1, 0, 0, 1, 1]]),
    ):
        out1 = tide_maskutil.maketmask("dummy.txt", timeaxis, base.copy())
    assert np.array_equal(out1, np.array([1, 0, 1, 0, 0, 1, 0, 0, 1, 1], dtype=float))

    with patch(
        "rapidtide.maskutil.tide_io.readvecs", return_value=np.array([[1.0, 5.0], [2.0, 2.0]])
    ):
        out2 = tide_maskutil.maketmask("dummy.txt", timeaxis, base.copy())
    assert np.sum(out2) > 0

    with patch("rapidtide.maskutil.tide_io.readvecs", return_value=np.array([[1, 0, 2]])):
        with pytest.raises(ValueError):
            tide_maskutil.maketmask("dummy.txt", timeaxis, base.copy())


def readamask_tests(debug=False):
    """
    Check readamask tests in the test harness.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("readamask_tests")

    with patch("rapidtide.maskutil.tide_io.readvecs", return_value=np.array([1, 0, 2, 3])):
        out = tide_maskutil.readamask("dummy.txt", nim_hdr=None, xsize=4, istext=True)
        assert out.dtype == np.uint16
        assert np.array_equal(out, np.array([1, 0, 1, 1], dtype=np.uint16))

    with patch("rapidtide.maskutil.tide_io.readvecs", return_value=np.array([1, 0, 2])):
        with pytest.raises(ValueError):
            tide_maskutil.readamask("dummy.txt", nim_hdr=None, xsize=4, istext=True)

    with (
        patch(
            "rapidtide.maskutil.tide_io.readfromnifti",
            return_value=(None, np.array([[0.2, 0.6], [0.7, 0.1]]), {"hdr": 1}, [0], [0]),
        ),
        patch("rapidtide.maskutil.tide_io.checkspacematch", return_value=True),
    ):
        out2 = tide_maskutil.readamask("mask.nii.gz", nim_hdr={"hdr": 2}, xsize=4, thresh=0.5)
        assert np.array_equal(out2, np.array([[0, 1], [1, 0]], dtype=np.uint16))

    with (
        patch(
            "rapidtide.maskutil.tide_io.readfromnifti",
            return_value=(None, np.array([[1, 2], [3, 4]]), {"hdr": 1}, [0], [0]),
        ),
        patch("rapidtide.maskutil.tide_io.checkspacematch", return_value=True),
    ):
        out3 = tide_maskutil.readamask(
            "mask.nii.gz", nim_hdr={"hdr": 2}, xsize=4, thresh=None, valslist=[2, 4]
        )
        assert np.array_equal(out3, np.array([[0, 1], [0, 1]], dtype=np.uint16))

    with (
        patch(
            "rapidtide.maskutil.tide_io.readfromnifti",
            return_value=(None, np.ones((2, 2)), {"hdr": 1}, [0], [0]),
        ),
        patch("rapidtide.maskutil.tide_io.checkspacematch", return_value=False),
    ):
        with pytest.raises(ValueError):
            tide_maskutil.readamask("mask.nii.gz", nim_hdr={"hdr": 2}, xsize=4, thresh=None)


def getmaskset_tests(debug=False):
    """
    Check getmaskset tests in the test harness.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("getmaskset_tests")

    include = np.array([1, 1, 0, 0], dtype=np.uint16)
    exclude = np.array([0, 1, 0, 0], dtype=np.uint16)
    extra = np.array([1, 0, 1, 0], dtype=np.uint16)
    with patch("rapidtide.maskutil.readamask", side_effect=[include, exclude, extra]):
        inc, exc, ext = tide_maskutil.getmaskset(
            "test",
            "include.nii.gz",
            [1],
            "exclude.nii.gz",
            [1],
            datahdr={},
            numspatiallocs=4,
            extramask="extra.nii.gz",
            debug=False,
        )
    assert np.array_equal(inc, include)
    assert np.array_equal(exc, exclude)
    assert np.array_equal(ext, extra)

    with patch("rapidtide.maskutil.readamask", return_value=np.zeros(4, dtype=np.uint16)):
        with pytest.raises(ValueError):
            tide_maskutil.getmaskset(
                "test",
                "include.nii.gz",
                [1],
                None,
                None,
                datahdr={},
                numspatiallocs=4,
            )

    with patch("rapidtide.maskutil.readamask", return_value=np.ones(4, dtype=np.uint16)):
        with pytest.raises(ValueError):
            tide_maskutil.getmaskset(
                "test",
                None,
                None,
                "exclude.nii.gz",
                [1],
                datahdr={},
                numspatiallocs=4,
            )

    with patch(
        "rapidtide.maskutil.readamask",
        side_effect=[
            np.array([1, 0, 0, 0], dtype=np.uint16),
            np.array([1, 1, 1, 1], dtype=np.uint16),
        ],
    ):
        with pytest.raises(ValueError):
            tide_maskutil.getmaskset(
                "test",
                "include.nii.gz",
                [1],
                "exclude.nii.gz",
                [1],
                datahdr={},
                numspatiallocs=4,
            )


def getregionsignal_tests(debug=False):
    """
    Check getregionsignal tests in the test harness.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("getregionsignal_tests")

    indata = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0, 5.0],
            [10.0, 10.0, 10.0, 10.0],
            [0.0, 1.0, 0.0, 1.0],
        ]
    )
    includemask = np.array([1, 1, 0, 1], dtype=np.uint16)
    excludemask = np.array([0, 0, 0, 1], dtype=np.uint16)

    s_sum, m_sum = tide_maskutil.getregionsignal(
        indata, includemask=includemask, excludemask=excludemask, signalgenmethod="sum"
    )
    assert s_sum.shape == (4,)
    assert np.all(np.isfinite(s_sum))
    assert np.array_equal(m_sum, np.array([1, 1, 0, 0], dtype=np.uint16))

    s_ms, _ = tide_maskutil.getregionsignal(
        indata, includemask=includemask, excludemask=excludemask, signalgenmethod="meanscale"
    )
    assert s_ms.shape == (4,)

    with patch("rapidtide.maskutil.PCA", DummyPCA):
        s_pca, _ = tide_maskutil.getregionsignal(indata, signalgenmethod="pca")
        assert s_pca.shape == (4,)
        s_pca_mle, _ = tide_maskutil.getregionsignal(
            indata,
            signalgenmethod="pca",
            pcacomponents="mle",
        )
        assert s_pca_mle.shape == (4,)

    np.random.seed(123)
    s_rand, _ = tide_maskutil.getregionsignal(indata, signalgenmethod="random")
    assert s_rand.shape == (4,)

    s_filt, _ = tide_maskutil.getregionsignal(indata, signalgenmethod="sum", filter=DummyFilter())
    assert s_filt.shape == (4,)

    with pytest.raises(ValueError):
        tide_maskutil.getregionsignal(indata, signalgenmethod="nonesuch")


def saveregionaltimeseries_tests(debug=False):
    """
    Check saveregionaltimeseries tests in the test harness.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("saveregionaltimeseries_tests")

    fake_tc = np.array([0.1, 0.2, 0.3, 0.4])
    fake_mask = np.array([1, 1, 0, 0], dtype=np.uint16)
    with (
        patch("rapidtide.maskutil.getregionsignal", return_value=(fake_tc, fake_mask)) as p_get,
        patch("rapidtide.maskutil.tide_io.writebidstsv") as p_write,
    ):
        out_tc, out_mask = tide_maskutil.saveregionaltimeseries(
            tcdesc="global",
            tcname="gms",
            fmridata=np.ones((4, 4)),
            includemask=np.array([1, 1, 1, 1], dtype=np.uint16),
            fmrifreq=0.5,
            outputname="sub-01_task-rest",
            filter=None,
            initfile=True,
            excludemask=None,
            filedesc="regional",
            suffix="_test",
            signalgenmethod="sum",
            pcacomponents=0.8,
            debug=False,
        )
        p_get.assert_called_once()
        p_write.assert_called_once()
    assert np.array_equal(out_tc, fake_tc)
    assert np.array_equal(out_mask, fake_mask)


def getregionsignal_masked_pca_tests(debug=False):
    """
    The pca method has to honor its masks the same way the other methods do.

    Everything the pca branch indexes - the loop counter, and the per voxel variance it
    broadcasts the reconstruction against - is a position in the selected subset, but the
    mean and variance were taken over the whole input array.  While the masks selected
    every voxel the two index spaces coincided and nothing looked wrong; the moment a mask
    excluded anything, each selected voxel was paired with whatever happened to sit at that
    position in the full array, and the broadcast at the end raised.  Passing the selected
    voxels in directly is the reference: masking inside the call has to give the same
    answer as filtering the rows beforehand.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("getregionsignal_masked_pca_tests")

    indata = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0, 5.0],
            [10.0, 10.0, 10.0, 10.0],
            [0.0, 1.0, 0.0, 1.0],
        ]
    )
    includemask = np.array([1, 1, 0, 1], dtype=np.uint16)
    excludemask = np.array([0, 0, 0, 1], dtype=np.uint16)

    with patch("rapidtide.maskutil.PCA", DummyPCA):
        themasked, thefinalmask = tide_maskutil.getregionsignal(
            indata,
            includemask=includemask,
            excludemask=excludemask,
            signalgenmethod="pca",
        )
        thereference, dummy = tide_maskutil.getregionsignal(
            indata[np.where(includemask * (1 - excludemask) > 0)],
            signalgenmethod="pca",
        )

    assert themasked.shape == (4,)
    assert np.all(np.isfinite(themasked))
    assert np.array_equal(thefinalmask, np.array([1, 1, 0, 0], dtype=np.uint16))
    assert np.allclose(themasked, thereference), (
        "masking inside the pca call does not match preselecting the same voxels: "
        f"{themasked} vs {thereference}"
    )


def _m26testdata() -> tuple[np.ndarray, np.ndarray]:
    """Make voxel data with large, different baselines and a shared fluctuation.

    Returns
    -------
    indata : ndarray
        Array of shape (6, 40): voxel 0 is a large baseline with its own fluctuation,
        voxels 1-5 share a common signal at different amplitudes on top of different
        baselines.
    includemask : ndarray
        Mask selecting voxels 1-5, so voxel 0 is never part of the region.
    """
    rng = np.random.default_rng(26)
    timepoints = 40
    common = rng.standard_normal(timepoints)
    indata = np.zeros((6, timepoints), dtype=np.float64)
    indata[0, :] = 5000.0 + 50.0 * rng.standard_normal(timepoints)
    for vox in range(1, 6):
        indata[vox, :] = 100.0 * vox + 2.0 * vox * common + 0.1 * rng.standard_normal(timepoints)
    includemask = np.array([0, 1, 1, 1, 1, 1], dtype=np.uint16)
    return indata, includemask


def getregionsignal_meanscale_tests(debug: bool = False) -> None:
    """The meanscale method averages fractional change over the selected voxels only.

    The accumulator used to start from voxel 0's raw timecourse, so a voxel outside the
    mask - usually with a baseline far larger than any fractional change - leaked into the
    signal.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("getregionsignal_meanscale_tests")

    indata, includemask = _m26testdata()
    thesignal, dummy = tide_maskutil.getregionsignal(
        indata, includemask=includemask, signalgenmethod="meanscale"
    )
    selected = indata[1:, :]
    expected = np.mean(selected / np.mean(selected, axis=1)[:, None] - 1.0, axis=0)
    expected = (expected - np.mean(expected)) / np.std(expected)
    assert np.allclose(thesignal, expected), (
        "meanscale signal does not match the mean fractional change of the selected "
        f"voxels: max difference {np.max(np.abs(thesignal - expected))}"
    )

    # a selected voxel with zero mean has no fractional change to give, so it is skipped
    # rather than divided by zero
    withzero = indata.copy()
    withzero[1, :] = np.tile([1.0, -1.0], withzero.shape[1] // 2)
    thesignal, dummy = tide_maskutil.getregionsignal(
        withzero, includemask=includemask, signalgenmethod="meanscale"
    )
    selected = withzero[2:, :]
    expected = np.mean(selected / np.mean(selected, axis=1)[:, None] - 1.0, axis=0)
    expected = (expected - np.mean(expected)) / np.std(expected)
    assert np.all(np.isfinite(thesignal)), "a zero mean voxel produced non-finite values"
    assert np.allclose(thesignal, expected), "a zero mean voxel was not skipped"


def getregionsignal_pca_offset_tests(debug: bool = False) -> None:
    """The pca method works on demeaned voxels, so baselines do not change the signal.

    The scaling loop used to overwrite each demeaned voxel with the raw voxel divided by
    its variance, so the PCA saw every voxel's baseline.  With every component kept, the
    reconstruction of demeaned data is exact and the result has to match the sum method;
    and shifting each voxel by a constant must not change the answer.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("getregionsignal_pca_offset_tests")

    indata, includemask = _m26testdata()
    numselected = int(np.sum(includemask))
    thepca, dummy = tide_maskutil.getregionsignal(
        indata, includemask=includemask, signalgenmethod="pca", pcacomponents=numselected
    )
    thesum, dummy = tide_maskutil.getregionsignal(
        indata, includemask=includemask, signalgenmethod="sum"
    )
    assert np.allclose(thepca, thesum), (
        "full rank pca signal does not match the sum signal: "
        f"max difference {np.max(np.abs(thepca - thesum))}"
    )

    shifted = indata + np.array([0.0, 7000.0, -50.0, 300.0, 0.0, 1.0e4])[:, None]
    for ncomp in [1, 0.8]:
        theoriginal, dummy = tide_maskutil.getregionsignal(
            indata, includemask=includemask, signalgenmethod="pca", pcacomponents=ncomp
        )
        theshifted, dummy = tide_maskutil.getregionsignal(
            shifted, includemask=includemask, signalgenmethod="pca", pcacomponents=ncomp
        )
        assert np.allclose(theoriginal, theshifted), (
            f"pca signal (pcacomponents={ncomp}) depends on voxel baselines: "
            f"max difference {np.max(np.abs(theoriginal - theshifted))}"
        )


def getregionsignal_confounds_tests(debug: bool = False) -> None:
    """Passing confounds gives the signal of the confound-cleaned voxels, for every method.

    The reference cleans every voxel first with the voxelwise fit.confoundregress, which
    is what the workflow's confound regression does to the analysis data, and then
    builds the regional signal from that.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    """
    if debug:
        print("getregionsignal_confounds_tests")

    indata, includemask = _m26testdata()
    rng = np.random.default_rng(132)
    confounds = rng.standard_normal((2, indata.shape[1]))
    contaminated = indata + rng.uniform(1.0, 5.0, (indata.shape[0], 2)) @ confounds
    precleaned, dummy = tide_fit.confoundregress(contaminated, confounds, showprogressbar=False)
    for method, extra in [("sum", {}), ("meanscale", {}), ("pca", {"pcacomponents": 2})]:
        thesignal, dummy = tide_maskutil.getregionsignal(
            contaminated,
            includemask=includemask,
            signalgenmethod=method,
            confounds=confounds,
            **extra,
        )
        expected, dummy = tide_maskutil.getregionsignal(
            precleaned, includemask=includemask, signalgenmethod=method, **extra
        )
        assert np.allclose(thesignal, expected), (
            f"{method} signal with confounds does not match the signal of the cleaned "
            f"voxels: max difference {np.max(np.abs(thesignal - expected))}"
        )
        assert np.max(np.abs(confounds @ thesignal)) < 1e-6 * len(
            thesignal
        ), f"{method} signal still carries the confounds"


def unionmasks_tests(debug: bool = False) -> None:
    """Verify unionmasks combines exclude masks as a union and never aliases its inputs.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.

    Returns
    -------
    None
    """
    if debug:
        print("unionmasks_tests")
    userexclude = np.array([1, 1, 0, 0, 0], dtype=np.uint16)
    outsidebrain = np.array([0, 1, 1, 0, 0], dtype=np.uint16)

    # a voxel excluded by either mask stays excluded - in particular, an in-brain voxel
    # excluded by the user (index 0) must survive combining with the outside-brain mask
    theunion = tide_maskutil.unionmasks(userexclude, outsidebrain)
    np.testing.assert_array_equal(theunion, [1, 1, 1, 0, 0])
    assert theunion.dtype == np.uint16

    # nonzero values other than 1 count as set, and the result is 0/1
    np.testing.assert_array_equal(
        tide_maskutil.unionmasks(np.array([0.0, 2.5, 0.0]), np.array([0, 0, 7])), [0, 1, 1]
    )

    # missing masks contribute nothing
    assert tide_maskutil.unionmasks(None, None) is None
    np.testing.assert_array_equal(tide_maskutil.unionmasks(None, outsidebrain), outsidebrain)
    np.testing.assert_array_equal(tide_maskutil.unionmasks(userexclude, None), userexclude)

    # the result is always a new array, so later in-place changes cannot leak between masks
    for theresult in [
        tide_maskutil.unionmasks(userexclude, outsidebrain),
        tide_maskutil.unionmasks(None, outsidebrain),
        tide_maskutil.unionmasks(userexclude, None),
    ]:
        assert not np.shares_memory(theresult, userexclude)
        assert not np.shares_memory(theresult, outsidebrain)

    with pytest.raises(ValueError):
        tide_maskutil.unionmasks(userexclude, np.zeros(4, dtype=np.uint16))


def test_maskutil(debug=False, displayplots=False):
    """
    Verify maskutil.

    Parameters
    ----------
    debug : bool, optional
        Enable diagnostic output for the test.
    displayplots : bool, optional
        Display plots from the test.
    """
    np.random.seed(12345)
    resampmask_and_makeepimask_tests(debug=debug)
    maketmask_tests(debug=debug)
    readamask_tests(debug=debug)
    getmaskset_tests(debug=debug)
    getregionsignal_tests(debug=debug)
    getregionsignal_masked_pca_tests(debug=debug)
    getregionsignal_meanscale_tests(debug=debug)
    getregionsignal_pca_offset_tests(debug=debug)
    getregionsignal_confounds_tests(debug=debug)
    saveregionaltimeseries_tests(debug=debug)
    unionmasks_tests(debug=debug)


if __name__ == "__main__":
    test_maskutil(debug=True, displayplots=False)
