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
import gc
import logging
import os
import platform
import sys
import warnings
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from numpy.typing import DTypeLike, NDArray
from scipy.stats import rankdata

import rapidtide.calccoherence as tide_calccoherence
import rapidtide.calcnullsimfunc as tide_nullsimfunc
import rapidtide.calcsimfunc as tide_calcsimfunc
import rapidtide.correlate as tide_corr
import rapidtide.filter as tide_filt
import rapidtide.fit as tide_fit
import rapidtide.helper_classes as tide_classes
import rapidtide.io as tide_io
import rapidtide.linfitfiltpass as tide_linfitfiltpass
import rapidtide.maskutil as tide_mask
import rapidtide.miscmath as tide_math
import rapidtide.multiproc as tide_multiproc
import rapidtide.resample as tide_resample
import rapidtide.simFuncClasses as tide_simFuncClasses
import rapidtide.stats as tide_stats
import rapidtide.util as tide_util
import rapidtide.voxelData as tide_voxelData
import rapidtide.wiener as tide_wiener
import rapidtide.workflows.atlasaverage as tide_atlasaverage
import rapidtide.workflows.calcSimFuncMap as tide_calcSimFuncMap
import rapidtide.workflows.cleanregressor as tide_cleanregressor
import rapidtide.workflows.fitSimFuncMap as tide_fitSimFuncMap
import rapidtide.workflows.refineDelayMap as tide_refineDelayMap
import rapidtide.workflows.refineRegressor as tide_refineRegressor
import rapidtide.workflows.regressfrommaps as tide_regressfrommaps
from rapidtide.ffttools import showfftcache

from .utils import setup_logger

try:
    import mkl

except ImportError:
    mkl = None

LGR = logging.getLogger("GENERAL")
ErrorLGR = logging.getLogger("ERROR")
TimingLGR = logging.getLogger("TIMING")

global rt_floattype
rt_floattype: DTypeLike = np.float64


def checkforzeromean(thedataset: Any) -> bool:
    """
    Check if the mean of dataset is zero.

    Parameters
    ----------
    thedataset : array-like
        Input dataset to check for zero mean. Should be array-like structure
        that can be processed by numpy mean and std functions.

    Returns
    -------
    bool
        True if the mean of standard deviations is greater than the mean of means,
        False otherwise.

    Notes
    -----
    This function calculates the mean and standard deviation along axis 1,
    then compares the means of these two arrays. The function name suggests
    checking for zero mean, but the implementation actually compares means
    and standard deviations rather than directly checking if mean equals zero.

    Examples
    --------
    >>> import numpy as np
    >>> data = np.array([[1, 2, 3], [4, 5, 6]])
    >>> checkforzeromean(data)
    False
    """
    themean = np.mean(thedataset, axis=1)
    thestd = np.std(thedataset, axis=1)
    if np.mean(thestd) > np.mean(themean):
        return True
    else:
        return False


def echocancel(
    thetimecourse: Any, echooffset: Any, thetimestep: Any, outputname: Any, padtimepoints: Any
) -> Tuple[NDArray, NDArray, float]:
    """
    Perform echo cancellation on a timecourse using linear regression.

    This function applies echo cancellation to a given timecourse by modeling the echo signal
    and subtracting its contribution from the original signal. The echo is shifted in time
    according to `echooffset` and then fitted using maximum likelihood regression. The
    resulting filtered timecourse is saved along with the original and echo components.

    Parameters
    ----------
    thetimecourse : array-like
        The input timecourse data to be processed.
    echooffset : float
        The time offset (in seconds) of the echo signal relative to the input timecourse.
    thetimestep : float
        The time step (in seconds) of the input timecourse.
    outputname : str
        Base name for output files; used to construct filenames for saved results.
    padtimepoints : int
        Number of timepoints to pad during resampling of the echo signal.

    Returns
    -------
    tuple
        A tuple containing:
        - `outputtimecourse`: The timecourse after echo cancellation.
        - `echofit`: The regression coefficients from fitting the echo signal.
        - `echoR2`: The R-squared value of the echo fit.

    Notes
    -----
    - The function writes three separate TSV files:
        1. Original timecourse.
        2. Echo signal.
        3. Filtered (echo-cancelled) timecourse.
    - The echo signal is shifted in time using `tide_resample.timeshift`.
    - The echo is zeroed out at the beginning up to the computed shift.
    - The function uses `tide_fit.mlregress` for linear regression fitting.

    Examples
    --------
    >>> import numpy as np
    >>> timecourse = np.random.rand(100)
    >>> echo_offset = 2.0
    >>> time_step = 1.0
    >>> output_name = "test_output"
    >>> pad_points = 10
    >>> result = echocancel(timecourse, echo_offset, time_step, output_name, pad_points)
    >>> filtered_tc, fit_coeffs, r2 = result
    """
    tide_io.writebidstsv(
        f"{outputname}_desc-echocancellation_timeseries",
        thetimecourse,
        1.0 / thetimestep,
        columns=["original"],
        extraheaderinfo={
            "Description": "The input timecourse, measured echo, and filtered output of echo cancellation",
        },
        append=False,
    )
    shifttr = echooffset / thetimestep  # lagtime is in seconds
    echotc, dummy, dummy, dummy = tide_resample.timeshift(thetimecourse, shifttr, padtimepoints)
    echotc[0 : int(np.ceil(shifttr))] = 0.0
    echofit, echoR2 = tide_fit.mlregress(echotc, thetimecourse)
    fitcoeff = echofit[0, 1]
    outputtimecourse = thetimecourse - fitcoeff * echotc
    tide_io.writebidstsv(
        f"{outputname}_desc-echocancellation_timeseries",
        echotc,
        1.0 / thetimestep,
        columns=["echo"],
        extraheaderinfo={
            "Description": "The input timecourse, measured echo, and filtered output of echo cancellation",
        },
        append=True,
    )
    tide_io.writebidstsv(
        f"{outputname}_desc-echocancellation_timeseries",
        outputtimecourse,
        1.0 / thetimestep,
        columns=["filtered"],
        extraheaderinfo={
            "Description": "The input timecourse, measured echo, and filtered output of echo cancellation",
        },
        append=True,
    )
    return outputtimecourse, echofit, echoR2


def setpassoptions(passdict: Any, optiondict: Any) -> None:
    """
    Copy key-value pairs from passdict to optiondict.

    This function updates the optiondict with key-value pairs from passdict,
    effectively passing options from one dictionary to another.

    Parameters
    ----------
    passdict : Any
        Dictionary containing options to be passed
    optiondict : Any
        Dictionary that will receive the options from passdict

    Returns
    -------
    None
        This function modifies optiondict in-place and returns None

    Notes
    -----
    This function performs an in-place update of optiondict. Any existing keys
    in optiondict that are also present in passdict will be overwritten with
    the values from passdict.

    Examples
    --------
    >>> options = {'verbose': True, 'timeout': 30}
    >>> new_options = {'debug': False}
    >>> setpassoptions(options, new_options)
    >>> print(new_options)
    {'debug': False, 'verbose': True, 'timeout': 30}
    """
    for key, value in passdict.items():
        optiondict[key] = value


def getregressorstarttime(userstarttime: Optional[float], filestarttime: Optional[float]) -> float:
    """
    Decide the probe regressor's start offset, in rapidtide's internal convention.

    Rapidtide's ``inputstarttime`` (``--regressorstart``) is the delay into the regressor
    file that corresponds to the first fMRI TR, so the first regressor sample sits at time
    ``-inputstarttime``.  A BIDS ``StartTime`` is the time of the first sample relative to
    the first fMRI volume, so it has the opposite sign.  Rapidtide writes its own regressor
    outputs with ``StartTime = -inputstarttime``, and this is the inverse of that.

    Parameters
    ----------
    userstarttime : float or None
        The value given with ``--regressorstart``, already in the internal convention, or
        None if the option was not given.  Takes precedence over the file.
    filestarttime : float or None
        The start time read from the regressor file (the BIDS ``StartTime``: time of the
        first sample), or None if the file does not specify one.

    Returns
    -------
    float
        The internal start offset: ``userstarttime`` if given, else ``-filestarttime``,
        else 0.0.
    """
    if userstarttime is not None:
        return userstarttime
    if filestarttime is not None:
        return 0.0 - filestarttime  # not -filestarttime, which gives -0.0 for 0.0
    LGR.warning("no regressor start time specified - defaulting to 0.0")
    return 0.0


def computesynctime(
    meanvec: NDArray,
    meanfreq: float,
    inputvec: NDArray,
    inputfreq: float,
    inputstarttime: float,
) -> float:
    """
    Find the lag between the global mean signal and an external probe regressor.

    Parameters
    ----------
    meanvec : NDArray
        Global mean timecourse of the fMRI data; its first sample is at time 0.
    meanfreq : float
        Sampling frequency of ``meanvec``, in Hz.
    inputvec : NDArray
        The external probe regressor.
    inputfreq : float
        Sampling frequency of ``inputvec``, in Hz.
    inputstarttime : float
        Start offset of the regressor in rapidtide's internal convention (see
        `getregressorstarttime`): its first sample is at time ``-inputstarttime``.

    Returns
    -------
    float
        The lag, in seconds, at the peak of the cross-correlation computed by
        `rapidtide.correlate.arbcorr`.  A regressor whose samples, as placed by
        ``inputstarttime``, run d seconds later than the data gives -d; passing the
        result as ``offsettime`` to `regressortimeaxis` realigns it.
    """
    # arbcorr wants the time of each signal's first sample, which is -inputstarttime
    globalcorrx, globalcorry, dummy, dummy = tide_corr.arbcorr(
        meanvec, meanfreq, inputvec, inputfreq, start2=-inputstarttime
    )
    return globalcorrx[np.argmax(globalcorry)]


def regressortimeaxis(
    numpoints: int, period: float, inputstarttime: float, offsettime: float
) -> NDArray:
    """
    Return the time of each sample of the probe regressor, relative to the first fMRI TR.

    Parameters
    ----------
    numpoints : int
        Number of samples in the regressor.
    period : float
        Sample spacing of the regressor, in seconds.
    inputstarttime : float
        Start offset of the regressor in rapidtide's internal convention (see
        `getregressorstarttime`): with no offset, its first sample is at
        ``-inputstarttime``.
    offsettime : float
        Additional shift, in seconds; a positive value moves the regressor later.  To
        undo a misalignment measured by `computesynctime`, pass the synctime itself.

    Returns
    -------
    NDArray
        Sample times in seconds; the first is ``offsettime - inputstarttime``.
    """
    return np.arange(0.0, numpoints) * period - (inputstarttime - offsettime)


def setautosyncoffset(optiondict: dict[str, Any], synctime: float) -> None:
    """
    Record the regressor offset that ``--autosync`` applies.

    Parameters
    ----------
    optiondict : dict[str, Any]
        Run options; ``offsettime``, ``offsettime_total``, ``offsettime_autosync`` and
        ``offsettime_total_autosync`` are set in place.
    synctime : float
        The lag returned by `computesynctime`.

    Returns
    -------
    None

    Notes
    -----
    A regressor placed d seconds too late gives ``synctime = -d``, and
    `regressortimeaxis` moves the regressor by ``offsettime``, so offsetting by
    ``synctime`` cancels the misalignment; offsetting by ``-synctime`` doubles it.
    """
    for thekey in [
        "offsettime",
        "offsettime_total",
        "offsettime_autosync",
        "offsettime_total_autosync",
    ]:
        optiondict[thekey] = synctime


def getvalidsliceoffsets(
    slicetimename: Optional[str],
    tr: float,
    inseconds: bool,
    theheader: Any,
    spatialshape: Tuple[int, int, int],
    validvoxels: NDArray,
) -> Optional[NDArray]:
    """
    Get each valid voxel's slice acquisition time, if slice times were given.

    Parameters
    ----------
    slicetimename : str or None
        The --slicetimes file, or None.
    tr : float
        The repetition time of the data, in seconds.
    inseconds : bool
        A non-json slice time file gives seconds rather than fractions of a TR.
    theheader : Any
        The input NIFTI header, which may record the slice axis.
    spatialshape : tuple of int
        The (x, y, z) shape of the data.
    validvoxels : NDArray
        Flat indices of the voxels being analyzed.

    Returns
    -------
    NDArray or None
        The slice acquisition time of each valid voxel in seconds, or None without
        --slicetimes.
    """
    if slicetimename is None:
        return None
    thesliceaxis = tide_io.getsliceaxis(theheader)
    theoffsetmap = tide_io.makesliceoffsetmap(
        tide_io.getsliceoffsets(slicetimename, tr, inseconds=inseconds),
        spatialshape,
        sliceaxis=thesliceaxis,
    )
    LGR.info(
        f"adding slice acquisition times along axis {thesliceaxis} "
        f"({np.min(theoffsetmap):.3f} to {np.max(theoffsetmap):.3f} s) to the reported delays"
    )
    return np.ravel(theoffsetmap)[validvoxels]


def toacquisitiontime(lagtimes: NDArray, sliceoffsets: Optional[NDArray]) -> NDArray:
    """
    Express delays measured on the data's time grid in true acquisition time.

    A voxel in a slice acquired ``s`` seconds into each TR is sampled ``s`` seconds later
    than the data's time axis says, so the delay measured against that axis is short by
    ``s``.

    Parameters
    ----------
    lagtimes : NDArray
        Delays of the valid voxels, measured on the data's time grid.
    sliceoffsets : NDArray or None
        The slice acquisition time of each valid voxel, or None if no slice times were
        given.

    Returns
    -------
    NDArray
        The delays in acquisition time (``lagtimes`` itself when ``sliceoffsets`` is None).
    """
    if sliceoffsets is None:
        return lagtimes
    return lagtimes + sliceoffsets


def maketemporalmasks(
    includename: Optional[str],
    excludename: Optional[str],
    fmri_x: NDArray,
    os_fmri_x: NDArray,
) -> Tuple[Optional[NDArray], Optional[NDArray]]:
    """
    Build the temporal mask on the fMRI time axis and on the oversampled axis.

    The mask multiplies the resampled probe regressors, which live on the fMRI time
    axis (``fmri_x``) and the oversampled fMRI axis (``os_fmri_x``), so it is built on
    those axes, never on the input regressor's own sampling, which can differ from the
    TR.  A per-timepoint mask file therefore has one value per fMRI timepoint.

    Parameters
    ----------
    includename : str or None
        File naming the epochs to include (``--tincludemask``), or None.
    excludename : str or None
        File naming the epochs to exclude (``--texcludemask``), or None.
    fmri_x : NDArray
        Time of each fMRI timepoint, in seconds.
    os_fmri_x : NDArray
        Time of each point on the oversampled fMRI axis, in seconds.

    Returns
    -------
    tmask_y : NDArray or None
        Binary mask on ``fmri_x`` (1 where the point is used), or None if neither file
        was given.
    tmaskos_y : NDArray or None
        The mask linearly interpolated onto ``os_fmri_x`` (values in [0, 1]), or None if
        neither file was given.

    Raises
    ------
    ValueError
        If a per-timepoint mask file does not have one value per fMRI timepoint.
    """
    if includename is None and excludename is None:
        return None, None
    tmask_y = np.ones(len(fmri_x), dtype=np.float64)
    if includename is not None:
        tmask_y *= tide_mask.maketmask(includename, fmri_x, np.zeros(len(fmri_x)))
    if excludename is not None:
        tmask_y *= 1.0 - tide_mask.maketmask(excludename, fmri_x, np.zeros(len(fmri_x)))
    tmask_y = np.where(tmask_y == 0.0, 0.0, 1.0)
    tmaskos_y = np.interp(os_fmri_x, fmri_x, tmask_y)
    return tmask_y, tmaskos_y


def makepseudodata(meanvalue: NDArray, movingsignal: NDArray, validvoxels: NDArray) -> NDArray:
    """
    Build the simulated input data written as the pseudofile output.

    The pseudofile is each voxel's mean plus the sLFO signal removed from it.  The
    mean is taken from this run's data, already in memory, never reread from the
    desc-mean_map output: that map is only written later in the run, so rereading it
    either fails in a fresh output folder or picks up a previous run's map.

    Parameters
    ----------
    meanvalue : NDArray
        Voxelwise mean of the input data over the full native space, any shape with
        one value per spatial location.
    movingsignal : NDArray
        The sLFO signal removed from each valid voxel, shape (numvalidvoxels,
        numtimepoints).
    validvoxels : NDArray
        Indices of the valid voxels within the flattened native space.

    Returns
    -------
    NDArray
        The pseudofile data, shape (numvalidvoxels, numtimepoints).
    """
    return np.ravel(meanvalue)[validvoxels, None] + movingsignal


def regressconfounds(
    theregressors: NDArray,
    theregressorlabels: list[str],
    fmri_data_valid: NDArray,
    fmritr: float,
    validstart: int,
    validend: int,
    optiondict: dict[str, Any],
) -> tuple[NDArray, list[str], NDArray, Optional[NDArray]]:
    """
    Regress the expanded motion/confound regressors out of the valid fMRI data.

    The same call is made on the data used for the similarity passes and, if the final
    sLFO filter rereads the data from disk, on the reread data, so both are cleaned
    identically.

    Parameters
    ----------
    theregressors : NDArray
        The expanded (raw, unprocessed) confound regressors, shape (numregressors,
        numtimepoints) on the full fMRI time axis.
    theregressorlabels : list of str
        One label per regressor.
    fmri_data_valid : NDArray
        The valid voxels' timecourses, shape (numvalidvoxels, numvalidtimepoints).
    fmritr : float
        The fMRI TR in seconds.
    validstart : int
        First valid timepoint.
    validend : int
        Last valid timepoint (inclusive).
    optiondict : dict
        Run options; uses "nprocs_confoundregress", "orthogonalize",
        "showprogressbar", "mklthreads" and "threaddebug".

    Returns
    -------
    tuple of (NDArray, list of str, NDArray, NDArray or None)
        The preprocessed regressors, their labels, the cleaned data, and the per-voxel
        R2 of the confound fit (None if no regressor survived orthogonalization, in
        which case the data are returned unchanged).
    """
    tide_util.disablemkl(optiondict["nprocs_confoundregress"], debug=optiondict["threaddebug"])
    theresults = tide_linfitfiltpass.confoundregress(
        theregressors,
        theregressorlabels,
        fmri_data_valid,
        fmritr,
        nprocs=optiondict["nprocs_confoundregress"],
        tcstart=validstart,
        tcend=validend + 1,
        orthogonalize=optiondict["orthogonalize"],
        showprogressbar=optiondict["showprogressbar"],
    )
    tide_util.enablemkl(optiondict["mklthreads"], debug=optiondict["threaddebug"])
    return theresults


def rapidtide_main(argparsingfunc: Any) -> None:
    """
    Process fMRI data to perform spatially localized signal-to-noise ratio (sLFO) analysis.

    This function performs a comprehensive analysis of fMRI data including correlation
    analysis, signal filtering, and various statistical computations to identify and
    remove spatially localized noise components.

    Parameters
    ----------
    argparsingfunc : tuple
        Parsed Rapidtide options and the configured temporal filter.

    Returns
    -------
    None
        The function performs in-place processing and saves results to files.

    Raises
    ------
    RuntimeError
        If a requested refinement or coherence step lacks its required state.

    See Also
    --------
    tide_regressfrommaps : Performs regression analysis on fMRI data
    tide_io : Handles input/output operations for fMRI data
    tide_util : Utility functions for processing fMRI data

    Notes
    -----
    This function is designed to be called as part of a larger pipeline for fMRI
    preprocessing and analysis. It handles multiple stages including:

    1. Data initialization and validation
    2. Correlation analysis across spatial locations
    3. Signal filtering and noise removal
    4. Statistical computations and result saving
    5. Timing and logging management

    Examples
    --------
    >>> process_fmri_data()
    # Processes fMRI data and saves results to output files
    """
    optiondict, theprefilter = argparsingfunc
    optiondict["threaddebug"] = False

    optiondict["nodename"] = platform.node()

    # if we are running on AWS, store the instance type
    try:
        optiondict["AWS_instancetype"] = os.environ["AWS_INSTANCETYPE"]
    except KeyError:
        pass

    ####################################################
    #  Startup
    ####################################################
    optiondict["Description"] = (
        "A detailed dump of all internal variables in the program.  Useful for debugging and data provenance."
    )
    inputdatafilename = optiondict["in_file"]
    outputname = optiondict["outputname"]
    regressorfilename = optiondict["regressorfile"]

    # get the pid of the parent process
    optiondict["pid"] = os.getpid()

    # delete the old completion file, if present
    Path(f"{outputname}_DONE.txt").unlink(missing_ok=True)

    # create the canary file
    Path(f"{outputname}_ISRUNNING.txt").touch()

    # check to make sure garbage collection is on
    if gc.isenabled():
        print("garbage collection is on")
    else:
        gc.enable()
        print("turning on garbage collection")

    # If running in Docker or Apptainer/Singularity, this is necessary to enforce memory limits properly
    # otherwise likely to  error out in gzip.py or at voxelnormalize step.  But do nothing if running in CircleCI
    # because it does NOT like you messing with the container.
    optiondict["containertype"] = tide_util.checkifincontainer()
    if optiondict["containertype"] is not None:
        if optiondict["containertype"] != "CircleCI":
            optiondict["containermemfree"], optiondict["containermemswap"] = (
                tide_util.findavailablemem()
            )
            tide_util.setmemlimit(optiondict["containermemfree"])
        else:
            print("running in CircleCI environment - not messing with memory")

    # load pyfftw wisdom
    optiondict["pyfftw_wisdom"] = tide_util.configurepyfftw()

    # write out the current version of the run options
    optiondict["currentstage"] = "init"
    tide_io.writedicttojson(optiondict, f"{outputname}_desc-runoptions_info.json")

    # Set up loggers for workflow
    setup_logger(
        logger_filename=f"{outputname}_log.txt",
        timing_filename=f"{outputname}_runtimings.tsv",
        memory_filename=f"{outputname}_memusage.tsv",
        isverbose=optiondict["verbose"],
        debug=optiondict["debug"],
    )
    TimingLGR.info("Start")

    # print version
    theversion = optiondict["release_version"]
    LGR.info(f"starting rapidtide {theversion}")

    # construct the BIDS base dictionary
    outputpath = os.path.dirname(optiondict["outputname"])
    rawsources = [os.path.relpath(optiondict["in_file"], start=outputpath)]
    if optiondict["regressorfile"] is not None:
        rawsources.append(os.path.relpath(optiondict["regressorfile"], start=outputpath))
    bidsbasedict = {
        "RawSources": rawsources,
        "Units": "arbitrary",
        "CommandLineArgs": optiondict["commandlineargs"],
    }

    TimingLGR.debug("Argument parsing done")

    # don't use shared memory if there is only one process
    if (optiondict["nprocs"] == 1) and not optiondict["alwaysmultiproc"]:
        optiondict["sharedmem"] = False
        LGR.debug("running single process - disabled shared memory use")

    # disable numba now if we're going to do it (before any jits)
    if optiondict["nonumba"]:
        tide_util.disablenumba()

    # set the internal precision
    global rt_floattype
    if optiondict["internalprecision"] == "double":
        LGR.debug("setting internal precision to double")
        rt_floattype = np.dtype(np.float64)
    else:
        LGR.debug("setting internal precision to single")
        rt_floattype = np.dtype(np.float32)

    # set the output precision
    if optiondict["outputprecision"] == "double":
        LGR.debug("setting output precision to double")
        rt_outfloattype = np.dtype(np.float64)
    else:
        LGR.debug("setting output precision to single")
        rt_outfloattype = np.dtype(np.float32)

    # set the number of worker processes if multiprocessing
    if optiondict["nprocs"] < 1:
        optiondict["nprocs"] = tide_multiproc.maxcpus(reservecpu=optiondict["reservecpu"])

    if optiondict["singleproc_confoundregress"]:
        optiondict["nprocs_confoundregress"] = 1
    else:
        optiondict["nprocs_confoundregress"] = optiondict["nprocs"]

    if optiondict["singleproc_getNullDist"]:
        optiondict["nprocs_getNullDist"] = 1
    else:
        optiondict["nprocs_getNullDist"] = optiondict["nprocs"]

    if optiondict["singleproc_calcsimilarity"]:
        optiondict["nprocs_calcsimilarity"] = 1
    else:
        optiondict["nprocs_calcsimilarity"] = optiondict["nprocs"]

    if optiondict["singleproc_peakeval"]:
        optiondict["nprocs_peakeval"] = 1
    else:
        optiondict["nprocs_peakeval"] = optiondict["nprocs"]

    if optiondict["singleproc_fitcorr"]:
        optiondict["nprocs_fitcorr"] = 1
    else:
        optiondict["nprocs_fitcorr"] = optiondict["nprocs"]

    if optiondict["singleproc_refine"]:
        optiondict["nprocs_refine"] = 1
    else:
        optiondict["nprocs_refine"] = optiondict["nprocs"]

    if optiondict["singleproc_makelaggedtcs"]:
        optiondict["nprocs_makelaggedtcs"] = 1
    else:
        optiondict["nprocs_makelaggedtcs"] = optiondict["nprocs"]

    if optiondict["singleproc_regressionfilt"]:
        optiondict["nprocs_regressionfilt"] = 1
    else:
        optiondict["nprocs_regressionfilt"] = optiondict["nprocs"]

    # set the number of MKL threads to use
    if mkl is not None:
        mklmaxthreads = mkl.get_max_threads()
        if not (1 <= optiondict["mklthreads"] <= mklmaxthreads):
            optiondict["mklthreads"] = mklmaxthreads
        tide_util.enablemkl(optiondict["mklthreads"], debug=optiondict["threaddebug"])
        LGR.info(f"using {optiondict['mklthreads']} MKL threads")

    # Generate MemoryLGR output file with column names
    tide_util.logmem()

    ####################################################
    #  Read data
    ####################################################
    # read the fmri datafile
    tide_util.logmem("before reading in input data")
    theinputdata = tide_voxelData.VoxelData(inputdatafilename, timestep=optiondict["realtr"])
    if optiondict["debug"]:
        theinputdata.summarize()
    xsize, ysize, numslices, timepoints = theinputdata.getdims()
    thesizes = theinputdata.thesizes
    xdim, ydim, slicethickness, fmritr = theinputdata.getsizes()
    numspatiallocs = theinputdata.numspatiallocs
    nativespaceshape = theinputdata.nativespaceshape
    fmritr = theinputdata.timestep
    optiondict["filetype"] = theinputdata.filetype
    if theinputdata.filetype == "zarr":
        optiondict["dataiszeromean"] = True
        optiondict["source_start_time"] = theinputdata.toffset
        optiondict["source_timestamps"] = theinputdata.timestamps.tolist()
        bidsbasedict.update(
            {
                "InputFormat": "blood_zarr",
                "OutputFormat": "float32_tiff",
                "SpatialUnits": "pixels",
                "SourceSamplingInterval": fmritr,
                "SourceStartTime": theinputdata.toffset,
                "SourceShape": [ysize, xsize, timepoints],
            }
        )

    # check to see if we need to adjust the oversample factor
    if optiondict["oversampfactor"] < 0:
        optiondict["oversampfactor"] = int(np.max([np.ceil(fmritr / 0.5), 1]))
        LGR.debug(f"oversample factor set to {optiondict['oversampfactor']}")
    # optiondict["prewhitenlags"] *= optiondict["oversampfactor"]

    oversamptr = fmritr / optiondict["oversampfactor"]
    LGR.verbose(f"fmri data: {timepoints} timepoints, tr = {fmritr}, oversamptr = {oversamptr}")
    LGR.info(f"{numspatiallocs} spatial locations, {timepoints} timepoints")
    TimingLGR.info("Finish reading fmrifile")

    # if the user has specified start and stop points, limit check, then use these numbers
    validstart, validend = tide_util.startendcheck(
        timepoints, optiondict["startpoint"], optiondict["endpoint"]
    )
    optiondict["validstart"] = validstart
    optiondict["validend"] = validend
    if abs(optiondict["lagmin"]) > (validend - validstart + 1) * fmritr / 2.0:
        raise ValueError(
            f"magnitude of lagmin exceeds {(validend - validstart + 1) * fmritr / 2.0} - invalid"
        )

    if abs(optiondict["lagmax"]) > (validend - validstart + 1) * fmritr / 2.0:
        raise ValueError(
            f"magnitude of lagmax exceeds {(validend - validstart + 1) * fmritr / 2.0} - invalid"
        )
    # trim the fmri data to the limits
    theinputdata.setvalidtimes(validstart, validend)

    # determine the valid timepoints
    validtimepoints = validend - validstart + 1
    validsimcalcstart, validsimcalcend = tide_util.startendcheck(
        validtimepoints,
        optiondict["simcalcstartpoint"],
        optiondict["simcalcendpoint"],
    )
    if optiondict["debug"]:
        LGR.debug(
            f"simcalcrangelimits: {validtimepoints=}, {optiondict['simcalcstartpoint']=}, {optiondict['simcalcendpoint']}"
        )
        LGR.debug(f"simcalcrangelimits: {validsimcalcstart=}, {validsimcalcend=}")
    osvalidsimcalcstart = validsimcalcstart * optiondict["oversampfactor"]
    osvalidsimcalcend = validsimcalcend * optiondict["oversampfactor"]
    optiondict["validsimcalcstart"] = validsimcalcstart
    optiondict["validsimcalcend"] = validsimcalcend
    optiondict["osvalidsimcalcstart"] = osvalidsimcalcstart
    optiondict["osvalidsimcalcend"] = osvalidsimcalcend
    optiondict["simcalcoffset"] = -validsimcalcstart * fmritr

    ####################################################
    # Calculate initial stats
    ####################################################
    init_min, init_max, init_mean, init_std, init_median, init_MAD, init_skew, init_kurtosis = (
        tide_stats.fmristats(theinputdata.byvoxel())
    )

    ####################################################
    #  Prepare data
    ####################################################
    # read in the anatomic masks
    anatomiclist = [
        ["brainmaskincludename", "brainmaskincludevals", "brainmask"],
        ["graymatterincludename", "graymatterincludevals", "graymattermask"],
        ["whitematterincludename", "whitematterincludevals", "whitemattermask"],
        ["csfincludename", "csfincludevals", "csfmask"],
    ]
    anatomicmasks = []
    for thisanatomic in anatomiclist:
        if optiondict[thisanatomic[0]] is not None:
            anatomicmasks.append(
                tide_mask.readamask(
                    optiondict[thisanatomic[0]],
                    theinputdata.nim_hdr,
                    xsize,
                    istext=(theinputdata.filetype == "text"),
                    valslist=optiondict[thisanatomic[1]],
                    maskname=thisanatomic[2],
                    tolerance=optiondict["spatialtolerance"],
                    debug=optiondict["debug"],
                )
            )
            anatomicmasks[-1] = np.uint16(np.where(anatomicmasks[-1] > 0.1, 1, 0))
        else:
            anatomicmasks.append(None)
            # anatomicmasks.append(np.uint16(np.ones(nativespaceshape, dtype=np.uint16)))

    brainmask = anatomicmasks[0]
    graymask = anatomicmasks[1]
    whitemask = anatomicmasks[2]
    csfmask = anatomicmasks[3]

    # do spatial filtering if requested
    if theinputdata.filetype == "nifti":
        unfiltmeanvalue = np.mean(
            theinputdata.byvoxel(),
            axis=1,
        )
    optiondict["gausssigma"] = theinputdata.smooth(
        optiondict["gausssigma"],
        brainmask=brainmask,
        graymask=graymask,
        whitemask=whitemask,
        premask=optiondict["premask"],
        premasktissueonly=optiondict["premasktissueonly"],
        showprogressbar=optiondict["showprogressbar"],
    )
    if optiondict["gausssigma"] > 0.0:
        TimingLGR.info("End 3D smoothing")

    # Reshape the data and trim to a time range, if specified.  Check for special case of no trimming to save RAM
    fmri_data = theinputdata.byvoxel()
    LGR.debug(f"{fmri_data.shape=}")

    # detect zero mean data
    if not optiondict["dataiszeromean"]:
        # check anyway
        optiondict["dataiszeromean"] = checkforzeromean(fmri_data)

    if optiondict["dataiszeromean"]:
        LGR.warning(
            "WARNING: dataset is zero mean - forcing variance masking and no refine prenormalization. "
            "Consider specifying a global mean and correlation mask."
        )
        optiondict["refineprenorm"] = "None"

    # reformat the anatomic masks, if they exist
    if brainmask is None:
        invbrainmask = None

        internalbrainmask = None
        internalinvbrainmask = None
    else:
        invbrainmask = 1 - brainmask
        internalbrainmask = brainmask.reshape((numspatiallocs))
        internalinvbrainmask = invbrainmask.reshape((numspatiallocs))

    # read in the optional masks
    tide_util.logmem("before setting masks")

    internalinitregressorincludemask, internalinitregressorexcludemask, dummy = (
        tide_mask.getmaskset(
            "global mean",
            optiondict["initregressorincludename"],
            optiondict["initregressorincludevals"],
            optiondict["initregressorexcludename"],
            optiondict["initregressorexcludevals"],
            theinputdata.nim_hdr,
            numspatiallocs,
            istext=(theinputdata.filetype == "text"),
            tolerance=optiondict["spatialtolerance"],
            debug=optiondict["debug"],
        )
    )
    # exclude anything the user excluded OR that is outside the brain
    internalinitregressorexcludemask = tide_mask.unionmasks(
        internalinitregressorexcludemask, internalinvbrainmask
    )
    if theinputdata.spatial_valid_mask is not None:
        if internalinitregressorincludemask is None:
            internalinitregressorincludemask = theinputdata.spatial_valid_mask.astype(np.uint16)
        else:
            internalinitregressorincludemask *= theinputdata.spatial_valid_mask

    internalrefineincludemask, internalrefineexcludemask, dummy = tide_mask.getmaskset(
        "refine",
        optiondict["refineincludename"],
        optiondict["refineincludevals"],
        optiondict["refineexcludename"],
        optiondict["refineexcludevals"],
        theinputdata.nim_hdr,
        numspatiallocs,
        istext=(theinputdata.filetype == "text"),
        tolerance=optiondict["spatialtolerance"],
        debug=optiondict["debug"],
    )
    # exclude anything the user excluded OR that is outside the brain
    internalrefineexcludemask = tide_mask.unionmasks(
        internalrefineexcludemask, internalinvbrainmask
    )

    internaloffsetincludemask, internaloffsetexcludemask, dummy = tide_mask.getmaskset(
        "offset",
        optiondict["offsetincludename"],
        optiondict["offsetincludevals"],
        optiondict["offsetexcludename"],
        optiondict["offsetexcludevals"],
        theinputdata.nim_hdr,
        numspatiallocs,
        istext=(theinputdata.filetype == "text"),
        tolerance=optiondict["spatialtolerance"],
        debug=optiondict["debug"],
    )
    # exclude anything the user excluded OR that is outside the brain
    internaloffsetexcludemask = tide_mask.unionmasks(
        internaloffsetexcludemask, internalinvbrainmask
    )
    tide_util.logmem("after setting masks")

    # read or make a mask of where to calculate the correlations
    tide_util.logmem("before selecting valid voxels")
    threshval = tide_stats.getfracvals(fmri_data[:, :], [0.98])[0] / 25.0
    LGR.debug("constructing correlation mask")
    if optiondict["corrmaskincludename"] is not None:
        thecorrmask = tide_mask.readamask(
            optiondict["corrmaskincludename"],
            theinputdata.nim_hdr,
            xsize,
            istext=(theinputdata.filetype == "text"),
            valslist=optiondict["corrmaskincludevals"],
            maskname="correlation",
            tolerance=optiondict["spatialtolerance"],
            debug=optiondict["debug"],
        )

        corrmask = np.uint16(np.where(thecorrmask > 0, 1, 0).reshape(numspatiallocs))

        # last line sanity check - if data is 0 over all time in a voxel, force corrmask to zero.
        datarange = np.max(fmri_data, axis=1) - np.min(fmri_data, axis=1)
        if theinputdata.filetype == "text":
            tide_io.writenpvecs(
                datarange.reshape((numspatiallocs)),
                f"{outputname}_motionr2.txt",
            )
        elif theinputdata.filetype == "zarr":
            tide_io.savemaplist(
                outputname,
                [(datarange, "datarange", "map", None, "Temporal data range")],
                None,
                nativespaceshape,
                theinputdata.copyheader(numtimepoints=1),
                bidsbasedict,
                filetype="zarr",
            )
        else:
            savename = f"{outputname}_desc-datarange"
            tide_io.savetonifti(
                datarange.reshape((xsize, ysize, numslices)),
                theinputdata.nim_hdr,
                savename,
            )
        corrmask[np.where(datarange == 0)] = 0.0
    else:
        # check to see if the data has been demeaned
        if theinputdata.filetype != "nifti":
            corrmask = np.ones_like(theinputdata.byvoxel()[:, 0], np.uint)
        else:
            if not optiondict["dataiszeromean"]:
                LGR.verbose("generating correlation mask from mean image")
                corrmask = np.uint16(
                    tide_mask.makeepimask(theinputdata.nim).dataobj.reshape(numspatiallocs)
                )
            else:
                LGR.verbose("generating correlation mask from std image")
                corrmask = np.uint16(
                    tide_stats.makemask(
                        np.std(fmri_data, axis=1), threshpct=optiondict["corrmaskthreshpct"]
                    )
                )
        if internalbrainmask is not None:
            corrmask = internalbrainmask
    if theinputdata.spatial_valid_mask is not None:
        corrmask *= theinputdata.spatial_valid_mask
        corrmask *= np.any(fmri_data != 0, axis=1)
    if tide_stats.getmasksize(corrmask) == 0:
        raise ValueError("ERROR: there are no voxels in the correlation mask - exiting")

    optiondict["corrmasksize"] = tide_stats.getmasksize(corrmask)
    if internalrefineincludemask is not None:
        if internalrefineexcludemask is not None:
            if (
                tide_stats.getmasksize(
                    corrmask * internalrefineincludemask * (1 - internalrefineexcludemask)
                )
                == 0
            ):
                raise ValueError(
                    "ERROR: the refine include and exclude masks not leave any voxels in the corrmask - exiting"
                )
        else:
            if tide_stats.getmasksize(corrmask * internalrefineincludemask) == 0:
                raise ValueError(
                    "ERROR: the refine include mask does not leave any voxels in the corrmask - exiting"
                )
    else:
        if internalrefineexcludemask is not None:
            if tide_stats.getmasksize(corrmask * (1 - internalrefineexcludemask)) == 0:
                raise ValueError(
                    "ERROR: the refine exclude mask does not leave any voxels in the corrmask - exiting"
                )

    if optiondict["nothresh"]:
        corrmask *= 0
        corrmask += 1
        threshval = -10000000.0
        if theinputdata.spatial_valid_mask is not None:
            corrmask *= theinputdata.spatial_valid_mask
    theheader = theinputdata.copyheader(numtimepoints=1)
    if theinputdata.filetype == "nifti":
        savename = f"{outputname}_desc-processed_mask"
        tide_io.savetonifti(corrmask.reshape(xsize, ysize, numslices), theheader, savename)
    elif theinputdata.filetype == "zarr":
        tide_io.savemaplist(
            outputname,
            [(corrmask, "processed", "mask", None, "Pixels used for analysis")],
            None,
            nativespaceshape,
            theheader,
            bidsbasedict,
            filetype="zarr",
        )

    LGR.verbose(f"image threshval = {threshval:.2f}")
    validvoxels = np.where(corrmask > 0)[0]
    if optiondict["debug"]:
        print(f"{validvoxels.shape=}")
        np.savetxt(f"{outputname}_validvoxels.txt", validvoxels)
    numvalidspatiallocs = np.shape(validvoxels)[0]
    LGR.debug(f"validvoxels shape = {numvalidspatiallocs}")
    theinputdata.setvalidvoxels(validvoxels)
    fmri_data_valid = theinputdata.validdata() + 0.0
    sliceoffsets = getvalidsliceoffsets(
        optiondict["slicetimes"],
        fmritr,
        optiondict["slicetimesareinseconds"],
        theinputdata.nim_hdr,
        (xsize, ysize, numslices),
        validvoxels,
    )
    LGR.verbose(
        f"original size = {np.shape(fmri_data)}, trimmed size = {np.shape(fmri_data_valid)}"
    )

    if internalrefineincludemask is not None:
        internalrefineincludemask_valid = 1.0 * internalrefineincludemask[validvoxels]
        del internalrefineincludemask
        LGR.debug(
            "internalrefineincludemask_valid has size: " f"{internalrefineincludemask_valid.size}"
        )
    else:
        internalrefineincludemask_valid = None
    if internalrefineexcludemask is not None:
        internalrefineexcludemask_valid = 1.0 * internalrefineexcludemask[validvoxels]
        del internalrefineexcludemask
        LGR.debug(
            "internalrefineexcludemask_valid has size: " f"{internalrefineexcludemask_valid.size}"
        )
    else:
        internalrefineexcludemask_valid = None

    if internaloffsetincludemask is not None:
        internaloffsetincludemask_valid = 1.0 * internaloffsetincludemask[validvoxels]
        del internaloffsetincludemask
        LGR.debug(
            "internaloffsetincludemask_valid has size: " f"{internaloffsetincludemask_valid.size}"
        )
    else:
        internaloffsetincludemask_valid = None
    if internaloffsetexcludemask is not None:
        internaloffsetexcludemask_valid = 1.0 * internaloffsetexcludemask[validvoxels]
        del internaloffsetexcludemask
        LGR.debug(
            "internaloffsetexcludemask_valid has size: " f"{internaloffsetexcludemask_valid.size}"
        )
    else:
        internaloffsetexcludemask_valid = None
    tide_util.logmem("after selecting valid voxels")

    # move fmri_data_valid into shared memory
    fmri_data_valid_shm = None
    if optiondict["sharedmem"]:
        LGR.info("moving fmri data to shared memory")
        TimingLGR.verbose("Start moving fmri_data to shared memory")
        fmri_data_valid, fmri_data_valid_shm = tide_util.numpy2shared(
            fmri_data_valid, rt_floattype, name=f"fmri_data_valid_{optiondict['pid']}"
        )
        TimingLGR.verbose("End moving fmri_data to shared memory")

    # read in any motion and/or other confound regressors here
    confound_blocks = []
    mergedregressorlabels = []
    if optiondict["motionfilename"] is not None:
        LGR.info("preparing motion regressors")
        TimingLGR.verbose("Motion filtering start")
        motionregressors, motionregressorlabels = tide_fit.calcexpandedregressors(
            tide_io.readmotion(
                optiondict["motionfilename"], tr=fmritr, colspec=optiondict["motionfilecolspec"]
            ),
            labels=["xtrans", "ytrans", "ztrans", "xrot", "yrot", "zrot"],
            deriv=optiondict["mot_deriv"],
            order=optiondict["mot_power"],
        )
        confound_blocks.append(motionregressors)
        mergedregressorlabels.extend(motionregressorlabels)

    if optiondict["confoundfilespec"] is not None:
        LGR.info("preparing confound regressors")
        confoundregressors, confoundregressorlabels = tide_fit.calcexpandedregressors(
            tide_io.readconfounds(optiondict["confoundfilespec"]),
            deriv=optiondict["confound_deriv"],
            order=optiondict["confound_power"],
        )
        confound_blocks.append(confoundregressors)
        mergedregressorlabels.extend(confoundregressorlabels)

    if confound_blocks:
        LGR.info("Doing confound filtering")
        TimingLGR.verbose("Confound filtering start")
        if len(confound_blocks) == 1:
            mergedregressors = confound_blocks[0]
        else:
            mergedregressors = np.concatenate(confound_blocks, axis=0)
        tide_io.writebidstsv(
            f"{outputname}_desc-expandedconfounds_timeseries",
            mergedregressors,
            1.0 / fmritr,
            columns=mergedregressorlabels,
            extraheaderinfo={
                "Description": "The expanded (via derivatives and powers) set of confound regressors used for prefiltering the data"
            },
            append=False,
        )

        if optiondict["debug"]:
            print(f"{mergedregressors.shape=}")
            print(f"{mergedregressorlabels}")
            print(f"{fmri_data_valid.shape=}")
            print(f"{fmritr=}")
            print(f"{validstart=}")
            print(f"{validend=}")
        # keep the unprocessed regressors so data reread for the final sLFO filter can be
        # cleaned the same way
        rawconfoundregressors = mergedregressors
        rawconfoundregressorlabels = list(mergedregressorlabels)
        (
            mergedregressors,
            mergedregressorlabels,
            fmri_data_valid,
            confoundr2,
        ) = regressconfounds(
            rawconfoundregressors,
            rawconfoundregressorlabels,
            fmri_data_valid,
            fmritr,
            validstart,
            validend,
            optiondict,
        )
        if confoundr2 is None:
            print("There are no nonzero confound regressors - exiting")
            sys.exit()

        TimingLGR.info(
            "Confound filtering end",
            {
                "message2": fmri_data_valid.shape[0],
                "message3": "voxels",
            },
        )
        # save the confound filter R2 map
        theheader = theinputdata.copyheader(numtimepoints=1)
        maplist = [
            (confoundr2, "confoundfilterR2", "map", None, "R2 of the motion/confound regression"),
        ]
        tide_io.savemaplist(
            outputname,
            maplist,
            validvoxels,
            nativespaceshape,
            theheader,
            bidsbasedict,
            filetype=theinputdata.filetype,
            rt_floattype=rt_floattype,
            cifti_hdr=theinputdata.cifti_hdr,
        )
        tide_stats.makeandsavehistogram(
            confoundr2,
            optiondict["histlen"],
            0,
            outputname + "_desc-confoundfilterR2_hist",
            displaytitle="Histogram of confound filter R2 values",
            refine=False,
            dictvarname="confoundR2hist",
            thedict=optiondict,
        )

        tide_io.writebidstsv(
            f"{outputname}_desc-preprocessedconfounds_timeseries",
            mergedregressors,
            1.0 / fmritr,
            columns=mergedregressorlabels,
            extraheaderinfo={
                "Description": "The preprocessed (normalized, filtered, orthogonalized) set of expanded confound regressors used for prefiltering the data"
            },
            append=False,
        )
        tide_util.logmem("after confound sLFO filter")

        if optiondict["saveconfoundfiltered"]:
            theheader = theinputdata.copyheader(numtimepoints=validtimepoints, tr=fmritr)
            maplist = [
                (
                    fmri_data_valid,
                    "confoundfilterCleaned",
                    "bold",
                    None,
                    "fMRI data after motion/confound regression",
                ),
            ]
            tide_io.savemaplist(
                outputname,
                maplist,
                validvoxels,
                theinputdata.nativefmrishape,
                theheader,
                bidsbasedict,
                filetype=theinputdata.filetype,
                rt_floattype=rt_floattype,
                cifti_hdr=theinputdata.cifti_hdr,
            )

    # the processed confound regressors, on the valid time axis, so that the regional
    # timecourses below come from the same confound-cleaned data as fmri_data_valid
    if confound_blocks:
        regionalconfounds = mergedregressors
    else:
        regionalconfounds = None

    # get rid of memory we aren't using
    tide_util.logmem("before purging full sized fmri data")
    meanvalue = np.mean(
        theinputdata.byvoxel(),
        axis=1,
    )
    stddevvalue = np.std(
        theinputdata.byvoxel(),
        axis=1,
    )
    covvalue = np.divide(
        stddevvalue, meanvalue, out=np.zeros_like(stddevvalue), where=meanvalue > 0.0
    )
    covvalue *= corrmask

    if optiondict["territorymapname"] is not None:
        # read in the territory map
        (
            template_img,
            template_data,
            template_hdr,
            templatedims,
            templatesizes,
        ) = tide_io.readfromnifti(optiondict["territorymapname"])
        print("checking territory map dimensions")
        if not tide_io.checkspacematch(theinputdata.nim_hdr, template_hdr):
            print("territory file does not match spatial coverage of input fmri file")
            sys.exit()
        templatevoxels = np.reshape(template_data, numspatiallocs).astype(int)

        # get the territory names
        numregions = np.max(templatevoxels)
        regionlist = [x for x in range(1, numregions + 1)]
        if optiondict["territorylabels"] is None:
            regionlabels = []
            numdigits = int(np.log10(numregions)) + 1
            for regnum in range(1, numregions + 1):
                regionlabels.append(f"region_{str(regnum).zfill(numdigits)}")
        else:
            regionlabels = tide_io.readlabels(optiondict["territorylabels"])
            if len(regionlabels) != numregions:
                print(
                    f"Error: number of labels in label file ({len(regionlabels)}) does not match the number of regions in the template ({numregions})."
                )
                sys.exit()
        if optiondict["debug"]:
            print(f"Region list: {regionlist}")
            print(f"Region labels: {regionlabels}")

        # extract timecourses and write them to a file
        territorytimecourses = tide_atlasaverage.get4Dtimecourses(
            regionlist,
            fmri_data,
            corrmask,
            templatevoxels,
            normmethod="none",
            summarymethod="mean",
            debug=optiondict["debug"],
        )
        if regionalconfounds is not None:
            # each territory timecourse is a plain mean of demeaned voxels, so removing
            # the confounds from it equals averaging the confound-cleaned voxels
            territorytimecourses = tide_fit.removeconfounds(
                territorytimecourses, regionalconfounds
            )
        tide_io.writebidstsv(
            f"{outputname}_desc-territory_timeseries",
            territorytimecourses,
            1.0 / fmritr,
            columns=regionlabels,
            extraheaderinfo={
                "Description": "Territory timecourses after spatial smoothing and confound filtering."
            },
        )

    ####################################################
    #  Get the moving regressor from somewhere
    ####################################################
    # calculate the global mean whether we intend to use it or not, before deleting full fmri_data array
    meanfreq = 1.0 / fmritr
    meanperiod = 1.0 * fmritr
    meanstarttime = 0.0
    if theinputdata.filetype == "zarr":
        meanstarttime = -(theinputdata.toffset + validstart * fmritr)
    meanvec, meanmask = tide_mask.saveregionaltimeseries(
        "initial regressor",
        "startregressormask",
        fmri_data,
        internalinitregressorincludemask,
        meanfreq,
        outputname,
        initfile=True,
        signalgenmethod=optiondict["initregressorsignalmethod"],
        pcacomponents=optiondict["initregressorpcacomponents"],
        excludemask=internalinitregressorexcludemask,
        confounds=regionalconfounds,
        filedesc="regionalprefilter",
        extrainfo="prior to sLFO removal",
        suffix="_LFO",
        filter=theprefilter,
        debug=optiondict["debug"],
    )

    if brainmask is not None:
        brainvec, dummy = tide_mask.saveregionaltimeseries(
            "whole brain",
            "brain",
            fmri_data,
            internalbrainmask,
            meanfreq,
            outputname,
            confounds=regionalconfounds,
            filedesc="regionalprefilter",
            extrainfo="prior to sLFO removal",
            suffix="_LFO",
            filter=theprefilter,
            debug=optiondict["debug"],
        )

    if graymask is None:
        internalgraymask = None
    else:
        internalgraymask = graymask.reshape((numspatiallocs))
        grayvec, dummy = tide_mask.saveregionaltimeseries(
            "gray matter",
            "GM",
            fmri_data,
            internalgraymask,
            meanfreq,
            outputname,
            excludemask=internalinvbrainmask,
            confounds=regionalconfounds,
            filedesc="regionalprefilter",
            extrainfo="prior to sLFO removal",
            suffix="_LFO",
            filter=theprefilter,
            debug=optiondict["debug"],
        )

    if whitemask is None:
        internalwhitemask = None
    else:
        internalwhitemask = whitemask.reshape((numspatiallocs))
        whitevec, dummy = tide_mask.saveregionaltimeseries(
            "white matter",
            "WM",
            fmri_data,
            internalwhitemask,
            meanfreq,
            outputname,
            excludemask=internalinvbrainmask,
            confounds=regionalconfounds,
            filedesc="regionalprefilter",
            extrainfo="prior to sLFO removal",
            suffix="_LFO",
            filter=theprefilter,
            debug=optiondict["debug"],
        )

    if csfmask is None:
        internalcsfmask = None
    else:
        internalcsfmask = csfmask.reshape((numspatiallocs))
        csfvec, dummy = tide_mask.saveregionaltimeseries(
            "CSF",
            "CSF",
            fmri_data,
            internalcsfmask,
            meanfreq,
            outputname,
            excludemask=internalinvbrainmask,
            confounds=regionalconfounds,
            filedesc="regionalprefilter",
            extrainfo="prior to sLFO removal",
            suffix="_LFO",
            filter=theprefilter,
            debug=optiondict["debug"],
        )

    # get rid of more memory we aren't using
    theinputdata.unload()
    uncollected = gc.collect()
    if uncollected != 0:
        print(f"garbage collected - unable to collect {uncollected} objects")
    else:
        print("garbage collected")

    tide_util.logmem("after purging full sized fmri data")

    # read in the timecourse to resample, if specified
    TimingLGR.info("Start of reference prep")
    if regressorfilename is None:
        LGR.info("no regressor file specified - will use the global mean regressor")
        optiondict["useinitregressorref"] = True
    else:
        optiondict["useinitregressorref"] = False

    # now set the regressor that we'll use
    if optiondict["useinitregressorref"]:
        LGR.verbose("using global mean as probe regressor")
        inputfreq = meanfreq
        inputperiod = meanperiod
        inputstarttime = meanstarttime
        inputvec = meanvec

        # save the meanmask
        theheader = theinputdata.copyheader(numtimepoints=1)
        masklist = [
            (meanmask, "initregressor", "mask", None, "Voxels used to calculate initial regressor")
        ]
        tide_io.savemaplist(
            outputname,
            masklist,
            None,
            nativespaceshape,
            theheader,
            bidsbasedict,
            filetype=theinputdata.filetype,
            rt_floattype=rt_floattype,
            cifti_hdr=theinputdata.cifti_hdr,
        )
        optiondict["preprocskip"] = 0
    else:
        LGR.info(f"using externally supplied probe regressor {regressorfilename}")
        (
            fileinputfreq,
            filestarttime,
            dummy,
            inputvec,
            dummy,
            dummy,
        ) = tide_io.readvectorsfromtextfile(regressorfilename, onecol=True)
        inputfreq = optiondict["inputfreq"]
        inputstarttime = getregressorstarttime(optiondict["inputstarttime"], filestarttime)
        if not optiondict["inputfreq_nondefault"]:
            # user did not set inputfreq on the command line
            if fileinputfreq is not None:
                inputfreq = fileinputfreq
            else:
                LGR.warning(f"no regressor frequency specified - defaulting to {inputfreq} (1/tr)")
        inputperiod = 1.0 / inputfreq
    numreference = len(inputvec)
    optiondict["inputfreq"] = inputfreq
    optiondict["inputstarttime"] = inputstarttime
    LGR.debug(
        "Regressor start time, end time, and step: {:.3f}, {:.3f}, {:.3f}".format(
            -inputstarttime, -inputstarttime + numreference * inputperiod, inputperiod
        )
    )
    LGR.verbose("Input vector")
    LGR.verbose(f"length: {len(inputvec)}")
    LGR.verbose(f"input freq: {inputfreq:.2f}")
    LGR.verbose(f"input start time: {inputstarttime:.3f}")

    if not optiondict["useinitregressorref"]:
        synctime = computesynctime(meanvec, meanfreq, inputvec, inputfreq, inputstarttime)
        if optiondict["autosync"]:
            setautosyncoffset(optiondict, synctime)
    else:
        synctime = 0.0
    LGR.info(f"synctime is {synctime}")

    reference_x = regressortimeaxis(
        numreference, inputperiod, inputstarttime, optiondict["offsettime"]
    )
    LGR.info(f"total probe regressor offset is {inputstarttime - optiondict['offsettime']}")

    # Print out initial information
    LGR.verbose(f"there are {numreference} points in the original regressor")
    LGR.verbose(f"the timepoint spacing is {1.0 / inputfreq}")
    LGR.verbose(f"the input timecourse start time is {inputstarttime}")

    # generate the time axes
    fmrifreq = 1.0 / fmritr
    optiondict["fmrifreq"] = fmrifreq
    skiptime = fmritr * (optiondict["preprocskip"])
    if theinputdata.filetype == "zarr":
        skiptime += theinputdata.toffset + validstart * fmritr
    LGR.debug(f"first fMRI point is at {skiptime} seconds relative to time origin")
    initial_fmri_x = (
        np.linspace(0.0, validtimepoints * fmritr, num=validtimepoints, endpoint=False) + skiptime
    )
    os_fmri_x = (
        np.arange(
            0.0,
            validtimepoints * optiondict["oversampfactor"] - (optiondict["oversampfactor"] - 1),
        )
        * oversamptr
        + skiptime
    )

    LGR.verbose(f"os_fmri_x dim-0 shape: {np.shape(os_fmri_x)[0]}")
    LGR.verbose(f"initial_fmri_x dim-0 shape: {np.shape(initial_fmri_x)[0]}")

    # generate the comparison regressor from the input timecourse
    # correct the output time points
    # check for extrapolation
    if os_fmri_x[0] < reference_x[0]:
        LGR.warning(
            f"WARNING: extrapolating {os_fmri_x[0] - reference_x[0]} "
            "seconds of data at beginning of timecourse"
        )
    if os_fmri_x[-1] > reference_x[-1]:
        LGR.warning(
            f"WARNING: extrapolating {os_fmri_x[-1] - reference_x[-1]} "
            "seconds of data at end of timecourse"
        )

    # invert the regressor if necessary
    if optiondict["invertregressor"]:
        invertfac = -1.0
    else:
        invertfac = 1.0

    # detrend the regressor if necessary
    if optiondict["detrendorder"] > 0:
        reference_y = invertfac * tide_fit.detrend(
            inputvec[0:numreference],
            order=optiondict["detrendorder"],
            demean=optiondict["dodemean"],
        )
    else:
        reference_y = invertfac * (inputvec[0:numreference] - np.mean(inputvec[0:numreference]))

    # write out the reference regressor prior to filtering
    tide_io.writebidstsv(
        f"{outputname}_desc-initialmovingregressor_timeseries",
        reference_y,
        inputfreq,
        starttime=-inputstarttime,
        columns=["prefilt"],
        extraheaderinfo={
            "Description": "The raw and filtered initial probe regressor, at the original sampling resolution"
        },
        append=False,
    )

    # band limit the regressor if that is needed
    LGR.info(f"filtering to {theprefilter.gettype()} band")
    (
        optiondict["lowerstop"],
        optiondict["lowerpass"],
        optiondict["upperpass"],
        optiondict["upperstop"],
    ) = theprefilter.getfreqs()
    reference_y_classfilter = theprefilter.apply(inputfreq, reference_y)
    if optiondict["negativegradregressor"]:
        reference_y = -np.gradient(reference_y_classfilter)
    else:
        reference_y = reference_y_classfilter

    # write out the reference regressor used
    tide_io.writebidstsv(
        f"{outputname}_desc-initialmovingregressor_timeseries",
        tide_math.stdnormalize(reference_y),
        inputfreq,
        starttime=-inputstarttime,
        columns=["postfilt"],
        extraheaderinfo={
            "Description": "The raw and filtered initial probe regressor, at the original sampling resolution"
        },
        append=True,
    )

    # filter the input data for antialiasing
    if optiondict["antialias"]:
        LGR.debug("applying trapezoidal antialiasing filter")
        reference_y_filt = tide_filt.dolptransfuncfilt(
            inputfreq,
            reference_y,
            upperpass=(0.25 * fmrifreq),
            upperstop=(0.5 * fmrifreq),
            padlen=int(inputfreq * optiondict["padseconds"]),
            debug=optiondict["debug"],
        )
        reference_y = (reference_y_filt.real).astype(rt_floattype)

    warnings.filterwarnings("ignore", "Casting*")

    if optiondict["fakerun"]:
        return

    # generate the resampled reference regressors
    oversampfreq = optiondict["oversampfactor"] / fmritr
    if optiondict["detrendorder"] > 0:
        resampnonosref_y = tide_fit.detrend(
            tide_resample.doresample(
                reference_x,
                reference_y,
                initial_fmri_x,
                padlen=int((1.0 / fmritr) * optiondict["padseconds"]),
                method=optiondict["interptype"],
                debug=optiondict["debug"],
            ),
            order=optiondict["detrendorder"],
            demean=optiondict["dodemean"],
        )
        resampref_y = tide_fit.detrend(
            tide_resample.doresample(
                reference_x,
                reference_y,
                os_fmri_x,
                padlen=int(oversampfreq * optiondict["padseconds"]),
                method=optiondict["interptype"],
                debug=optiondict["debug"],
            ),
            order=optiondict["detrendorder"],
            demean=optiondict["dodemean"],
        )
    else:
        resampnonosref_y = tide_resample.doresample(
            reference_x,
            reference_y,
            initial_fmri_x,
            padlen=int((1.0 / fmritr) * optiondict["padseconds"]),
            method=optiondict["interptype"],
        )
        resampref_y = tide_resample.doresample(
            reference_x,
            reference_y,
            os_fmri_x,
            padlen=int(oversampfreq * optiondict["padseconds"]),
            method=optiondict["interptype"],
        )

    LGR.debug(
        f"{len(os_fmri_x)} "
        f"{len(resampref_y)} "
        f"{len(initial_fmri_x)} "
        f"{len(resampnonosref_y)}"
    )
    previousnormoutputdata = resampnonosref_y + 0.0

    # save the factor used to normalize the input regressor
    optiondict["initialmovingregressornormfac"] = np.std(resampnonosref_y)

    # prepare the temporal masks, on the time axes of the regressors they multiply
    tmask_y, tmaskos_y = maketemporalmasks(
        optiondict["tincludemaskname"],
        optiondict["texcludemaskname"],
        initial_fmri_x,
        os_fmri_x,
    )
    if tmask_y is not None:
        if optiondict["debug"]:
            print("after posterizing temporal mask")
            print(tmask_y)
        # bidsify
        tide_io.writebidstsv(
            f"{outputname}_desc-temporalmask_timeseries",
            tmask_y,
            fmrifreq,
            starttime=0.0,
            columns=["initial"],
            extraheaderinfo={"Description": "The temporal mask used on the probe regressor"},
            append=False,
        )
        resampnonosref_y *= tmask_y
        thefit, R2val = tide_fit.mlregress(tmask_y, resampnonosref_y)
        resampnonosref_y -= thefit[0, 1] * tmask_y
        resampref_y *= tmaskos_y
        thefit, R2val = tide_fit.mlregress(tmaskos_y, resampref_y)
        resampref_y -= thefit[0, 1] * tmaskos_y

    # construct refine temporal masks here
    optiondict["windowedrefinemasks"] = None

    (
        optiondict["kurtosis_reference_pass1"],
        optiondict["kurtosisz_reference_pass1"],
        optiondict["kurtosisp_reference_pass1"],
    ) = tide_stats.kurtosisstats(resampref_y)
    (
        optiondict["skewness_reference_pass1"],
        optiondict["skewnessz_reference_pass1"],
        optiondict["skewnessp_reference_pass1"],
    ) = tide_stats.skewnessstats(resampref_y)
    tide_io.writebidstsv(
        f"{outputname}_desc-movingregressor_timeseries",
        tide_math.stdnormalize(resampnonosref_y),
        1.0 / fmritr,
        columns=["pass1"],
        extraheaderinfo={
            "Description": "The probe regressor used in each pass, at the time resolution of the data"
        },
        append=False,
    )
    tide_io.writebidstsv(
        f"{outputname}_desc-oversampledmovingregressor_timeseries",
        tide_math.stdnormalize(resampref_y),
        oversampfreq,
        columns=["pass1_initial"],
        extraheaderinfo={
            "Description": "The probe regressor used in each pass, at the time resolution used for calculating the similarity function"
        },
        append=False,
    )
    TimingLGR.info("End of reference prep")

    corrtr = oversamptr
    LGR.verbose(f"corrtr={corrtr}")

    ####################################################
    #  Set up for the delay finding/refinement passes
    ####################################################
    # initialize the Correlator
    if optiondict["baselinecutoff"] < 0.0:
        optiondict["baselinecutoff"] = (optiondict["lagmax"] - optiondict["lagmin"]) / 2.0
        print(f"set baselinecutoff to {optiondict['baselinecutoff']}")
    if optiondict["baselinecutoff"] > 0.0:
        baselinefilter = tide_filt.NoncausalFilter(filtertype="arb")
        baselinefilter.setfreqs(
            1.0 / optiondict["baselinecutoff"], 1.0 / optiondict["baselinecutoff"], -1.0, -1.0
        )
    else:
        baselinefilter = None
    theCorrelator = tide_simFuncClasses.Correlator(
        Fs=oversampfreq,
        ncprefilter=theprefilter,
        negativegradient=optiondict["negativegradient"],
        detrendorder=optiondict["detrendorder"],
        baselinefilter=baselinefilter,
        filterinputdata=optiondict["filterinputdata"],
        windowfunc=optiondict["windowfunc"],
        corrweighting=optiondict["corrweighting"],
        corrpadding=optiondict["corrpadding"],
        debug=optiondict["debug"],
    )
    if optiondict["debug"]:
        print(
            f"calling setreftc during initialization with length {optiondict['oversampfactor'] * validtimepoints}"
        )
    theCorrelator.setreftc(
        np.zeros((optiondict["oversampfactor"] * validtimepoints), dtype=np.float64)
    )
    corrorigin = theCorrelator.similarityfuncorigin
    dummy, corrscale, dummy = theCorrelator.getfunction(trim=False)

    lagmininpts = int(np.floor(-optiondict["lagmin"] / corrtr))
    lagmaxinpts = int(np.ceil((optiondict["lagmax"] / corrtr)))

    if (lagmaxinpts + lagmininpts) < 3:
        raise ValueError(
            "correlation search range is too narrow - decrease lagmin, increase lagmax, or increase oversample factor"
        )

    theCorrelator.setlimits(lagmininpts, lagmaxinpts)
    dummy, trimmedcorrscale, dummy = theCorrelator.getfunction()

    # initialize the MutualInformationator
    theMutualInformationator = tide_simFuncClasses.MutualInformationator(
        Fs=oversampfreq,
        smoothingtime=optiondict["smoothingtime"],
        ncprefilter=theprefilter,
        negativegradient=optiondict["negativegradient"],
        detrendorder=optiondict["detrendorder"],
        filterinputdata=optiondict["filterinputdata"],
        windowfunc=optiondict["windowfunc"],
        madnorm=False,
        lagmininpts=lagmininpts,
        lagmaxinpts=lagmaxinpts,
        debug=optiondict["debug"],
    )
    theMutualInformationator.setreftc(
        np.zeros((optiondict["oversampfactor"] * validtimepoints), dtype=np.float64)
    )
    dummy, miscale, dummy = theMutualInformationator.getfunction(trim=False)
    nummilags = theMutualInformationator.similarityfunclen
    theMutualInformationator.setlimits(lagmininpts, lagmaxinpts)
    dummy, trimmedmiscale, dummy = theMutualInformationator.getfunction()

    LGR.verbose(f"trimmedcorrscale length: {len(trimmedcorrscale)}")
    LGR.verbose(f"trimmedmiscale length: {len(trimmedmiscale)} {nummilags}")
    LGR.verbose(f"corrorigin at point {corrorigin} {corrscale[corrorigin]}")
    LGR.verbose(
        f"corr range from {corrorigin - lagmininpts} ({corrscale[corrorigin - lagmininpts]}) "
        f"to {corrorigin + lagmaxinpts} ({corrscale[corrorigin + lagmaxinpts]})"
    )

    if optiondict["savecorrtimes"]:
        # bidsify
        tide_io.writebidstsv(
            f"{outputname}_desc-trimmedcorrtimes_timeseries",
            trimmedcorrscale,
            1.0,
            starttime=0.0,
            columns=["corrtimes"],
            extraheaderinfo={"Description": "Trimmed correlation time axis"},
            append=False,
        )
        tide_io.writebidstsv(
            f"{outputname}_desc-trimmedmitimes_timeseries",
            trimmedmiscale,
            1.0,
            starttime=0.0,
            columns=["mitimes"],
            extraheaderinfo={"Description": "Trimmed cross mutual information time axis"},
            append=False,
        )
        tide_io.writebidstsv(
            f"{outputname}_desc-corrtimes_timeseries",
            corrscale,
            1.0,
            starttime=0.0,
            columns=["corrtimes"],
            extraheaderinfo={"Description": "Correlation time axis"},
            append=False,
        )
        tide_io.writebidstsv(
            f"{outputname}_desc-mitimes_timeseries",
            miscale,
            1.0,
            starttime=0.0,
            columns=["mitimes"],
            extraheaderinfo={"Description": "Cross mutual information time axis"},
            append=False,
        )

    # prepare for fast resampling
    optiondict["fastresamplerpadtime"] = (
        max((-optiondict["lagmin"], optiondict["lagmax"]))
        + optiondict["padseconds"]
        + np.abs(optiondict["offsettime"])
    )
    numpadtrs = int(optiondict["fastresamplerpadtime"] // fmritr)
    optiondict["fastresamplerpadtime"] = fmritr * numpadtrs
    LGR.info(f"setting up fast resampling with padtime = {optiondict['fastresamplerpadtime']}")

    genlagtc = tide_resample.FastResampler(
        reference_x, reference_y, padtime=optiondict["fastresamplerpadtime"]
    )
    genlagtc.save(f"{outputname}_desc-lagtcgenerator_timeseries")
    if optiondict["debug"]:
        genlagtc.info()
    totalpadlen = validtimepoints + 2 * numpadtrs
    paddedinitial_fmri_x = (
        np.linspace(0.0, totalpadlen * fmritr, num=totalpadlen, endpoint=False)
        + skiptime
        - fmritr * numpadtrs
    )

    # allocate all the data arrays
    tide_util.logmem("before main array allocation")
    internalspaceshape = numspatiallocs
    internalvalidspaceshape = numvalidspatiallocs
    meanval = np.zeros(internalvalidspaceshape, dtype=rt_floattype)
    lagtimes = np.zeros(internalvalidspaceshape, dtype=rt_floattype)
    lagstrengths = np.zeros(internalvalidspaceshape, dtype=rt_floattype)
    lagsigma = np.zeros(internalvalidspaceshape, dtype=rt_floattype)
    fitmask = np.zeros(internalvalidspaceshape, dtype="uint16")
    failreason = np.zeros(internalvalidspaceshape, dtype="uint32")
    R2 = np.zeros(internalvalidspaceshape, dtype=rt_floattype)
    outmaparray = np.zeros((internalspaceshape), dtype=rt_floattype)
    tide_util.logmem("after main array allocation")

    if optiondict["similaritymetric"] == "riptide":
        riptideregressorset, riptidedelays = tide_calcSimFuncMap.makeRIPTiDeRegressors(
            initial_fmri_x,
            optiondict["lagmin"],
            optiondict["lagmax"],
            genlagtc,
            LGR,
            targetstep=optiondict["riptidestep"],
            edgepad=0,
            showprogressbar=optiondict["showprogressbar"],
            chunksize=optiondict["mp_chunksize"],
            nprocs=optiondict["nprocs"],
            alwaysmultiproc=optiondict["alwaysmultiproc"],
            rt_floattype=rt_floattype,
            debug=optiondict["debug"],
        )
        numriptideregressors = riptideregressorset.shape[0]
        corroutlen = numriptideregressors
    else:
        riptideregressorset = None
        riptidedelays = None
        corroutlen = np.shape(trimmedcorrscale)[0]

    if theinputdata.filetype == "text":
        nativecorrshape = (xsize, corroutlen)
    else:
        if theinputdata.filetype == "cifti":
            nativecorrshape = (1, 1, 1, corroutlen, numspatiallocs)
        else:
            nativecorrshape = (xsize, ysize, numslices, corroutlen)
    internalcorrshape = (numspatiallocs, corroutlen)
    internalvalidcorrshape = (numvalidspatiallocs, corroutlen)
    LGR.debug(
        f"allocating memory for correlation arrays {internalcorrshape} {internalvalidcorrshape}"
    )

    corrout, corrout_shm = tide_util.allocarray(
        internalvalidcorrshape,
        rt_floattype,
        shared=optiondict["sharedmem"],
        name=f"corrout_{optiondict['pid']}",
    )
    gaussout, gaussout_shm = tide_util.allocarray(
        internalvalidcorrshape,
        rt_floattype,
        shared=optiondict["sharedmem"],
        name=f"gaussout_{optiondict['pid']}",
    )
    windowout, windowout_shm = tide_util.allocarray(
        internalvalidcorrshape,
        rt_floattype,
        shared=optiondict["sharedmem"],
        name=f"windowout_{optiondict['pid']}",
    )
    outcorrarray, outcorrarray_shm = tide_util.allocarray(
        internalcorrshape,
        rt_floattype,
        shared=optiondict["sharedmem"],
        name=f"outcorrarray_{optiondict['pid']}",
    )
    if optiondict["sharedmem"]:
        ramlocation = "in shared memory"
    else:
        ramlocation = "locally"

    optiondict["totalcorrelationbytes"] = (
        corrout.nbytes + gaussout.nbytes + windowout.nbytes + outcorrarray.nbytes
    )
    thesize, theunit = tide_util.format_bytes(optiondict["totalcorrelationbytes"])
    print(f"allocated {thesize:.3f} {theunit} {ramlocation} for correlation")
    tide_util.logmem("after correlation array allocation")

    # if there is an initial delay map, read it in
    if optiondict["initialdelayvalue"] is not None:
        try:
            theinitialdelay = float(optiondict["initialdelayvalue"])
        except ValueError:
            (
                initialdelay_input,
                initialdelay,
                initialdelay_header,
                initialdelay_dims,
                initialdelay_sizes,
            ) = tide_io.readfromnifti(optiondict["initialdelayvalue"])
            theheader = theinputdata.copyheader(numtimepoints=1)
            if not tide_io.checkspacematch(theheader, initialdelay_header):
                raise ValueError("fixed delay map dimensions do not match fmri dimensions")
            theinitialdelay = initialdelay.reshape(numspatiallocs)[validvoxels]
    else:
        theinitialdelay = None

    if theinputdata.filetype == "text":
        nativefmrishape = (xsize, np.shape(initial_fmri_x)[0])
    elif theinputdata.filetype == "cifti":
        nativefmrishape = (1, 1, 1, np.shape(initial_fmri_x)[0], numspatiallocs)
    else:
        nativefmrishape = (xsize, ysize, numslices, np.shape(initial_fmri_x)[0])

    internalfmrishape = (numspatiallocs, np.shape(initial_fmri_x)[0])
    internalvalidfmrishape = (numvalidspatiallocs, np.shape(initial_fmri_x)[0])
    internalvalidpaddedfmrishape = (
        numvalidspatiallocs,
        2 * numpadtrs + np.shape(initial_fmri_x)[0],
    )

    # now do the arrays for delay refinement
    sLFOfitmean_shm = rvalue_shm = r2value_shm = fitNorm_shm = fitcoeff_shm = lagtc_shm = None
    filtereddata_shm = movingsignal_shm = None
    if (
        optiondict["dolinfitfilt"]
        or optiondict["docvrmap"]
        or optiondict["refinedelay"]
        or (optiondict["similaritymetric"] == "riptide")
    ):
        if optiondict["refinedelay"]:
            derivaxissize = np.max([2, optiondict["regressderivs"] + 1])
        else:
            derivaxissize = optiondict["regressderivs"] + 1
        internalvalidspaceshapederivs = (
            internalvalidspaceshape,
            derivaxissize,
        )
        sLFOfitmean, sLFOfitmean_shm = tide_util.allocarray(
            internalvalidspaceshape,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"sLFOfitmean_{optiondict['pid']}",
        )
        rvalue, rvalue_shm = tide_util.allocarray(
            internalvalidspaceshape,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"rvalue_{optiondict['pid']}",
        )
        r2value, r2value_shm = tide_util.allocarray(
            internalvalidspaceshape,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"r2value_{optiondict['pid']}",
        )
        fitNorm, fitNorm_shm = tide_util.allocarray(
            internalvalidspaceshapederivs,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"fitNorm_{optiondict['pid']}",
        )
        fitcoeff, fitcoeff_shm = tide_util.allocarray(
            internalvalidspaceshapederivs,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"fitcoeff_{optiondict['pid']}",
        )
        lagtc, lagtc_shm = tide_util.allocarray(
            internalvalidfmrishape,
            rt_floattype,
            shared=optiondict["sharedmem"],
            name=f"lagtc_{optiondict['pid']}",
        )
        if optiondict["sharedmem"]:
            ramlocation = "in shared memory"
        else:
            ramlocation = "locally"

        optiondict["totalRefineDelaybytes"] = (
            sLFOfitmean.nbytes
            + rvalue.nbytes
            + r2value.nbytes
            + fitNorm.nbytes
            + fitcoeff.nbytes
            + lagtc.nbytes
        )
        thesize, theunit = tide_util.format_bytes(optiondict["totalRefineDelaybytes"])
        print(f"allocated {thesize:.3f} {theunit} {ramlocation} for delay refinement")
        tide_util.logmem("after derivative delay/sLFO filter array allocation")
    else:
        sLFOfitmean = None
        rvalue = None
        r2value = None
        fitNorm = None
        fitcoeff = None
        lagtc = None

    # prepare for regressor refinement, if we're doing it
    theRegressorRefiner = None
    if (
        optiondict["passes"] > 1
        or optiondict["initregressorpreselect"]
        or optiondict["dofinalrefine"]
        or optiondict["convergencethresh"] is not None
    ):
        # we will be doing regressor refinement, so configure the refiner
        theRegressorRefiner = tide_refineRegressor.RegressorRefiner(
            internalvalidfmrishape,
            internalvalidpaddedfmrishape,
            optiondict["pid"],
            optiondict["outputname"],
            initial_fmri_x,
            paddedinitial_fmri_x,
            os_fmri_x,
            sharedmem=optiondict["sharedmem"],
            offsettime=optiondict["offsettime"],
            ampthresh=optiondict["ampthresh"],
            lagmaskside=optiondict["lagmaskside"],
            lagminthresh=optiondict["lagminthresh"],
            lagmaxthresh=optiondict["lagmaxthresh"],
            sigmathresh=optiondict["sigmathresh"],
            bipolar=optiondict["bipolar"],
            fixdelay=optiondict["fixdelay"],
            dodispersioncalc=optiondict["dodispersioncalc"],
            dispersioncalc_lower=optiondict["dispersioncalc_lower"],
            dispersioncalc_upper=optiondict["dispersioncalc_upper"],
            dispersioncalc_step=optiondict["dispersioncalc_step"],
            LGR=LGR,
            nprocs=optiondict["nprocs_refine"],
            detrendorder=optiondict["detrendorder"],
            alwaysmultiproc=optiondict["alwaysmultiproc"],
            showprogressbar=optiondict["showprogressbar"],
            chunksize=optiondict["mp_chunksize"],
            padtrs=numpadtrs,
            refineprenorm=optiondict["refineprenorm"],
            refineweighting=optiondict["refineweighting"],
            refinetype=optiondict["refinetype"],
            pcacomponents=optiondict["pcacomponents"],
            windowfunc=optiondict["windowfunc"],
            passes=optiondict["passes"],
            maxpasses=optiondict["maxpasses"],
            convergencethresh=optiondict["convergencethresh"],
            interptype=optiondict["interptype"],
            usetmask=(tmask_y is not None),
            tmask_y=tmask_y,
            tmaskos_y=tmaskos_y,
            fastresamplerpadtime=optiondict["fastresamplerpadtime"],
            prewhitenregressor=optiondict["prewhitenregressor"],
            prewhitenlags=optiondict["prewhitenlags"],
            debug=optiondict["debug"],
        )

    # cycle over all voxels
    refine = True
    LGR.verbose(f"refine is set to {refine}")
    optiondict["edgebufferfrac"] = max(
        [optiondict["edgebufferfrac"], 2.0 / np.shape(corrscale)[0]]
    )
    LGR.verbose(f"edgebufferfrac set to {optiondict['edgebufferfrac']}")

    # initialize the similarity function fitter; set its function type now, because the
    # pass 1 significance estimate fits null functions before the first delay fit does
    theFitter = tide_simFuncClasses.SimilarityFunctionFitter(
        functype=tide_simFuncClasses.fitterfunctype(optiondict["similaritymetric"]),
        lagmod=optiondict["lagmod"],
        lthreshval=optiondict["lthreshval"],
        uthreshval=optiondict["uthreshval"],
        bipolar=optiondict["bipolar"],
        lagmin=optiondict["lagmin"],
        lagmax=optiondict["lagmax"],
        absmaxsigma=optiondict["absmaxsigma"],
        absminsigma=optiondict["absminsigma"],
        debug=optiondict["debug"],
        peakfittype=optiondict["peakfittype"],
        searchfrac=optiondict["searchfrac"],
        enforcethresh=optiondict["enforcethresh"],
        hardlimit=optiondict["hardlimit"],
        zerooutbadfit=optiondict["zerooutbadfit"],
    )

    # Preprocessing - echo cancellation
    if optiondict["echocancel"]:
        LGR.info("\n\nEcho cancellation")
        TimingLGR.info("Echo cancellation start")

        referencetc = tide_math.corrnormalize(
            resampref_y[osvalidsimcalcstart : osvalidsimcalcend + 1],
            detrendorder=optiondict["detrendorder"],
            windowfunc=optiondict["windowfunc"],
        )

        tide_util.disablemkl(optiondict["nprocs_calcsimilarity"], debug=optiondict["threaddebug"])
        (
            voxelsprocessed_echo,
            theglobalmaxlist,
            trimmedcorrscale,
        ) = tide_calcsimfunc.correlationpass(
            fmri_data_valid[:, validsimcalcstart : validsimcalcend + 1],
            referencetc,
            theCorrelator,
            initial_fmri_x[validsimcalcstart : validsimcalcend + 1],
            os_fmri_x[osvalidsimcalcstart : osvalidsimcalcend + 1],
            lagmininpts,
            lagmaxinpts,
            corrout,
            meanval,
            nprocs=optiondict["nprocs_calcsimilarity"],
            alwaysmultiproc=optiondict["alwaysmultiproc"],
            oversampfactor=optiondict["oversampfactor"],
            interptype=optiondict["interptype"],
            showprogressbar=optiondict["showprogressbar"],
            chunksize=optiondict["mp_chunksize"],
            rt_floattype=rt_floattype,
            usegpu=optiondict["usegpu"],
            device=optiondict["gpu_device"],
            batchsize=optiondict["gpu_batchsize"],
            fallback_to_cpu=optiondict["gpu_fallback_to_cpu"],
        )
        tide_util.enablemkl(optiondict["mklthreads"], debug=optiondict["threaddebug"])

        for i in range(len(theglobalmaxlist)):
            theglobalmaxlist[i] = corrscale[theglobalmaxlist[i]] - optiondict["simcalcoffset"]
        namesuffix = "_desc-globallag_hist"
        tide_stats.makeandsavehistogram(
            np.asarray(theglobalmaxlist),
            len(corrscale),
            0,
            outputname + namesuffix,
            displaytitle="Histogram of lag times prior to echo cancellation",
            therange=(corrscale[0], corrscale[-1]),
            refine=False,
            dictvarname="globallaghist_preechocancel",
            append=False,
            thedict=optiondict,
        )

        # Now find and regress out the echo
        echooffset, echoratio = tide_stats.echoloc(np.asarray(theglobalmaxlist), len(corrscale))
        LGR.info(f"Echooffset, echoratio: {echooffset} {echoratio}")
        echoremovedtc, echofit, echoR2 = echocancel(
            resampref_y, echooffset, oversamptr, outputname, numpadtrs
        )
        optiondict["echooffset"] = echooffset
        optiondict["echoratio"] = echoratio
        optiondict["echofit"] = [echofit[0, 0], echofit[0, 1]]
        optiondict["echofitR2"] = echoR2
        resampref_y = echoremovedtc
        TimingLGR.info(
            "Echo cancellation calculation end",
            {
                "message2": voxelsprocessed_echo,
                "message3": "voxels",
            },
        )
        tide_io.writebidstsv(
            f"{outputname}_desc-oversampledmovingregressor_timeseries",
            tide_math.stdnormalize(resampref_y),
            oversampfreq,
            columns=["pass1_echocancel"],
            extraheaderinfo={
                "Description": "The probe regressor used in each pass, at the time resolution used for calculating the similarity function"
            },
            append=True,
        )

    # Preprocessing - regressor sharpening
    if optiondict["sharpenregressor"]:
        LGR.info("\n\nRegressor sharpening")
        TimingLGR.info("Regressor sharpening start")
        resampref_y = tide_cleanregressor.sharpen_regressor(
            resampref_y,
            oversamptr,
            oversampfreq,
            osvalidsimcalcstart,
            osvalidsimcalcend,
            optiondict["lagmax"],
            numpadtrs,
            outputname,
            detrendorder=optiondict["detrendorder"],
            windowfunc=optiondict["windowfunc"],
            ampthresh=optiondict["sharpenregressor_thresh"],
            noise_level=optiondict["sharpenregressor_noise_level"],
            max_iters=optiondict["sharpenregressor_max_iters"],
            debug=optiondict["debug"],
        )
        tide_io.writebidstsv(
            f"{outputname}_desc-oversampledmovingregressor_timeseries",
            tide_math.stdnormalize(resampref_y),
            oversampfreq,
            columns=["pass1_sharpen"],
            extraheaderinfo={
                "Description": "The probe regressor used in each pass, at the time resolution used for calculating the similarity function"
            },
            append=True,
        )
        TimingLGR.info("Regressor sharpening end")

    # Preprocessing - prewhitening
    if optiondict["prewhitenregressor"]:
        resampref_y = tide_math.stdnormalize(
            theprefilter.apply(
                oversampfreq,
                tide_fit.prewhiten(
                    resampref_y, optiondict["prewhitenlags"], debug=optiondict["debug"]
                ),
            )
        )
        tide_io.writebidstsv(
            f"{outputname}_desc-oversampledmovingregressor_timeseries",
            tide_math.stdnormalize(resampref_y),
            oversampfreq,
            columns=["pass1_prewhiten"],
            extraheaderinfo={
                "Description": "The probe regressor used in each pass, at the time resolution used for calculating the similarity function"
            },
            append=True,
        )

    # Save the regressor that will actually be used
    tide_io.writebidstsv(
        f"{outputname}_desc-oversampledmovingregressor_timeseries",
        tide_math.stdnormalize(resampref_y),
        oversampfreq,
        columns=["pass1"],
        extraheaderinfo={
            "Description": "The probe regressor used in each pass, at the time resolution used for calculating the similarity function"
        },
        append=False,
    )

    # --------------------- Main pass loop ---------------------
    # loop over all passes
    stoprefining = False
    refinestopreason = "passesreached"
    if optiondict["convergencethresh"] is None:
        numpasses = optiondict["passes"]
    else:
        numpasses = np.max([optiondict["passes"], optiondict["maxpasses"]])

    # write out the current version of the run options
    optiondict["currentstage"] = "preprocessingdone"
    tide_io.writedicttojson(optiondict, f"{outputname}_desc-runoptions_info.json")

    # set up the pass options array
    optiondict["passoptions"] = []
    """optiondict["passoptions"].append(
        {
            "similaritymetric": "riptide"
        }
    )
    optiondict["passoptions"].append(
        {
            "similaritymetric": optiondict["similaritymetric"]
        }
    )"""

    # --------------------- Preparation pass (--preppass) ---------------------
    # Run a single correlation+fit pass to identify clean, short-delay voxels,
    # then rebuild the regressor from those voxels before the main loop begins.
    if optiondict["preppass"]:
        LGR.info("\n\nPreparation pass: identifying clean voxels for regressor rebuild")
        TimingLGR.info("Preparation pass start")

        # Step 1: normalise reference for correlation
        prep_referencetc = tide_math.corrnormalize(
            resampref_y[osvalidsimcalcstart : osvalidsimcalcend + 1],
            detrendorder=optiondict["detrendorder"],
            windowfunc=optiondict["windowfunc"],
        )

        # Step 2: correlation pass (fills corrout)
        tide_util.disablemkl(optiondict["nprocs_calcsimilarity"], debug=optiondict["threaddebug"])
        (
            voxelsprocessed_pp,
            _,
            _,
        ) = tide_calcsimfunc.correlationpass(
            fmri_data_valid[:, validsimcalcstart : validsimcalcend + 1],
            prep_referencetc,
            theCorrelator,
            initial_fmri_x[validsimcalcstart : validsimcalcend + 1],
            os_fmri_x[osvalidsimcalcstart : osvalidsimcalcend + 1],
            lagmininpts,
            lagmaxinpts,
            corrout,
            meanval,
            nprocs=optiondict["nprocs_calcsimilarity"],
            alwaysmultiproc=optiondict["alwaysmultiproc"],
            oversampfactor=optiondict["oversampfactor"],
            interptype=optiondict["interptype"],
            showprogressbar=optiondict["showprogressbar"],
            chunksize=optiondict["mp_chunksize"],
            rt_floattype=rt_floattype,
            usegpu=optiondict["usegpu"],
            device=optiondict["gpu_device"],
            batchsize=optiondict["gpu_batchsize"],
            fallback_to_cpu=optiondict["gpu_fallback_to_cpu"],
        )
        tide_util.enablemkl(optiondict["mklthreads"], debug=optiondict["threaddebug"])
        LGR.info(f"Preparation pass: correlationpass processed {voxelsprocessed_pp} voxels")

        # Step 3: fit the similarity function (despeckling disabled for this pass)
        saved_despeckle_passes = optiondict["despeckle_passes"]
        optiondict["despeckle_passes"] = 0
        tide_fitSimFuncMap.fitSimFunc(
            fmri_data_valid,
            validsimcalcstart,
            validsimcalcend,
            osvalidsimcalcstart,
            osvalidsimcalcend,
            initial_fmri_x,
            os_fmri_x,
            theMutualInformationator,
            prep_referencetc,
            corrout,
            outputname,
            validvoxels,
            nativespaceshape,
            bidsbasedict,
            numspatiallocs,
            gaussout,
            theinitialdelay,
            windowout,
            R2,
            thesizes,
            internalspaceshape,
            numvalidspatiallocs,
            theinputdata,
            theheader,
            theFitter,
            fitmask,
            lagtimes,
            lagstrengths,
            lagsigma,
            failreason,
            outmaparray,
            trimmedcorrscale,
            "Correlation",
            "preppass",
            optiondict,
            LGR,
            TimingLGR,
            simplefit=False,
            rt_floattype=np.float64,
        )
        optiondict["despeckle_passes"] = saved_despeckle_passes

        # Step 4: compute lag mode from fitted voxels
        fitted_lags = lagtimes[fitmask > 0]
        if len(fitted_lags) > 10:
            _, _, lag_mode, _, _, _ = tide_stats.makehistogram(
                fitted_lags,
                optiondict["histlen"],
                refine=True,
            )
        else:
            LGR.warning("Preparation pass: too few fitted voxels to compute lag mode; skipping")
            lag_mode = 0.0

        # Step 5: select good voxels
        lag_window = optiondict["preppass_lag_window"]
        r2_thresh = optiondict["preppass_r2_threshold"]
        good_voxels = (
            (lagtimes >= lag_mode - lag_window)
            & (lagtimes <= lag_mode)
            & (R2 >= r2_thresh)
            & (fitmask > 0)
        )
        n_good = int(np.sum(good_voxels))
        LGR.info(
            f"Preparation pass: lag_mode={lag_mode:.3f} s, "
            f"window=[{lag_mode - lag_window:.3f}, {lag_mode:.3f}] s, "
            f"R2_thresh={r2_thresh:.2f}, good voxels={n_good}"
        )
        MIN_GOOD_VOXELS = 50
        if n_good < MIN_GOOD_VOXELS:
            LGR.warning(
                f"Preparation pass: only {n_good} good voxels found (< {MIN_GOOD_VOXELS}); "
                "skipping regressor rebuild"
            )
        else:
            # Step 6: rebuild mean regressor from good voxels
            prep_meanvec, _ = tide_mask.getregionsignal(
                fmri_data_valid,
                Fs=fmrifreq,
                includemask=good_voxels.astype(rt_floattype),
                signalgenmethod="sum",
                debug=optiondict["debug"],
            )

            # apply prefilter
            prep_ref_y = theprefilter.apply(fmrifreq, prep_meanvec)

            # detrend
            if optiondict["detrendorder"] > 0:
                prep_ref_y = tide_fit.detrend(
                    prep_ref_y,
                    order=optiondict["detrendorder"],
                    demean=optiondict["dodemean"],
                )
            else:
                prep_ref_y = prep_ref_y - np.mean(prep_ref_y)

            # resample to oversampled grid
            prep_resampref_y = tide_resample.doresample(
                initial_fmri_x,
                prep_ref_y,
                os_fmri_x,
                padlen=int(oversampfreq * optiondict["padseconds"]),
                method=optiondict["interptype"],
            )
            if optiondict["detrendorder"] > 0:
                prep_resampref_y = tide_fit.detrend(
                    prep_resampref_y,
                    order=optiondict["detrendorder"],
                    demean=optiondict["dodemean"],
                )
            resampref_y = prep_resampref_y

            # save the sharpened regressor entry
            tide_io.writebidstsv(
                f"{outputname}_desc-oversampledmovingregressor_timeseries",
                tide_math.stdnormalize(resampref_y),
                oversampfreq,
                columns=["pass1_preppass"],
                extraheaderinfo={
                    "Description": "The probe regressor used in each pass, at the time resolution used for calculating the similarity function"
                },
                append=True,
            )

        # Step 7: reset fit arrays for main loop
        lagtimes[:] = 0.0
        lagstrengths[:] = 0.0
        lagsigma[:] = 0.0
        R2[:] = 0.0
        fitmask[:] = 0
        failreason[:] = 0

        TimingLGR.info(
            "Preparation pass end",
            {
                "message2": voxelsprocessed_pp,
                "message3": "voxels",
            },
        )

    ####################################################
    #  Start the iterative fit and refinement
    ####################################################
    completed_passes = 0
    cleaned_nonosreferencetc = None
    for thepass in range(1, numpasses + 1):
        if stoprefining:
            break

        # initialize the pass
        if optiondict["passes"] > 1:
            LGR.info("\n\n*********************")
            LGR.info(f"Pass number {thepass}")

        # fetch the pass options
        if len(optiondict["passoptions"]) >= thepass:
            setpassoptions(optiondict["passoptions"][thepass - 1], optiondict)

        referencetc = tide_math.corrnormalize(
            resampref_y[osvalidsimcalcstart : osvalidsimcalcend + 1],
            detrendorder=optiondict["detrendorder"],
            windowfunc=optiondict["windowfunc"],
        )

        # Step -1 - check the regressor for periodic components in the passband
        passsuffix = "_pass" + str(thepass)
        (
            cleaned_resampref_y,
            cleaned_referencetc,
            cleaned_nonosreferencetc,
            optiondict["despeckle_thresh"],
            optiondict["acsidelobeamp" + passsuffix],
            optiondict["acsidelobelag" + passsuffix],
            optiondict["lagmod"],
            optiondict["acwidth"],
            optiondict["absmaxsigma"],
        ) = tide_cleanregressor.cleanregressor(
            outputname,
            thepass,
            referencetc,
            resampref_y,
            resampnonosref_y,
            fmrifreq,
            oversampfreq,
            osvalidsimcalcstart,
            osvalidsimcalcend,
            lagmininpts,
            lagmaxinpts,
            theFitter,
            theCorrelator,
            optiondict["lagmin"],
            optiondict["lagmax"],
            LGR=LGR,
            check_autocorrelation=optiondict["check_autocorrelation"],
            fix_autocorrelation=optiondict["fix_autocorrelation"],
            despeckle_thresh=optiondict["despeckle_thresh"],
            autodespecklethresh=optiondict["autodespecklethresh"],
            lthreshval=optiondict["lthreshval"],
            fixdelay=optiondict["fixdelay"],
            detrendorder=optiondict["detrendorder"],
            windowfunc=optiondict["windowfunc"],
            respdelete=optiondict["respdelete"],
            debug=optiondict["debug"],
            rt_floattype=rt_floattype,
        )
        if optiondict["debug"]:
            print(
                f"after cleanregressor: {len(referencetc)=}, {len(cleaned_referencetc)=}, {osvalidsimcalcstart=}, {osvalidsimcalcend=}, {lagmininpts=}, {lagmaxinpts=}"
            )

        # Step 0 - estimate significance
        if optiondict["numestreps"] > 0:
            TimingLGR.info(f"Significance estimation start, pass {thepass}")
            LGR.info(f"\n\nSignificance estimation, pass {thepass}")
            if optiondict["checkpoint"]:
                # bidsify
                tide_io.writenpvecs(
                    cleaned_referencetc,
                    f"{outputname}_cleanedreference_pass" + str(thepass) + ".txt",
                )
                tide_io.writenpvecs(
                    cleaned_resampref_y,
                    f"{outputname}_cleanedresampref_y_pass" + str(thepass) + ".txt",
                )
                tide_io.writedicttojson(
                    optiondict,
                    f"{outputname}_options_pregetnull_pass" + str(thepass) + ".json",
                )
            theCorrelator.setlimits(lagmininpts, lagmaxinpts)
            if optiondict["debug"]:
                print(
                    f"calling setreftc prior to significance estimation with length {len(cleaned_resampref_y)}"
                )
            theCorrelator.setreftc(cleaned_resampref_y)
            theMutualInformationator.setlimits(lagmininpts, lagmaxinpts)
            theMutualInformationator.setreftc(cleaned_resampref_y)
            dummy, trimmedcorrscale, dummy = theCorrelator.getfunction()
            theFitter.setcorrtimeaxis(trimmedcorrscale)

            # parallel path for mutual information
            if optiondict["similaritymetric"] == "mutualinfo":
                theSimFunc = theMutualInformationator
            else:
                theSimFunc = theCorrelator
            tide_util.disablemkl(optiondict["nprocs_getNullDist"], debug=optiondict["threaddebug"])
            simdistdata = tide_nullsimfunc.getNullDistributionData(
                oversampfreq,
                theSimFunc,
                theFitter,
                LGR,
                numestreps=optiondict["numestreps"],
                nprocs=optiondict["nprocs_getNullDist"],
                alwaysmultiproc=optiondict["alwaysmultiproc"],
                showprogressbar=optiondict["showprogressbar"],
                chunksize=optiondict["mp_chunksize"],
                permutationmethod=optiondict["permutationmethod"],
                rt_floattype=np.float64,
            )
            tide_util.enablemkl(optiondict["mklthreads"], debug=optiondict["threaddebug"])

            tide_io.writebidstsv(
                f"{outputname}_desc-simdistdata_info",
                simdistdata,
                1.0,
                columns=["pass" + str(thepass)],
                extraheaderinfo={"Description": "Individual sham correlation datapoints"},
                append=(thepass > 1),
            )
            cleansimdistdata, nullmedian, nullmad = tide_math.removeoutliers(
                simdistdata, zerobad=True, outlierfac=optiondict["sigdistoutlierfac"]
            )
            optiondict[f"nullmedian_pass{thepass}"] = nullmedian + 0.0
            optiondict[f"nullmad_pass{thepass}"] = nullmad + 0.0
            tide_io.writebidstsv(
                f"{outputname}_desc-cleansimdistdata_info",
                cleansimdistdata,
                1.0,
                columns=["pass" + str(thepass)],
                extraheaderinfo={
                    "Description": "Individual sham correlation datapoints after outlier removal"
                },
                append=(thepass > 1),
            )

            # calculate percentiles for the crosscorrelation from the distribution data
            thepercentiles = np.array([0.95, 0.99, 0.995, 0.999])
            thepvalnames = []
            for thispercentile in thepercentiles:
                thepvalnames.append("{:.3f}".format(1.0 - thispercentile).replace(".", "p"))

            pcts, pcts_fit, sigfit = tide_stats.sigFromDistributionData(
                cleansimdistdata,
                optiondict["sighistlen"],
                thepercentiles,
                similaritymetric=optiondict["similaritymetric"],
                twotail=optiondict["bipolar"],
                nozero=optiondict["nohistzero"],
            )
            if sigfit is None:
                optiondict["ampthreshfromsig"] = False
            if pcts is not None:
                for i in range(len(thepvalnames)):
                    optiondict[
                        "p_lt_" + thepvalnames[i] + "_pass" + str(thepass) + "_thresh.txt"
                    ] = pcts[i]
                    optiondict[
                        "p_lt_" + thepvalnames[i] + "_pass" + str(thepass) + "_fitthresh"
                    ] = pcts_fit[i]
                    optiondict["sigfit"] = sigfit
                if optiondict["ampthreshfromsig"]:
                    if pcts is not None:
                        LGR.info(
                            f"setting ampthresh to the p < {1.0 - thepercentiles[0]:.3f} threshold"
                        )
                        optiondict["ampthresh"] = pcts[0]
                        tide_stats.printthresholds(
                            pcts,
                            thepercentiles,
                            "Crosscorrelation significance thresholds from data:",
                        )
                        tide_stats.printthresholds(
                            pcts_fit,
                            thepercentiles,
                            "Crosscorrelation significance thresholds from fit:",
                        )
                        namesuffix = "_desc-nullsimfunc_hist"
                        tide_stats.makeandsavehistogram(
                            simdistdata,
                            optiondict["sighistlen"],
                            0,
                            outputname + namesuffix,
                            displaytitle="Null correlation histogram",
                            refine=False,
                            dictvarname="nullsimfunchist_pass" + str(thepass),
                            therange=(0.0, 1.0),
                            append=(thepass > 1),
                            thedict=optiondict,
                        )
                    else:
                        LGR.info("leaving ampthresh unchanged")
                else:
                    LGR.info("no nonzero values in pcts - leaving ampthresh unchanged")

            del simdistdata
            TimingLGR.info(
                f"Significance estimation end, pass {thepass}",
                {
                    "message2": optiondict["numestreps"],
                    "message3": "repetitions",
                },
            )
        # write out the current version of the run options
        optiondict["currentstage"] = f"precorrelation_pass{thepass}"
        tide_io.writedicttojson(optiondict, f"{outputname}_desc-runoptions_info.json")

        # Step 1a - do the initial delay estimation
        similaritytype = tide_calcSimFuncMap.calcSimFunc(
            numvalidspatiallocs,
            fmri_data_valid,
            validsimcalcstart,
            validsimcalcend,
            osvalidsimcalcstart,
            osvalidsimcalcend,
            initial_fmri_x,
            os_fmri_x,
            theCorrelator,
            theMutualInformationator,
            cleaned_referencetc,
            corrout,
            riptideregressorset,
            riptidedelays,
            sLFOfitmean,
            r2value,
            fitcoeff,
            fitNorm,
            meanval,
            corrscale,
            outputname,
            outcorrarray,
            validvoxels,
            nativecorrshape,
            theinputdata,
            theheader,
            lagmininpts,
            lagmaxinpts,
            thepass,
            optiondict,
            LGR,
            TimingLGR,
            similaritymetric=optiondict["similaritymetric"],
            simcalcoffset=optiondict["simcalcoffset"],
            echocancel=optiondict["echocancel"],
            checkpoint=optiondict["checkpoint"],
            mklthreads=optiondict["mklthreads"],
            nprocs=optiondict["nprocs_calcsimilarity"],
            alwaysmultiproc=optiondict["alwaysmultiproc"],
            oversampfactor=optiondict["oversampfactor"],
            interptype=optiondict["interptype"],
            showprogressbar=optiondict["showprogressbar"],
            chunksize=optiondict["mp_chunksize"],
            rt_floattype=rt_floattype,
            threaddebug=optiondict["threaddebug"],
            debug=optiondict["debug"],
        )
        if optiondict["similaritymetric"] == "riptide":
            optiondict["despeckle_passes"] = 0
            fitcorrscale = riptidedelays
        else:
            fitcorrscale = trimmedcorrscale

        if optiondict["saveintermediatemaps"]:
            theheader = theinputdata.copyheader(numtimepoints=1)
            bidspasssuffix = f"_intermediatedata-pass{thepass}"
            maplist = [
                (
                    toacquisitiontime(lagtimes, sliceoffsets),
                    "maxtimecoarse",
                    "map",
                    "second",
                    "Lag time in seconds",
                ),
                (lagstrengths, "maxcorrcoarse", "map", None, "Maximum correlation strength"),
            ]
            tide_io.savemaplist(
                f"{outputname}{bidspasssuffix}",
                maplist,
                validvoxels,
                nativespaceshape,
                theheader,
                bidsbasedict,
                filetype=theinputdata.filetype,
                rt_floattype=rt_floattype,
                cifti_hdr=theinputdata.cifti_hdr,
            )

        # Step 2a - fit the delay function
        internaldespeckleincludemask = tide_fitSimFuncMap.fitSimFunc(
            fmri_data_valid,
            validsimcalcstart,
            validsimcalcend,
            osvalidsimcalcstart,
            osvalidsimcalcend,
            initial_fmri_x,
            os_fmri_x,
            theMutualInformationator,
            cleaned_referencetc,
            corrout,
            outputname,
            validvoxels,
            nativespaceshape,
            bidsbasedict,
            numspatiallocs,
            gaussout,
            theinitialdelay,
            windowout,
            R2,
            thesizes,
            internalspaceshape,
            numvalidspatiallocs,
            theinputdata,
            theheader,
            theFitter,
            fitmask,
            lagtimes,
            lagstrengths,
            lagsigma,
            failreason,
            outmaparray,
            fitcorrscale,
            similaritytype,
            thepass,
            optiondict,
            LGR,
            TimingLGR,
            simplefit=(optiondict["similaritymetric"] == "riptide"),
            rt_floattype=np.float64,
        )

        # Step 2b - refine delay (optional)
        if optiondict["refinedelayeachpass"]:
            if optiondict["delayoffsetgausssigma"] < 0.0 and theinputdata.filetype != "text":
                # set gausssigma automatically
                optiondict["delayoffsetgausssigma"] = np.mean([xdim, ydim, slicethickness]) / 2.0

            if optiondict["sLFOfiltmask"]:
                sLFOfiltmask = fitmask + 0.0
            else:
                sLFOfiltmask = np.ones_like(fitmask)

            optiondict["regressfiltthreshval"] = 0.0

            (
                delayoffset,
                regressderivratios,
                medfiltregressderivratios,
                filteredregressderivratios,
                optiondict["delayoffsetMAD"],
            ) = tide_refineDelayMap.refineDelay(
                fmri_data_valid,
                initial_fmri_x,
                xdim,
                ydim,
                slicethickness,
                sLFOfiltmask,
                genlagtc,
                oversamptr,
                sLFOfitmean,
                rvalue,
                r2value,
                fitNorm,
                fitcoeff,
                lagtc,
                outputname,
                validvoxels,
                nativespaceshape,
                theinputdata,
                lagtimes,
                optiondict,
                LGR,
                TimingLGR,
                outputlevel=optiondict["outputlevel"],
                gausssigma=optiondict["delayoffsetgausssigma"],
                patchthresh=optiondict["delaypatchthresh"],
                mindelay=optiondict["mindelay"],
                maxdelay=optiondict["maxdelay"],
                numpoints=optiondict["numpoints"],
                histlen=optiondict["histlen"],
                rt_floattype=rt_floattype,
                debug=optiondict["debug"],
            )
            lagtimes[:] = lagtimes + delayoffset

            if optiondict["saveintermediatemaps"]:
                theheader = theinputdata.copyheader(numtimepoints=1)
                bidspasssuffix = f"_intermediatedata-pass{thepass}"
                maplist = [
                    (
                        toacquisitiontime(lagtimes, sliceoffsets),
                        "maxtimerefined",
                        "map",
                        "second",
                        "Lag time in seconds",
                    ),
                    (lagstrengths, "maxcorrrefined", "map", None, "Maximum correlation strength"),
                ]
                tide_io.savemaplist(
                    f"{outputname}{bidspasssuffix}",
                    maplist,
                    validvoxels,
                    nativespaceshape,
                    theheader,
                    bidsbasedict,
                    filetype=theinputdata.filetype,
                    rt_floattype=rt_floattype,
                    cifti_hdr=theinputdata.cifti_hdr,
                )

        # Step 2c - make a rank order map
        timepercentile = (
            100.0
            * (rankdata(toacquisitiontime(lagtimes, sliceoffsets), method="dense") - 1)
            / (numvalidspatiallocs - 1)
        )

        if optiondict["saveintermediatemaps"]:
            theheader = theinputdata.copyheader(numtimepoints=1)
            bidspasssuffix = f"_intermediatedata-pass{thepass}"
            maplist = [
                (
                    toacquisitiontime(lagtimes, sliceoffsets),
                    "maxtime",
                    "map",
                    "second",
                    "Lag time in seconds",
                ),
                (
                    timepercentile,
                    "timepercentile",
                    "map",
                    "percent",
                    "Percentile ranking of this voxels delay",
                ),
                (lagstrengths, "maxcorr", "map", None, "Maximum correlation strength"),
                (lagsigma, "maxwidth", "map", "second", "Width of corrrelation peak"),
            ]
            tide_io.savemaplist(
                f"{outputname}{bidspasssuffix}",
                maplist,
                validvoxels,
                nativespaceshape,
                theheader,
                bidsbasedict,
                filetype=theinputdata.filetype,
                rt_floattype=rt_floattype,
                cifti_hdr=theinputdata.cifti_hdr,
            )

        # Step 3 - regressor refinement for next pass
        # write out the current version of the run options
        optiondict["currentstage"] = f"prerefine_pass{thepass}"
        tide_io.writedicttojson(optiondict, f"{outputname}_desc-runoptions_info.json")
        if (
            thepass < optiondict["passes"]
            or optiondict["convergencethresh"] is not None
            or optiondict["initregressorpreselect"]
            or optiondict["dofinalrefine"]
        ):
            if theRegressorRefiner is None:
                raise RuntimeError("Regressor refinement was requested without a refiner")
            (
                resampref_y,
                resampnonosref_y,
                stoprefining,
                refinestopreason,
                genlagtc,
                previousnormoutputdata,
            ) = tide_refineRegressor.refineRegressor(
                LGR,
                TimingLGR,
                thepass,
                optiondict,
                fitmask,
                internaloffsetincludemask_valid,
                internaloffsetexcludemask_valid,
                internalrefineincludemask_valid,
                internalrefineexcludemask_valid,
                internaldespeckleincludemask,
                validvoxels,
                theRegressorRefiner,
                lagtimes,
                lagstrengths,
                lagsigma,
                fmri_data_valid,
                fmritr,
                R2,
                theprefilter,
                previousnormoutputdata,
                theinputdata,
                numpadtrs,
                outputname,
                nativefmrishape,
                bidsbasedict,
                rt_floattype=np.float64,
            )
            # postrefinement regressor sharpening
            if optiondict["sharpenregressor"]:
                LGR.info("\n\nRegressor sharpening")
                TimingLGR.info("Regressor sharpening start")
                resampref_y = tide_cleanregressor.sharpen_regressor(
                    resampref_y,
                    oversamptr,
                    oversampfreq,
                    osvalidsimcalcstart,
                    osvalidsimcalcend,
                    optiondict["lagmax"],
                    numpadtrs,
                    outputname,
                    detrendorder=optiondict["detrendorder"],
                    windowfunc=optiondict["windowfunc"],
                    ampthresh=optiondict["sharpenregressor_thresh"],
                    noise_level=optiondict["sharpenregressor_noise_level"],
                    max_iters=optiondict["sharpenregressor_max_iters"],
                    debug=optiondict["debug"],
                )
                tide_io.writebidstsv(
                    f"{outputname}_desc-oversampledmovingregressor_timeseries",
                    tide_math.stdnormalize(resampref_y),
                    oversampfreq,
                    columns=[f"pass{thepass + 1}_sharpen"],
                    extraheaderinfo={
                        "Description": "The probe regressor used in each pass, at the time resolution used for calculating the similarity function"
                    },
                    append=True,
                )
                TimingLGR.info("Regressor sharpening end")

        completed_passes = thepass

        # End of main pass loop

    if optiondict["convergencethresh"] is None:
        optiondict["actual_passes"] = optiondict["passes"]
    else:
        optiondict["actual_passes"] = completed_passes
    optiondict["refinestopreason"] = refinestopreason

    # calculate the sLFO growth
    try:
        (
            filtrms,
            filtrmslinfit,
            optiondict["sLFO_startamp"],
            optiondict["sLFO_endamp"],
            optiondict["sLFO_changepct"],
            optiondict["sLFO_changerate"],
        ) = tide_math.noiseamp(resampref_y, 1.0 / oversamptr, optiondict["sLFOnoiseampwindow"])
        tide_io.writebidstsv(
            f"{outputname}_desc-sLFOamplitude_timeseries",
            np.vstack((filtrms, filtrmslinfit)),
            oversampfreq,
            columns=["filteredRMS", "linearfit"],
            extraheaderinfo={
                "Description": "Filtered RMS amplitude of the probe regressor, and a linear fit"
            },
            append=False,
        )
    except ValueError:
        print("dataset does not support sLFO amplitude calculation")

    # Post refinement step -1 - Coherence calculation
    coherencefunc = coherencepeakval = coherencepeakfreq = None
    coherencefunc_shm = coherencepeakval_shm = coherencepeakfreq_shm = None
    if optiondict["calccoherence"]:
        if cleaned_nonosreferencetc is None:
            raise RuntimeError("Coherence requires a reference time course from an analysis pass")
        TimingLGR.info("Coherence calculation start")
        LGR.info("\n\nCoherence calculation")

        # make the Coherer
        theCoherer = tide_classes.Coherer(
            Fs=(1.0 / fmritr),
            reftc=cleaned_nonosreferencetc,
            freqmin=0.0,
            freqmax=0.2,
            ncprefilter=theprefilter,
            windowfunc=optiondict["windowfunc"],
            detrendorder=optiondict["detrendorder"],
            debug=False,
        )
        theCoherer.setreftc(cleaned_nonosreferencetc)
        (
            coherencefreqstart,
            dummy,
            coherencefreqstep,
            coherencefreqaxissize,
        ) = theCoherer.getaxisinfo()
        if theinputdata.filetype == "text":
            nativecoherenceshape = (xsize, coherencefreqaxissize)
        else:
            if theinputdata.filetype == "cifti":
                nativecoherenceshape = (1, 1, 1, coherencefreqaxissize, numspatiallocs)
            else:
                nativecoherenceshape = (xsize, ysize, numslices, coherencefreqaxissize)

        internalvalidcoherenceshape = (numvalidspatiallocs, coherencefreqaxissize)

        # now allocate the arrays needed for the coherence calculation
        coherencefunc, coherencefunc_shm = tide_util.allocarray(
            internalvalidcoherenceshape,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"coherencefunc_{optiondict['pid']}",
        )
        coherencepeakval, coherencepeakval_shm = tide_util.allocarray(
            numvalidspatiallocs,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"coherencepeakval_{optiondict['pid']}",
        )
        coherencepeakfreq, coherencepeakfreq_shm = tide_util.allocarray(
            numvalidspatiallocs,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"coherencepeakfreq_{optiondict['pid']}",
        )
        if optiondict["sharedmem"]:
            ramlocation = "in shared memory"
        else:
            ramlocation = "locally"
        optiondict["totalcoherencebytes"] = (
            coherencefunc.nbytes + coherencepeakval.nbytes + coherencepeakfreq.nbytes
        )
        thesize, theunit = tide_util.format_bytes(optiondict["totalcoherencebytes"])
        print(f"allocated {thesize:.3f} {theunit} {ramlocation} for coherence calculation")

        tide_util.disablemkl(1, debug=optiondict["threaddebug"])
        voxelsprocessed_coherence = tide_calccoherence.coherencepass(
            fmri_data_valid,
            theCoherer,
            coherencefunc,
            coherencepeakval,
            coherencepeakfreq,
            alt=True,
            showprogressbar=optiondict["showprogressbar"],
            chunksize=optiondict["mp_chunksize"],
            nprocs=optiondict["nprocs"],
            alwaysmultiproc=optiondict["alwaysmultiproc"],
        )
        tide_util.enablemkl(optiondict["mklthreads"], debug=optiondict["threaddebug"])

        # save the results of the calculations
        theheader = theinputdata.copyheader(
            numtimepoints=coherencefreqaxissize,
            tr=coherencefreqstep,
            toffset=coherencefreqstart,
        )
        maplist = [(coherencefunc, "coherence", "info", None, "Coherence function")]
        tide_io.savemaplist(
            outputname,
            maplist,
            validvoxels,
            nativecoherenceshape,
            theheader,
            bidsbasedict,
            filetype=theinputdata.filetype,
            rt_floattype=rt_floattype,
            cifti_hdr=theinputdata.cifti_hdr,
        )

        TimingLGR.info(
            "Coherence calculation end",
            {
                "message2": voxelsprocessed_coherence,
                "message3": "voxels",
            },
        )

    # Post refinement step 0 - Wiener deconvolution
    if optiondict["dodeconv"]:
        TimingLGR.info("Wiener deconvolution start")
        LGR.info("\n\nWiener deconvolution")

        # now allocate the arrays needed for Wiener deconvolution
        wienerdeconv, wienerdeconv_shm = tide_util.allocarray(
            internalvalidspaceshape,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"wienerdeconv_{optiondict['pid']}",
        )
        wpeak, wpeak_shm = tide_util.allocarray(
            internalvalidspaceshape,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"wpeak_{optiondict['pid']}",
        )
        if optiondict["sharedmem"]:
            ramlocation = "in shared memory"
        else:
            ramlocation = "locally"
        optiondict["totalwienerbytes"] = wienerdeconv.nbytes + wpeak.nbytes
        thesize, theunit = tide_util.format_bytes(optiondict["totalwienerbytes"])
        print(f"allocated {thesize:.3f} {theunit} {ramlocation} for wiener deconvolution")

        voxelsprocessed_wiener = tide_wiener.wienerpass(
            numspatiallocs,
            fmri_data_valid,
            threshval,
            lagtc,
            optiondict,
            wienerdeconv,
            wpeak,
            resampref_y,
            rt_floattype=rt_floattype,
        )
        TimingLGR.info(
            "Wiener deconvolution end",
            {
                "message2": voxelsprocessed_wiener,
                "message3": "voxels",
            },
        )
        del wienerdeconv
        del wpeak
        if optiondict["sharedmem"]:
            tide_util.cleanup_shm(wienerdeconv_shm)
            tide_util.cleanup_shm(wpeak_shm)

    ####################################################
    #  Linear regression filtering start
    ####################################################
    # Post refinement step 1 - regression fitting, either to remove moving signal, or to calculate delayed CVR
    # write out the current version of the run options
    optiondict["currentstage"] = "presLFOfit"

    # Say so loudly if resolution was asked for and never actually ran.  Nothing gates
    # it any more, so this should be unreachable - which is exactly why it is worth
    # keeping.  A silent no-op here is expensive: it produces a run that looks like it
    # used the option, records the option in the runoptions, and is bit-identical to a
    # run without it.  A whole calibration batch was lost to that once, when the option
    # parsed and was recorded by a build that could not act on it.
    if optiondict.get("resolvedelays", False):
        thefired = [k for k in optiondict if k.startswith("resolved_pass")]
        if not thefired:
            LGR.warning(
                "\n*** --resolvedelays was requested but resolution NEVER RAN on any "
                "pass.  This output is identical to a run without the option.  Nothing "
                "gates resolution, so this should not be possible - the most likely "
                "cause is that the rapidtide actually being run is older than the "
                "option it accepted. ***"
            )
            optiondict["resolvedelays_neverran"] = True

    tide_io.writedicttojson(optiondict, f"{outputname}_desc-runoptions_info.json")
    if optiondict["dolinfitfilt"] or optiondict["docvrmap"] or optiondict["refinedelay"]:
        if optiondict["sLFOfiltmask"]:
            sLFOfiltmask = fitmask + 0.0
        else:
            sLFOfiltmask = np.ones_like(fitmask)
        if optiondict["dolinfitfilt"]:
            if optiondict["refinedelay"]:
                TimingLGR.info("Setting up for delay refinement and sLFO filtering")
                LGR.info("\n\nDelay refinement and sLFO filtering setup")
            else:
                TimingLGR.info("Setting up for sLFO filtering")
                LGR.info("\n\nsLFO filtering setup")
        elif optiondict["docvrmap"]:
            if optiondict["refinedelay"]:
                TimingLGR.info("Setting up for delay refinement and CVR map generation")
                LGR.info("\n\nDelay refinement and CVR mapping setup")
            else:
                TimingLGR.info("Setting up for CVR map generation")
                LGR.info("\n\nCVR mapping setup")
        else:
            TimingLGR.info("Setting up for delay refinement")
            LGR.info("\n\nDelay refinement setup")
        if (
            (optiondict["gausssigma"] > 0.0)
            or (optiondict["denoisesourcefile"] is not None)
            or optiondict["docvrmap"]
        ):
            if optiondict["denoisesourcefile"] is not None:
                LGR.info(
                    f"reading in {optiondict['denoisesourcefile']} for sLFO filter, please wait"
                )
                sourcename = optiondict["denoisesourcefile"]
                theinputdata = tide_voxelData.VoxelData(sourcename, timestep=optiondict["realtr"])
                theinputdata.setvalidtimes(validstart, validend)
                theinputdata.setvalidvoxels(validvoxels)

            fmri_data_valid = theinputdata.validdata() + 0.0

            if confound_blocks:
                # the reread data have not had the motion/confound regression yet
                LGR.info("reapplying confound regression to the reread data")
                dummy, dummy2, fmri_data_valid, dummy3 = regressconfounds(
                    rawconfoundregressors,
                    rawconfoundregressorlabels,
                    fmri_data_valid,
                    fmritr,
                    validstart,
                    validend,
                    optiondict,
                )

            if optiondict["docvrmap"]:
                # percent normalize the fmri data
                LGR.info("normalizing data for CVR map")
                themean = np.mean(fmri_data_valid, axis=1)
                fmri_data_valid /= themean[:, None]

            if optiondict["preservefiltering"]:
                LGR.info("reapplying temporal filters...")
                LGR.info(f"fmri_data_valid.shape: {fmri_data_valid.shape}")
                for i in range(len(validvoxels)):
                    filteredtc = theprefilter.apply(
                        optiondict["fmrifreq"], fmri_data_valid[i, :] + 0.0
                    )
                    fmri_data_valid[i, :] = filteredtc + 0.0
                LGR.info("...done")

            # move fmri_data_valid into shared memory
            if optiondict["sharedmem"]:
                tide_util.cleanup_shm(fmri_data_valid_shm)
                LGR.info("moving fmri data to shared memory")
                TimingLGR.info("Start moving fmri_data to shared memory")
                fmri_data_valid, fmri_data_valid_shm = tide_util.numpy2shared(
                    fmri_data_valid,
                    rt_floattype,
                    name=f"fmri_data_valid_regressionfilt_{optiondict['pid']}",
                )
                TimingLGR.info("End moving fmri_data to shared memory")
            theinputdata.unload()

        # allocate the arrays needed for sLFO filtering
        movingsignal, movingsignal_shm = tide_util.allocarray(
            internalvalidfmrishape,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"movingsignal_{optiondict['pid']}",
        )
        filtereddata, filtereddata_shm = tide_util.allocarray(
            internalvalidfmrishape,
            rt_outfloattype,
            shared=optiondict["sharedmem"],
            name=f"filtereddata_{optiondict['pid']}",
        )
        if optiondict["refinedelay"]:
            refinedfiltereddata, refinedfiltereddata_shm = tide_util.allocarray(
                internalvalidfmrishape,
                rt_outfloattype,
                shared=optiondict["sharedmem"],
                name=f"refinedfiltereddata_{optiondict['pid']}",
            )
        if optiondict["sharedmem"]:
            ramlocation = "in shared memory"
        else:
            ramlocation = "locally"

        optiondict["totalsLFOfilterbytes"] = movingsignal.nbytes + filtereddata.nbytes
        thesize, theunit = tide_util.format_bytes(optiondict["totalsLFOfilterbytes"])
        print(f"allocated {thesize:.3f} {theunit} {ramlocation} for sLFO filter")
        tide_util.logmem("before sLFO filter")

        if optiondict["dolinfitfilt"]:
            mode = "glm"
            optiondict["regressfiltthreshval"] = threshval
        else:
            # set the threshval to zero
            mode = "cvrmap"
            optiondict["regressfiltthreshval"] = 0.0

        if optiondict["debug"]:
            # dump the fmri input file going to sLFO filter
            if theinputdata.filetype != "text":
                outfmriarray = np.zeros(internalfmrishape, dtype=rt_floattype)
                theheader = theinputdata.copyheader(
                    numtimepoints=np.shape(outfmriarray)[1], tr=fmritr
                )
            else:
                theheader = None
                outfmriarray = None

            maplist = [
                (
                    fmri_data_valid,
                    "datatofilter",
                    "bold",
                    None,
                    "fMRI data that will be subjected to sLFO filtering",
                ),
            ]
            tide_io.savemaplist(
                outputname,
                maplist,
                validvoxels,
                nativefmrishape,
                theheader,
                bidsbasedict,
                filetype=theinputdata.filetype,
                rt_floattype=rt_floattype,
                cifti_hdr=theinputdata.cifti_hdr,
            )
        else:
            outfmriarray = None

        # refine the delay value prior to calculating the sLFO filter
        if optiondict["refinedelay"]:
            TimingLGR.info("Delay refinement start")
            LGR.info("\n\nDelay refinement")

            if optiondict["delayoffsetgausssigma"] < 0.0 and theinputdata.filetype != "text":
                # set gausssigma automatically
                optiondict["delayoffsetgausssigma"] = np.mean([xdim, ydim, slicethickness]) / 2.0

            (
                delayoffset,
                regressderivratios,
                medfiltregressderivratios,
                filteredregressderivratios,
                optiondict["delayoffsetMAD"],
            ) = tide_refineDelayMap.refineDelay(
                fmri_data_valid,
                initial_fmri_x,
                xdim,
                ydim,
                slicethickness,
                sLFOfiltmask,
                genlagtc,
                oversamptr,
                sLFOfitmean,
                rvalue,
                r2value,
                fitNorm,
                fitcoeff,
                lagtc,
                outputname,
                validvoxels,
                nativespaceshape,
                theinputdata,
                lagtimes,
                optiondict,
                LGR,
                TimingLGR,
                outputlevel=optiondict["outputlevel"],
                gausssigma=optiondict["delayoffsetgausssigma"],
                patchthresh=optiondict["delaypatchthresh"],
                mindelay=optiondict["mindelay"],
                maxdelay=optiondict["maxdelay"],
                numpoints=optiondict["numpoints"],
                histlen=optiondict["histlen"],
                rt_floattype=rt_floattype,
                debug=optiondict["debug"],
            )
            lagtimesrefined = lagtimes + delayoffset

            if optiondict["windowedrefinemasks"] is not None:
                windoweddelayoffsets = []
                for thetimemask in optiondict["windowedrefinemasks"]:
                    (
                        windoweddelayoffset,
                        dummy,
                        dummy,
                        dummy,
                        dummy,
                    ) = tide_refineDelayMap.refineDelay(
                        fmri_data_valid,
                        initial_fmri_x,
                        xdim,
                        ydim,
                        slicethickness,
                        sLFOfiltmask,
                        genlagtc,
                        oversamptr,
                        sLFOfitmean,
                        rvalue,
                        r2value,
                        fitNorm,
                        fitcoeff,
                        lagtc,
                        outputname,
                        validvoxels,
                        nativespaceshape,
                        theinputdata,
                        lagtimes,
                        optiondict,
                        LGR,
                        TimingLGR,
                        outputlevel=optiondict["outputlevel"],
                        gausssigma=optiondict["delayoffsetgausssigma"],
                        patchthresh=optiondict["delaypatchthresh"],
                        timemask=thetimemask,
                        mindelay=optiondict["mindelay"],
                        maxdelay=optiondict["maxdelay"],
                        numpoints=optiondict["numpoints"],
                        histlen=optiondict["histlen"],
                        rt_floattype=rt_floattype,
                        debug=optiondict["debug"],
                    )
                    windoweddelayoffsets.append(windoweddelayoffset)

            ####################################################
            #  Delay refinement end
            ####################################################

        # now calculate the sLFO filter or CVR map
        if optiondict["dolinfitfilt"] or optiondict["docvrmap"]:
            if optiondict["dolinfitfilt"]:
                TimingLGR.info("sLFO filtering start")
                LGR.info("\n\nsLFO filtering")
            else:
                TimingLGR.info("CVR map generation")
                LGR.info("\n\nCVR mapping")

            # calculate the initial raw and bandlimited mean normalized variance if we're going to filter the data
            # initialrawvariance = tide_math.imagevariance(fmri_data_valid, None, 1.0 / fmritr)
            initialvariance = tide_math.imagevariance(fmri_data_valid, theprefilter, 1.0 / fmritr)

            # now calculate the sLFO filter
            if optiondict["refinedelay"] and optiondict["filterwithrefineddelay"]:
                lagstouse = lagtimesrefined
            else:
                lagstouse = lagtimes
            voxelsprocessed_regressionfilt, regressorset, evset = (
                tide_regressfrommaps.regressfrommaps(
                    fmri_data_valid,
                    validvoxels,
                    initial_fmri_x,
                    lagstouse,
                    sLFOfiltmask,
                    genlagtc,
                    mode,
                    outputname,
                    oversamptr,
                    sLFOfitmean,
                    rvalue,
                    r2value,
                    fitNorm[:, : optiondict["regressderivs"] + 1],
                    fitcoeff[:, : optiondict["regressderivs"] + 1],
                    movingsignal,
                    lagtc,
                    filtereddata,
                    LGR,
                    TimingLGR,
                    optiondict["regressfiltthreshval"],
                    optiondict["saveminimumsLFOfiltfiles"],
                    nprocs_makelaggedtcs=optiondict["nprocs_makelaggedtcs"],
                    nprocs_regressionfilt=optiondict["nprocs_regressionfilt"],
                    regressderivs=optiondict["regressderivs"],
                    chunksize=optiondict["mp_chunksize"],
                    showprogressbar=optiondict["showprogressbar"],
                    alwaysmultiproc=optiondict["alwaysmultiproc"],
                    debug=optiondict["debug"],
                )
            )

            evcolnames = ["base"]
            if optiondict["regressderivs"] > 0:
                for i in range(1, optiondict["regressderivs"] + 1):
                    evcolnames.append(f"deriv_{str(i)}")

            tide_io.writebidstsv(
                f"{outputname}_desc-EV_timeseries",
                np.transpose(evset),
                1.0 / fmritr,
                columns=evcolnames,
                extraheaderinfo={"Description": "sLFO filter regressor set"},
                append=False,
            )

            # calculate the final raw and bandlimited mean normalized variance
            # finalrawvariance = tide_math.imagevariance(filtereddata, None, 1.0 / fmritr)
            finalvariance = tide_math.imagevariance(filtereddata, theprefilter, 1.0 / fmritr)

            divlocs = np.where(finalvariance > 0.0)
            varchange = np.zeros_like(initialvariance)
            varchange[divlocs] = 100.0 * (finalvariance[divlocs] / initialvariance[divlocs] - 1.0)

            # calculate the voxelwise mean of the filtered data
            lfofilteredmeanvalue = np.mean(
                filtereddata,
                axis=1,
            )

            LGR.info("End filtering operation")
            TimingLGR.info(
                "sLFO filtering end",
                {
                    "message2": voxelsprocessed_regressionfilt,
                    "message3": "voxels",
                },
            )
            if internalinitregressorincludemask is not None:
                thisincludemask = internalinitregressorincludemask[validvoxels]
            else:
                thisincludemask = None
            if internalinitregressorexcludemask is not None:
                thisexcludemask = internalinitregressorexcludemask[validvoxels]
            else:
                thisexcludemask = None

            tide_io.writebidstsv(
                f"{outputname}_desc-regionalpostfilter_timeseries",
                resampnonosref_y,
                meanfreq,
                columns=[f"sLFO"],
                extraheaderinfo={
                    "Description": "Regional timecourse averages after sLFO removal",
                },
                append=False,
            )
            if brainmask is not None:
                brainvec, dummy = tide_mask.saveregionaltimeseries(
                    "whole brain",
                    "brain",
                    filtereddata,
                    internalbrainmask[validvoxels],
                    meanfreq,
                    outputname,
                    filedesc="regionalpostfilter",
                    extrainfo="after sLFO removal",
                    suffix="_LFO",
                    filter=theprefilter,
                    debug=optiondict["debug"],
                )
            if internalinvbrainmask is None:
                regionalexcludemask = None
            else:
                regionalexcludemask = internalinvbrainmask[validvoxels]
            if graymask is not None:
                grayvec, dummy = tide_mask.saveregionaltimeseries(
                    "gray matter",
                    "GM",
                    filtereddata,
                    internalgraymask[validvoxels],
                    meanfreq,
                    outputname,
                    excludemask=regionalexcludemask,
                    filedesc="regionalpostfilter",
                    extrainfo="after sLFO removal",
                    suffix="_LFO",
                    filter=theprefilter,
                    debug=optiondict["debug"],
                )
            if whitemask is not None:
                whitevec, dummy = tide_mask.saveregionaltimeseries(
                    "white matter",
                    "WM",
                    filtereddata,
                    internalwhitemask[validvoxels],
                    meanfreq,
                    outputname,
                    excludemask=regionalexcludemask,
                    filedesc="regionalpostfilter",
                    extrainfo="after sLFO removal",
                    suffix="_LFO",
                    filter=theprefilter,
                    debug=optiondict["debug"],
                )
            if csfmask is not None:
                csfvec, dummy = tide_mask.saveregionaltimeseries(
                    "CSF",
                    "CSF",
                    filtereddata,
                    internalcsfmask[validvoxels],
                    meanfreq,
                    outputname,
                    excludemask=regionalexcludemask,
                    filedesc="regionalpostfilter",
                    extrainfo="after sLFO removal",
                    suffix="_LFO",
                    filter=theprefilter,
                    debug=optiondict["debug"],
                )
            tide_util.logmem("after sLFO filter")
            LGR.info("")
    else:
        outfmriarray = None
    ####################################################
    #  sLFO filtering end
    ####################################################

    # From here on the delays are only reported, so express them in acquisition time
    if sliceoffsets is not None:
        lagtimes = toacquisitiontime(lagtimes, sliceoffsets)
        if optiondict["refinedelay"]:
            lagtimesrefined = toacquisitiontime(lagtimesrefined, sliceoffsets)

    # Post refinement step 2 - make and save interesting histograms
    TimingLGR.info("Start saving histograms")
    namesuffix = "_desc-maxtime_hist"
    tide_stats.makeandsavehistogram(
        lagtimes[np.where(fitmask > 0)],
        optiondict["histlen"],
        0,
        outputname + namesuffix,
        displaytitle="Histogram of maximum correlation times",
        refine=False,
        dictvarname="laghist",
        thedict=optiondict,
    )
    namesuffix = "_desc-maxcorr_hist"
    tide_stats.makeandsavehistogram(
        lagstrengths[np.where(fitmask > 0)],
        optiondict["histlen"],
        0,
        outputname + namesuffix,
        displaytitle="Histogram of maximum correlation coefficients",
        therange=(0.0, 1.0),
        dictvarname="strengthhist",
        thedict=optiondict,
    )
    namesuffix = "_desc-maxwidth_hist"
    tide_stats.makeandsavehistogram(
        lagsigma[np.where(fitmask > 0)],
        optiondict["histlen"],
        1,
        outputname + namesuffix,
        displaytitle="Histogram of correlation peak widths",
        dictvarname="widthhist",
        thedict=optiondict,
    )
    namesuffix = "_desc-lfofilterR2_hist"
    if optiondict["dolinfitfilt"]:
        tide_stats.makeandsavehistogram(
            r2value[np.where(fitmask > 0)],
            optiondict["histlen"],
            1,
            outputname + namesuffix,
            displaytitle="Histogram of sLFO filter R2 values",
            dictvarname="R2hist",
            thedict=optiondict,
        )
    namesuffix = "_desc-lfofilterInbandVarianceChange_hist"
    if optiondict["dolinfitfilt"]:
        tide_stats.makeandsavehistogram(
            varchange[np.where(fitmask > 0)],
            optiondict["histlen"],
            1,
            outputname + namesuffix,
            displaytitle="Histogram of percent of inband variance removed by sLFO filter",
            dictvarname="varchangehist",
            thedict=optiondict,
        )

    TimingLGR.info("Finished saving histograms")

    # put some quality metrics into the info structure
    histpcts = [0.02, 0.25, 0.5, 0.75, 0.98]
    thetimepcts = tide_stats.getfracvals(lagtimes[np.where(fitmask > 0)], histpcts, nozero=False)
    thestrengthpcts = tide_stats.getfracvals(
        lagstrengths[np.where(fitmask > 0)], histpcts, nozero=False
    )
    thesigmapcts = tide_stats.getfracvals(lagsigma[np.where(fitmask > 0)], histpcts, nozero=False)
    if optiondict["refinedelay"]:
        therefinedtimepcts = tide_stats.getfracvals(
            lagtimesrefined[np.where(fitmask > 0)], histpcts, nozero=False
        )
    for i in range(len(histpcts)):
        optiondict[f"lagtimes_{str(int(np.round(100 * histpcts[i], 0))).zfill(2)}pct"] = (
            thetimepcts[i]
        )
        optiondict[f"lagstrengths_{str(int(np.round(100 * histpcts[i], 0))).zfill(2)}pct"] = (
            thestrengthpcts[i]
        )
        optiondict[f"lagsigma_{str(int(np.round(100 * histpcts[i], 0))).zfill(2)}pct"] = (
            thesigmapcts[i]
        )
        if optiondict["refinedelay"]:
            optiondict[
                f"lagtimesrefined_{str(int(np.round(100 * histpcts[i], 0))).zfill(2)}pct"
            ] = therefinedtimepcts[i]
    optiondict["fitmasksize"] = np.sum(fitmask)
    optiondict["fitmaskpct"] = 100.0 * optiondict["fitmasksize"] / optiondict["corrmasksize"]

    # Post refinement step 3 - save out all the important arrays to nifti files
    # write out the options used
    tide_io.writedicttojson(optiondict, f"{outputname}_desc-runoptions_info.json")

    # write the 3D maps that need to be remapped
    TimingLGR.info("Start saving maps")
    theheader = theinputdata.copyheader(numtimepoints=1)
    maxtimestats = tide_stats.regionstats(
        lagtimes,
        validvoxels,
        fitmask,
        internalbrainmask,
        internalgraymask,
        internalwhitemask,
        internalcsfmask,
    )
    maxcorrstats = tide_stats.regionstats(
        lagstrengths,
        validvoxels,
        fitmask,
        internalbrainmask,
        internalgraymask,
        internalwhitemask,
        internalcsfmask,
    )
    maxwidthstats = tide_stats.regionstats(
        lagsigma,
        validvoxels,
        fitmask,
        internalbrainmask,
        internalgraymask,
        internalwhitemask,
        internalcsfmask,
    )
    maxcorrsqstats = tide_stats.regionstats(
        R2,
        validvoxels,
        fitmask,
        internalbrainmask,
        internalgraymask,
        internalwhitemask,
        internalcsfmask,
    )
    savelist = [
        (lagtimes, "maxtime", "map", "second", "Lag time in seconds", maxtimestats),
        (
            timepercentile,
            "timepercentile",
            "map",
            "percent",
            "Percentile ranking of this voxels delay",
        ),
        (lagstrengths, "maxcorr", "map", None, "Maximum correlation strength", maxcorrstats),
        (lagsigma, "maxwidth", "map", "second", "Width of corrrelation peak", maxwidthstats),
        (
            R2,
            "maxcorrsq",
            "map",
            None,
            "Squared maximum correlation strength (proportion of variance explained)",
            maxcorrsqstats,
        ),
        (fitmask, "corrfit", "mask", None, "Voxels where correlation value was fit"),
        (failreason, "corrfitfailreason", "info", None, "Result codes for correlation fit"),
    ]
    if sliceoffsets is not None:
        savelist += [
            (
                sliceoffsets,
                "sliceoffset",
                "map",
                "second",
                "Slice acquisition time added to the delays in the maxtime maps",
            )
        ]
    MTT = np.square(lagsigma) - 0.5 * (optiondict["acwidth"] * optiondict["acwidth"])
    MTT = np.where(MTT > 0.0, MTT, 0.0)
    MTT = np.sqrt(MTT)
    savelist += [(MTT, "MTT", "map", "second", "Mean transit time (estimated)")]
    if optiondict["refinedelay"]:
        savelist += [
            (
                delayoffset,
                "delayoffset",
                "map",
                "second",
                "Delay offset correction from delay refinement",
            ),
            (
                lagtimesrefined,
                "maxtimerefined",
                "map",
                "second",
                "Lag time in seconds, refined",
            ),
        ]
        if (optiondict["outputlevel"] != "min") and (optiondict["outputlevel"] != "less"):
            savelist += [
                (
                    regressderivratios,
                    "regressderivratios",
                    "map",
                    None,
                    "Ratio of the first derivative of delayed sLFO to the delayed sLFO",
                ),
                (
                    medfiltregressderivratios,
                    "medfiltregressderivratios",
                    "map",
                    None,
                    "Median filtered version of the regressderivratios map",
                ),
                (
                    filteredregressderivratios,
                    "filteredregressderivratios",
                    "map",
                    None,
                    "regressderivratios, with outliers patched using median filtered data",
                ),
            ]
    if coherencepeakval is not None and coherencepeakfreq is not None:
        savelist += [
            (coherencepeakval, "coherencepeakval", "map", None, "Coherence peak value"),
            (coherencepeakfreq, "coherencepeakfreq", "map", None, "Coherence peak frequency"),
        ]
    tide_io.savemaplist(
        outputname,
        savelist,
        validvoxels,
        nativespaceshape,
        theheader,
        bidsbasedict,
        filetype=theinputdata.filetype,
        rt_floattype=rt_floattype,
        cifti_hdr=theinputdata.cifti_hdr,
    )
    namesuffix = "_desc-MTT_hist"
    tide_stats.makeandsavehistogram(
        MTT[np.where(fitmask > 0)],
        optiondict["histlen"],
        1,
        outputname + namesuffix,
        displaytitle="Histogram of correlation peak widths",
        dictvarname="MTThist",
        thedict=optiondict,
    )
    if coherencefunc is not None:
        del coherencefunc
        del coherencepeakval
        del coherencepeakfreq
        if optiondict["sharedmem"]:
            tide_util.cleanup_shm(coherencefunc_shm)
            tide_util.cleanup_shm(coherencepeakval_shm)
            tide_util.cleanup_shm(coherencepeakfreq_shm)

    # write the optional 3D maps that need to be remapped
    if optiondict["dolinfitfilt"] or optiondict["docvrmap"]:
        if optiondict["dolinfitfilt"]:
            varchangestats = tide_stats.regionstats(
                varchange,
                validvoxels,
                fitmask,
                internalbrainmask,
                internalgraymask,
                internalwhitemask,
                internalcsfmask,
            )
            maplist = [
                (
                    initialvariance,
                    "lfofilterInbandVarianceBefore",
                    "map",
                    None,
                    "Inband variance prior to filtering",
                ),
                (
                    finalvariance,
                    "lfofilterInbandVarianceAfter",
                    "map",
                    None,
                    "Inband variance after filtering",
                ),
                (
                    varchange,
                    "lfofilterInbandVarianceChange",
                    "map",
                    "percent",
                    "Change in inband variance after filtering, in percent",
                    varchangestats,
                ),
                # (
                #    lfofilteredmeanvalue,
                #    "lfofilterMean",
                #    "map",
                #    None,
                #    "Voxelwise mean of the sLFO filtered data",
                # ),
            ]
            if optiondict["saveminimumsLFOfiltfiles"]:
                lfofilterR2stats = tide_stats.regionstats(
                    r2value,
                    validvoxels,
                    fitmask,
                    internalbrainmask,
                    internalgraymask,
                    internalwhitemask,
                    internalcsfmask,
                )
                maplist += [
                    (
                        r2value,
                        "lfofilterR2",
                        "map",
                        None,
                        "Squared R value of the sLFO fit (proportion of variance explained)",
                        lfofilterR2stats,
                    ),
                ]
            if optiondict["savenormalsLFOfiltfiles"]:
                maplist += [
                    (rvalue, "lfofilterR", "map", None, "R value of the sLFO fit"),
                    (sLFOfitmean, "lfofilterMean", "map", None, "Intercept from sLFO fit"),
                ]
                if optiondict["regressderivs"] > 0:
                    maplist += [
                        (fitcoeff[:, 0], "lfofilterCoeff", "map", None, "Fit coefficient"),
                        (
                            fitNorm[:, 0],
                            "lfofilterNorm",
                            "map",
                            None,
                            "Normalized fit coefficient",
                        ),
                    ]
                    for thederiv in range(1, optiondict["regressderivs"] + 1):
                        maplist += [
                            (
                                fitcoeff[:, thederiv],
                                f"lfofilterCoeffDeriv{thederiv}",
                                "map",
                                None,
                                f"Fit coefficient for temporal derivative {thederiv}",
                            ),
                            (
                                fitNorm[:, thederiv],
                                f"lfofilterNormDeriv{thederiv}",
                                "map",
                                None,
                                f"Normalized fit coefficient for temporal derivative {thederiv}",
                            ),
                        ]
                else:
                    maplist += [
                        (
                            fitcoeff[:, : optiondict["regressderivs"] + 1],
                            "lfofilterCoeff",
                            "map",
                            None,
                            "Fit coefficient",
                        ),
                        (
                            fitNorm[:, : optiondict["regressderivs"] + 1],
                            "lfofilterNorm",
                            "map",
                            None,
                            "Normalized fit coefficient",
                        ),
                    ]
                init_std_valid = init_std[validvoxels] + 0.0
                init_skew_valid = init_skew[validvoxels] + 0.0
                init_kurtosis_valid = init_kurtosis[validvoxels] + 0.0
                maplist += [
                    (init_std_valid, "initialStd", "map", None, "Std of the raw input data"),
                    (
                        init_skew_valid,
                        "initialSkewness",
                        "map",
                        None,
                        "Skewness of the raw input data",
                    ),
                    (
                        init_kurtosis_valid,
                        "initialKurtosis",
                        "map",
                        None,
                        "Kurtosis of the raw input data",
                    ),
                ]
                (
                    final_min_valid,
                    final_max_valid,
                    final_mean_valid,
                    final_std_valid,
                    final_median_valid,
                    final_MAD_valid,
                    final_skew_valid,
                    final_kurtosis_valid,
                ) = tide_stats.fmristats(filtereddata)
                maplist += [
                    (
                        final_std_valid,
                        "lfofilterCleanedStd",
                        "map",
                        None,
                        "Std of the sLFO cleaned data",
                    ),
                    (
                        final_skew_valid,
                        "lfofilterCleanedSkewness",
                        "map",
                        None,
                        "Skewness of the sLFO cleaned data",
                    ),
                    (
                        final_kurtosis_valid,
                        "lfofilterCleanedKurtosis",
                        "map",
                        None,
                        "Kurtosis of the sLFO cleaned data",
                    ),
                ]
        else:
            maplist = [
                (
                    initialvariance,
                    "lfofilterInbandVarianceBefore",
                    "map",
                    None,
                    "Inband variance prior to filtering",
                ),
                (
                    finalvariance,
                    "lfofilterInbandVarianceAfter",
                    "map",
                    None,
                    "Inband variance after filtering",
                ),
                (
                    varchange,
                    "CVRVariance",
                    "map",
                    None,
                    "Percentage of inband variance attributable to CVR regressor",
                ),
                (rvalue, "CVRR", "map", None, "R value of the sLFO fit"),
                (
                    r2value,
                    "CVRR2",
                    "map",
                    None,
                    "Squared R value of the sLFO fit (proportion of variance explained)",
                ),
                (
                    fitcoeff[:, 0],
                    "CVR",
                    "map",
                    "percent",
                    "Percent signal change due to the CVR regressor",
                ),
            ]

        tide_io.savemaplist(
            outputname,
            maplist,
            validvoxels,
            nativespaceshape,
            theheader,
            bidsbasedict,
            filetype=theinputdata.filetype,
            rt_floattype=rt_floattype,
            cifti_hdr=theinputdata.cifti_hdr,
        )

        # save remaining sLFO filter files before overwriting them
        # now save all the files that are of the same length as the input data file and masked
        if outfmriarray is None:
            outfmriarray = np.zeros(internalfmrishape, dtype=rt_floattype)
        theheader = theinputdata.copyheader(numtimepoints=np.shape(outfmriarray)[1], tr=fmritr)
        maplist = []
        if optiondict["saveallsLFOfiltfiles"] and (
            optiondict["dolinfitfilt"] or optiondict["docvrmap"]
        ):
            if optiondict["regressderivs"] > 0:
                maplist += [
                    (
                        regressorset[:, :, 0],
                        "lfofilterEV",
                        "bold",
                        None,
                        "Shifted sLFO regressor to filter",
                    ),
                ]
                for thederiv in range(1, optiondict["regressderivs"] + 1):
                    maplist += [
                        (
                            regressorset[:, :, thederiv],
                            f"lfofilterEVDeriv{thederiv}",
                            "bold",
                            None,
                            f"Time derivative {thederiv} of shifted sLFO regressor",
                        ),
                    ]
            else:
                maplist += [
                    (
                        regressorset,
                        "lfofilterEV",
                        "bold",
                        None,
                        "Shifted sLFO regressor to filter",
                    ),
                ]

        if (optiondict["passes"] > 1) or optiondict["dofinalrefine"]:
            if optiondict["savelagregressors"]:
                if theRegressorRefiner is None:
                    raise RuntimeError("No refiner is available to save lag regressors")
                maplist += [
                    (
                        (theRegressorRefiner.getpaddedshiftedtcs())[:, numpadtrs:-numpadtrs],
                        "shiftedtcs",
                        "bold",
                        None,
                        "The filtered input fMRI data, in voxels used for refinement, time shifted by the negated delay in every voxel so that the moving blood component is aligned.",
                    ),
                ]

        if optiondict["dolinfitfilt"]:
            if optiondict["saveminimumsLFOfiltfiles"]:
                maplist += [
                    (
                        filtereddata,
                        "lfofilterCleaned",
                        "bold",
                        None,
                        "fMRI data with sLFO signal filtered out",
                    ),
                ]
            if optiondict["savemovingsignal"]:
                maplist += [
                    (
                        movingsignal,
                        "lfofilterRemoved",
                        "bold",
                        None,
                        "sLFO signal filtered out of this voxel",
                    ),
                ]

                # save a pseudofile if we're going to
                if optiondict["makepseudofile"]:
                    pseudofile = makepseudodata(meanvalue, movingsignal, validvoxels)
                    maplist.append((pseudofile, "pseudofile", "bold", None, None))

        # save maps in the current output list
        if len(maplist) > 0:
            tide_io.savemaplist(
                outputname,
                maplist,
                validvoxels,
                nativefmrishape,
                theheader,
                bidsbasedict,
                filetype=theinputdata.filetype,
                rt_floattype=rt_floattype,
                cifti_hdr=theinputdata.cifti_hdr,
            )

        if optiondict["refinedelay"]:
            # filter the fmri data to the lfo band
            print("filtering fmri_data to sLFO band")
            for i in range(fmri_data_valid.shape[0]):
                fmri_data_valid[i, :] = theprefilter.apply(
                    optiondict["fmrifreq"], fmri_data_valid[i, :]
                )

            print("rerunning sLFO fit to get filtered R value")
            dummy, dummy, dummy = tide_regressfrommaps.regressfrommaps(
                fmri_data_valid,
                validvoxels,
                initial_fmri_x,
                lagstouse,
                sLFOfiltmask,
                genlagtc,
                mode,
                outputname,
                oversamptr,
                sLFOfitmean,
                rvalue,
                r2value,
                fitNorm[:, : optiondict["regressderivs"] + 1],
                fitcoeff[:, : optiondict["regressderivs"] + 1],
                movingsignal,
                lagtc,
                filtereddata,
                LGR,
                TimingLGR,
                0.0,  # fmri_data has been bandpass filtered; original amplitude threshold is invalid
                optiondict["saveminimumsLFOfiltfiles"],
                nprocs_makelaggedtcs=optiondict["nprocs_makelaggedtcs"],
                nprocs_regressionfilt=optiondict["nprocs_regressionfilt"],
                regressderivs=optiondict["regressderivs"],
                chunksize=optiondict["mp_chunksize"],
                showprogressbar=optiondict["showprogressbar"],
                alwaysmultiproc=optiondict["alwaysmultiproc"],
                debug=optiondict["debug"],
            )

            maplist = [
                (
                    rvalue,
                    "maxcorrrefined",
                    "map",
                    None,
                    "R value of the inband sLFO fit, with sign",
                ),
            ]

            tide_io.savemaplist(
                outputname,
                maplist,
                validvoxels,
                nativespaceshape,
                theheader,
                bidsbasedict,
                filetype=theinputdata.filetype,
                rt_floattype=rt_floattype,
                cifti_hdr=theinputdata.cifti_hdr,
            )

        del fmri_data_valid
        if optiondict["sharedmem"]:
            tide_util.cleanup_shm(fmri_data_valid_shm)

        del sLFOfitmean
        del rvalue
        del r2value
        del fitcoeff
        del fitNorm
        del initialvariance
        del finalvariance
        del varchange
        if optiondict["sharedmem"]:
            tide_util.cleanup_shm(sLFOfitmean_shm)
            tide_util.cleanup_shm(rvalue_shm)
            tide_util.cleanup_shm(r2value_shm)
            tide_util.cleanup_shm(fitcoeff_shm)
            tide_util.cleanup_shm(fitNorm_shm)

    # write the 3D maps that don't need to be remapped
    if theinputdata.filetype != "nifti":
        unfiltmeanvalue = meanvalue
    maplist = [
        (
            unfiltmeanvalue,
            "unfiltmean",
            "map",
            None,
            "Voxelwise mean of fmri data before smoothing",
        ),
        (meanvalue, "mean", "map", None, "Voxelwise mean of fmri data"),
        (stddevvalue, "std", "map", None, "Voxelwise standard deviation of fmri data"),
        (covvalue, "CoV", "map", None, "Voxelwise coefficient of variation of fmri data"),
    ]
    if brainmask is not None:
        maplist.append((brainmask, "brainmask", "mask", None, "Brain mask"))
    if graymask is not None:
        maplist.append((graymask, "GM", "mask", None, "Gray matter mask"))
    if whitemask is not None:
        maplist.append((whitemask, "WM", "mask", None, "White matter mask"))
    if csfmask is not None:
        maplist.append((csfmask, "CSF", "mask", None, "CSF mask"))
    tide_io.savemaplist(
        outputname,
        maplist,
        None,
        nativespaceshape,
        theheader,
        bidsbasedict,
        filetype=theinputdata.filetype,
        rt_floattype=rt_floattype,
        cifti_hdr=theinputdata.cifti_hdr,
    )
    del meanvalue
    del unfiltmeanvalue

    if optiondict["numestreps"] > 0:
        masklist = []

        # we can only calculate this map if we have enough data for a good fit, and the fit succeeded
        if optiondict["numestreps"] >= 1000 and optiondict["similaritymetric"] != "mutualinfo":
            if sigfit is not None:
                neglogpmax = np.log10(optiondict["numestreps"])
                # generate a neglogp map
                neglog10pmap = np.zeros_like(lagstrengths)
                for voxel in range(neglog10pmap.shape[0]):
                    # with --bipolar the null fit is of the peak magnitude, so look
                    # up the magnitude, or every negative correlation gets p = 1
                    neglog10pmap[voxel] = tide_stats.neglog10pfromr(
                        (
                            np.fabs(lagstrengths[voxel])
                            if optiondict["bipolar"]
                            else lagstrengths[voxel]
                        ),
                        sigfit,
                        neglogpmax=neglogpmax,
                        debug=optiondict["debug"],
                    )
                masklist += [
                    (
                        neglog10pmap.copy(),
                        "neglog10p",
                        "map",
                        None,
                        f"Negative log(10) of the p value of the r at each voxel",
                    )
                ]

            tide_io.savemaplist(
                outputname,
                masklist,
                validvoxels,
                nativespaceshape,
                theheader,
                bidsbasedict,
                filetype=theinputdata.filetype,
                rt_floattype=rt_floattype,
                cifti_hdr=theinputdata.cifti_hdr,
            )
        del masklist

    if (optiondict["passes"] > 1 or optiondict["initregressorpreselect"]) and optiondict[
        "refinestopreason"
    ] != "emptymask":
        if theRegressorRefiner is None:
            raise RuntimeError("No refiner is available to save the refinement mask")
        refinemask = theRegressorRefiner.getrefinemask()
        if optiondict["initregressorpreselect"]:
            masklist = [
                (
                    refinemask,
                    "initregressorpreselect",
                    "mask",
                    None,
                    "I really don't know what this file is for",
                )
            ]
        else:
            masklist = [(refinemask, "refine", "mask", None, "Voxels used for refinement")]
        tide_io.savemaplist(
            outputname,
            masklist,
            validvoxels,
            nativespaceshape,
            theheader,
            bidsbasedict,
            filetype=theinputdata.filetype,
            rt_floattype=rt_floattype,
            cifti_hdr=theinputdata.cifti_hdr,
        )
        del refinemask

    # clean up arrays that will no longer be needed
    del lagtimes
    del lagstrengths
    del lagsigma
    del R2
    del fitmask

    # now do the 4D maps of the similarity function and friends
    if optiondict["similaritymetric"] == "riptide":
        theheader = theinputdata.copyheader(
            numtimepoints=np.shape(outcorrarray)[1],
            tr=riptidedelays[1] - riptidedelays[0],
            toffset=(riptidedelays[0]),
        )
    else:
        theheader = theinputdata.copyheader(
            numtimepoints=np.shape(outcorrarray)[1],
            tr=corrtr,
            toffset=(corrscale[corrorigin - lagmininpts]),
        )

    if (
        optiondict["savecorrout"]
        or (optiondict["outputlevel"] != "min")
        and (optiondict["outputlevel"] != "less")
    ):
        maplist = [
            (corrout, "corrout", "info", "second", "Correlation function"),
        ]
        if optiondict["savegaussout"]:
            maplist += [
                (gaussout, "gaussout", "info", "second", "Simulated correlation function"),
                (
                    windowout,
                    "corrfitwindow",
                    "info",
                    "second",
                    "The search window for the correlation peak fit",
                ),
            ]
        tide_io.savemaplist(
            outputname,
            maplist,
            validvoxels,
            nativecorrshape,
            theheader,
            bidsbasedict,
            filetype=theinputdata.filetype,
            rt_floattype=rt_floattype,
            cifti_hdr=theinputdata.cifti_hdr,
        )
    del windowout
    del gaussout
    del corrout
    del outcorrarray
    if optiondict["sharedmem"]:
        tide_util.cleanup_shm(windowout_shm)
        tide_util.cleanup_shm(gaussout_shm)
        tide_util.cleanup_shm(corrout_shm)
        tide_util.cleanup_shm(outcorrarray_shm)

    # clean up
    if optiondict["passes"] > 1 and theRegressorRefiner is not None:
        theRegressorRefiner.cleanup()
    if optiondict["dolinfitfilt"]:
        del lagtc
        del filtereddata
        del movingsignal
        if optiondict["sharedmem"]:
            tide_util.cleanup_shm(lagtc_shm)
            tide_util.cleanup_shm(filtereddata_shm)
            tide_util.cleanup_shm(movingsignal_shm)

    TimingLGR.info("Finished saving maps")
    LGR.info("done")

    TimingLGR.info("Done")

    # Post refinement step 5 - process and save timing information
    nodeline = " ".join(
        [
            "Processed on",
            platform.node(),
            "(",
            optiondict["release_version"] + ",",
            optiondict["git_date"],
            ")",
        ]
    )

    optiondict["platform_information"] = nodeline
    tide_util.logmem("status")

    # shut down logging
    logging.shutdown()

    # reformat timing information and delete the unformatted version
    timingdata, optiondict["totalruntime"] = tide_util.proctiminglogfile(
        f"{outputname}_runtimings.tsv"
    )
    tide_io.writevec(
        timingdata,
        f"{outputname}_desc-formattedruntimings_info.tsv",
    )
    Path(f"{outputname}_runtimings.tsv").unlink(missing_ok=True)
    if optiondict["showtimings"]:
        for line in timingdata:
            print(line)

    # save pyfftw wisdom
    tide_util.savewisdom(optiondict["pyfftw_wisdom"])

    # show fft cache information
    if optiondict["debug"]:
        showfftcache()

    # do a final save of the options file
    optiondict["currentstage"] = "done"
    tide_io.writedicttojson(optiondict, f"{outputname}_desc-runoptions_info.json")

    # shut down the loggers
    for thelogger in [LGR, ErrorLGR, TimingLGR]:
        handlers = thelogger.handlers[:]
        for handler in handlers:
            thelogger.removeHandler(handler)
            handler.close()

    # delete the canary file
    Path(f"{outputname}_ISRUNNING.txt").unlink()

    # create the finished file
    Path(f"{outputname}_DONE.txt").touch()
