#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
#   Copyright 2024-2026 Blaise Frederick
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
import argparse
import copy
import logging
import os
import platform
import sys
import time
from argparse import Namespace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

import rapidtide.filter as tide_filt
import rapidtide.io as tide_io
import rapidtide.maskutil as tide_mask
import rapidtide.miscmath as tide_math
import rapidtide.multiproc as tide_multiproc
import rapidtide.resample as tide_resample
import rapidtide.stats as tide_stats
import rapidtide.util as tide_util
import rapidtide.voxelData as tide_voxelData
import rapidtide.workflows.parser_funcs as pf
import rapidtide.workflows.refineDelayMap as tide_refineDelayMap
import rapidtide.workflows.regressfrommaps as tide_regressfrommaps

from .rapidtide_parser import DEFAULT_REGRESSIONFILTDERIVS
from .utils import setup_logger


# Create a sentinel.
# from https://stackoverflow.com/questions/58594956/find-out-which-arguments-were-passed-explicitly-in-argparse
class _Sentinel:
    pass


sentinel = _Sentinel()
LGR = logging.getLogger(__name__)
ErrorLGR = logging.getLogger("ERROR")
TimingLGR = logging.getLogger("TIMING")

DEFAULT_REGRESSIONFILTDERIVS = 0
DEFAULT_PATCHTHRESH = 3.0
DEFAULT_REFINEDELAYMINDELAY = -5.0
DEFAULT_REFINEDELAYMAXDELAY = 5.0
DEFAULT_REFINEDELAYNUMPOINTS = 501
DEFAULT_DELAYOFFSETSPATIALFILT = -1


def _get_parser() -> Any:
    """
    Argument parser for glmfilt.

    This function constructs and returns an `argparse.ArgumentParser` object configured
    for the `glmfilt` command-line tool, which performs sLFO (spatially localized
    filter) filtering using maps generated from a previous rapidtide analysis.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser for the glmfilt command-line interface.

    Notes
    -----
    The parser includes both standard and experimental options. Experimental options
    are not fully tested and may not work as expected.

    Examples
    --------
    >>> parser = _get_parser()
    >>> args = parser.parse_args(['fmri.nii', 'dataset_root'])
    >>> print(args.fmrifile)
    'fmri.nii'
    """
    parser = argparse.ArgumentParser(
        prog="retroregress",
        description="Do the rapidtide sLFO filtering using the maps generated from a previous analysis.",
        allow_abbrev=False,
    )

    # Required arguments
    parser.add_argument(
        "fmrifile",
        type=lambda x: pf.is_valid_file(parser, x),
        help="The name of 4D nifti fmri file to filter.",
    )
    parser.add_argument(
        "datafileroot",
        type=str,
        help="The root name of the previously run rapidtide dataset (everything up to but not including the underscore.)",
    )
    parser.add_argument(
        "--alternateoutput",
        dest="alternateoutput",
        type=str,
        help="Alternate output root (if not specified, will use the same root as the previous dataset).",
        default=None,
    )
    parser.add_argument(
        "--regressderivs",
        dest="regressderivs",
        action="store",
        type=lambda x: pf.is_int(parser, x, minval=0),
        metavar="NDERIVS",
        help=(
            f"When doing final GLM, include derivatives up to NDERIVS order. Default is {DEFAULT_REGRESSIONFILTDERIVS}"
        ),
        default=DEFAULT_REGRESSIONFILTDERIVS,
    )
    parser.add_argument(
        "--nprocs",
        dest="nprocs",
        action="store",
        type=int,
        metavar="NPROCS",
        help=(
            "Use NPROCS worker processes for multiprocessing. "
            "Setting NPROCS to less than 1 sets the number of "
            "worker processes to n_cpus."
        ),
        default=1,
    )
    parser.add_argument(
        "--numskip",
        dest="numskip",
        action="store",
        type=lambda x: pf.is_int(parser, x, minval=0),
        metavar="NUMSKIP",
        help=("Skip NUMSKIP points at the beginning of the fmri file."),
        default=0,
    )
    parser.add_argument(
        "--outputlevel",
        dest="outputlevel",
        action="store",
        type=str,
        choices=["min", "less", "normal", "more", "max", "onlyregressors"],
        help=(
            "The level of file output produced.  'min' produces only absolutely essential files, 'less' adds in "
            "the sLFO filtered data (rather than just filter efficacy metrics), 'normal' saves what you "
            "would typically want around for interactive data exploration, "
            "'more' adds files that are sometimes useful, and 'max' outputs anything you might possibly want. "
            "Selecting 'max' will produce ~3x your input datafile size as output.  'onlyregressors' will ONLY generate the "
            "voxelwise timecourses to filter and save them without actually running the filter. "
            f'Default is "normal".'
        ),
        default="normal",
    )
    parser.add_argument(
        "--noprogressbar",
        dest="showprogressbar",
        action="store_false",
        help=("Will disable showing progress bars (helpful if stdout is going to a file)."),
        default=True,
    )
    parser.add_argument(
        "--makepseudofile",
        dest="makepseudofile",
        action="store_true",
        help=("Make a simulated input file from the mean and the movingsignal."),
        default=False,
    )
    parser.add_argument(
        "--norefinedelay",
        dest="refinedelay",
        action="store_false",
        help=("Do not calculate a refined delay map using GLM information."),
        default=True,
    )
    parser.add_argument(
        "--norefinecorr",
        dest="refinecorr",
        action="store_false",
        help=(
            "Don't recalculate the maxcorr map using GLM coefficient of determination from bandpassed data."
        ),
        default=True,
    )
    parser.add_argument(
        "--nofilterwithrefineddelay",
        dest="filterwithrefineddelay",
        action="store_false",
        help=("Do not use the refined delay in sLFO filter."),
        default=True,
    )
    parser.add_argument(
        "--delaypatchthresh",
        dest="delaypatchthresh",
        action="store",
        type=float,
        metavar="NUMMADs",
        help=(
            "Maximum number of robust standard deviations to permit in the offset delay refine map. "
            f"Default is {DEFAULT_PATCHTHRESH}"
        ),
        default=DEFAULT_PATCHTHRESH,
    )
    parser.add_argument(
        "--delayoffsetspatialfilt",
        dest="delayoffsetgausssigma",
        action="store",
        type=float,
        metavar="GAUSSSIGMA",
        help=(
            "Spatially filter fMRI data prior to calculating delay offsets "
            "using GAUSSSIGMA in mm.  Set GAUSSSIGMA negative "
            "to have rapidtide set it to half the mean voxel "
            "dimension (a rule of thumb for a good value)."
        ),
        default=DEFAULT_DELAYOFFSETSPATIALFILT,
    )
    parser.add_argument(
        "--debug",
        dest="debug",
        action="store_true",
        help=("Output lots of helpful information."),
        default=False,
    )
    parser.add_argument(
        "--focaldebug",
        dest="focaldebug",
        action="store_true",
        help=("Output lots of helpful information on a limited subset of operations."),
        default=False,
    )
    parser.add_argument(
        "--sLFOfiltmask",
        dest="sLFOfiltmask",
        action="store_true",
        help=("Limit sLFO filter to fit voxels."),
        default=False,
    )
    experimental = parser.add_argument_group(
        "Experimental options (not fully tested, or not tested at all, may not work).  Beware!"
    )

    return parser


def retroregress(args: Any) -> None:
    """
    Perform retrospective regression analysis on fMRI data to filter out slow
    physiological noise (sLFO).

    This function applies a retrospective regression approach to remove slow
    physiological noise from fMRI data. It uses a delayed sLFO regressor to
    model and remove the noise, optionally refining the delay using temporal
    derivatives of the regressor.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments parsed by argparse. Expected attributes include:
        - data_root : str
            Root path for input data files
        - output_prefix : str
            Prefix for output files
        - filter_type : str
            Type of filtering to apply (e.g., 'bandpass')
        - filter_low : float
            Low cutoff frequency for filtering
        - filter_high : float
            High cutoff frequency for filtering
        - regress_derivs : int
            Number of temporal derivatives to include in the regressor
        - refinedelay : bool
            Whether to refine the delay using temporal derivatives
        - refinecorr : bool
            Whether to compute correlation refinement
        - savemovingsignal : bool
            Whether to save the filtered signal
        - savenormalsLFOfiltfiles : bool
            Whether to save standard output files
        - saveminimumsLFOfiltfiles : bool
            Whether to save minimum output files
        - saveallsLFOfiltfiles : bool
            Whether to save all output files
        - makepseudofile : bool
            Whether to create a pseudo-file
        - nprocs : int
            Number of processes to use
        - debug : bool
            Enable debug mode
        - focaldebug : bool
            Enable focal debug mode

    Returns
    -------
    None
        This function does not return a value but writes output files to disk.

    Notes
    -----
    The function performs the following steps:
    1. Reads input data files including mean image, correlation mask, and processed mask
    2. Applies temporal filtering to the input data
    3. Performs GLM regression using delayed sLFO regressors
    4. Refines delay if requested using temporal derivatives
    5. Saves output files including filtered data, regressors, and timing information

    Examples
    --------
    >>> import argparse
    >>> args = argparse.Namespace(
    ...     data_root='path/to/data',
    ...     output_prefix='output',
    ...     filter_type='bandpass',
    ...     filter_low=0.01,
    ...     filter_high=0.1,
    ...     regress_derivs=2,
    ...     refinedelay=True,
    ...     refinecorr=False,
    ...     savemovingsignal=True,
    ...     savenormalsLFOfiltfiles=True,
    ...     saveminimumsLFOfiltfiles=True,
    ...     saveallsLFOfiltfiles=False,
    ...     makepseudofile=False,
    ...     nprocs=4,
    ...     debug=False,
    ...     focaldebug=False
    ... )
    >>> retroregress(args)
    """
    # get the pid of the parent process
    args.pid = os.getpid()

    # specify the output name
    if args.alternateoutput is None:
        outputname = args.datafileroot
    else:
        outputname = args.alternateoutput

    # start the loggers low that we know the output name
    sh = logging.StreamHandler()
    if args.debug:
        logging.basicConfig(level=logging.DEBUG, handlers=[sh])
    else:
        logging.basicConfig(level=logging.INFO, handlers=[sh])
    # Set up loggers for workflow
    setup_logger(
        logger_filename=f"{outputname}_retrolog.txt",
        timing_filename=f"{outputname}_retroruntimings.tsv",
        error_filename=f"{outputname}_retroerrorlog.txt",
        isverbose=False,
        debug=args.debug,
    )
    TimingLGR.info("Start")
    LGR.info(f"starting retroregress")

    # set some global values
    args.mindelay = DEFAULT_REFINEDELAYMINDELAY
    args.maxdelay = DEFAULT_REFINEDELAYMAXDELAY
    args.numpoints = DEFAULT_REFINEDELAYNUMPOINTS

    if args.outputlevel == "min":
        args.saveminimumsLFOfiltfiles = False
        args.savenormalsLFOfiltfiles = False
        args.savemovingsignal = False
        args.saveallsLFOfiltfiles = False
        args.saveEVsandquit = False
    elif args.outputlevel == "less":
        args.saveminimumsLFOfiltfiles = True
        args.savenormalsLFOfiltfiles = False
        args.savemovingsignal = False
        args.saveallsLFOfiltfiles = False
        args.saveEVsandquit = False
    elif args.outputlevel == "normal":
        args.saveminimumsLFOfiltfiles = True
        args.savenormalsLFOfiltfiles = True
        args.savemovingsignal = False
        args.saveallsLFOfiltfiles = False
        args.saveEVsandquit = False
    elif args.outputlevel == "more":
        args.saveminimumsLFOfiltfiles = True
        args.savenormalsLFOfiltfiles = True
        args.savemovingsignal = True
        args.saveallsLFOfiltfiles = False
        args.saveEVsandquit = False
    elif args.outputlevel == "max":
        args.saveminimumsLFOfiltfiles = True
        args.savenormalsLFOfiltfiles = True
        args.savemovingsignal = True
        args.saveallsLFOfiltfiles = True
        args.saveEVsandquit = False
    elif args.outputlevel == "onlyregressors":
        args.saveminimumsLFOfiltfiles = False
        args.savenormalsLFOfiltfiles = False
        args.savemovingsignal = False
        args.saveallsLFOfiltfiles = False
        args.saveEVsandquit = True
    else:
        print(f"illegal output level {args.outputlevel}")
        sys.exit()

    # save the raw and formatted command lines
    argstowrite = sys.argv
    thecommandline = " ".join(sys.argv[1:])
    tide_io.writevec(np.asarray([thecommandline]), f"{outputname}_retrocommandline.txt")
    formattedcommandline = []
    for thetoken in argstowrite[0:3]:
        formattedcommandline.append(thetoken)
    for thetoken in argstowrite[3:]:
        if thetoken[0:2] == "--":
            formattedcommandline.append(thetoken)
        else:
            formattedcommandline[-1] += " " + thetoken
    for i in range(len(formattedcommandline)):
        if i > 0:
            prefix = "    "
        else:
            prefix = ""
        if i < len(formattedcommandline) - 1:
            suffix = " \\"
        else:
            suffix = ""
        formattedcommandline[i] = prefix + formattedcommandline[i] + suffix
    tide_io.writevec(
        np.asarray(formattedcommandline), f"{outputname}_retroformattedcommandline.txt"
    )

    if args.nprocs < 1:
        args.nprocs = tide_multiproc.maxcpus()
    # don't use shared memory if there is only one process
    if args.nprocs == 1:
        usesharedmem = False
    else:
        usesharedmem = True

    # read the runoptions file, update if necessary
    print("reading runoptions")
    runoptionsfile = f"{args.datafileroot}_desc-runoptions_info"
    therunoptions = tide_io.readoptionsfile(runoptionsfile)
    sublist = (
        ("retroglmcompatible", "retroregresscompatible"),
        ("glmthreshval", "regressfiltthreshval"),
    )
    therunoptions["singleproc_regressionfilt"] = False
    therunoptions["nprocs_regressionfilt"] = args.nprocs
    for subpair in sublist:
        try:
            therunoptions[subpair[1]] = therunoptions[subpair[0]]
            print(f"substituting {subpair[1]} for {subpair[0]} in runoptions")
        except KeyError:
            pass

    try:
        candoretroregress = therunoptions["retroregresscompatible"]
    except KeyError:
        print(
            f"based on {runoptionsfile}, this rapidtide dataset does not support retrospective GLM calculation"
        )
        sys.exit()

    if therunoptions["internalprecision"] == "double":
        rt_floattype = np.dtype(np.float64)
    else:
        rt_floattype = np.dtype(np.float32)

    # set the output precision
    if therunoptions["outputprecision"] == "double":
        rt_outfloattype = np.dtype(np.float64)
    else:
        rt_outfloattype = np.dtype(np.float32)
    therunoptions["saveminimumsLFOfiltfiles"] = args.saveminimumsLFOfiltfiles

    # read the fmri input files
    print("reading fmrifile")
    theinputdata = tide_voxelData.VoxelData(args.fmrifile)
    xsize, ysize, numslices, timepoints = theinputdata.getdims()
    xdim, ydim, slicethickness, fmritr = theinputdata.getsizes()
    fmri_header = theinputdata.copyheader()
    fmri_data = theinputdata.byvol()
    numspatiallocs = theinputdata.numspatiallocs

    # create the canary file
    Path(f"{outputname}_RETROISRUNNING.txt").touch()

    if args.debug:
        print(f"{fmri_data.shape=}")
    fmri_data_spacebytime = theinputdata.byvoxel()
    if args.debug:
        print(f"{fmri_data_spacebytime.shape=}")

    # read the processed mask
    print("reading procfit maskfile")
    procmaskfile = f"{args.datafileroot}_desc-processed_mask.nii.gz"
    (
        procmask_input,
        procmask,
        procmask_header,
        procmask_dims,
        procmask_sizes,
    ) = tide_io.readfromnifti(procmaskfile)
    if not tide_io.checkspacematch(fmri_header, procmask_header):
        raise ValueError("procmask dimensions do not match fmri dimensions")
    procmask_spacebytime = procmask.reshape((numspatiallocs))
    if args.debug:
        print(f"{procmask_spacebytime.shape=}")
        print(f"{tide_stats.getmasksize(procmask_spacebytime)=}")

    # read the corrfit mask
    print("reading corrfit maskfile")
    corrmaskfile = f"{args.datafileroot}_desc-corrfit_mask.nii.gz"
    (
        corrmask_input,
        corrmask,
        corrmask_header,
        corrmask_dims,
        corrmask_sizes,
    ) = tide_io.readfromnifti(corrmaskfile)
    if not tide_io.checkspacematch(fmri_header, corrmask_header):
        raise ValueError("corrmask dimensions do not match fmri dimensions")
    corrmask_spacebytime = corrmask.reshape((numspatiallocs))
    if args.debug:
        print(f"{corrmask_spacebytime.shape=}")
        print(f"{tide_stats.getmasksize(corrmask_spacebytime)=}")

    print("reading lagtimes")
    lagtimesfile = f"{args.datafileroot}_desc-maxtime_map.nii.gz"
    (
        lagtimes_input,
        lagtimes,
        lagtimes_header,
        lagtimes_dims,
        lagtimes_sizes,
    ) = tide_io.readfromnifti(lagtimesfile)
    if not tide_io.checkspacematch(fmri_header, lagtimes_header):
        raise ValueError("lagtimes dimensions do not match fmri dimensions")
    # these delays rebuild regressors against the data, so they must be on its time grid;
    # any slice timing offsets rapidtide added go back on the delays this writes out
    sliceoffsetmap = tide_io.readsliceoffsets(lagtimesfile, lagtimes_header)
    if sliceoffsetmap is not None:
        lagtimes = lagtimes - sliceoffsetmap.reshape(lagtimes.shape)
    if args.debug:
        print(f"{lagtimes.shape=}")
    lagtimes_spacebytime = lagtimes.reshape((numspatiallocs))
    if args.debug:
        print(f"{lagtimes_spacebytime.shape=}")

    startpt = args.numskip
    endpt = timepoints - 1
    validtimepoints = endpt - startpt + 1
    skiptime = startpt * fmritr
    initial_fmri_x = (
        np.linspace(0.0, validtimepoints * fmritr, num=validtimepoints, endpoint=False) + skiptime
    )

    if therunoptions["arbvec"] is not None:
        # NOTE - this vector is LOWERPASS, UPPERPASS, LOWERSTOP, UPPERSTOP
        # setfreqs expects LOWERSTOP, LOWERPASS, UPPERPASS, UPPERSTOP
        theprefilter = tide_filt.NoncausalFilter(
            "arb",
            transferfunc=therunoptions["filtertype"],
        )
        theprefilter.setfreqs(
            therunoptions["arbvec"][2],
            therunoptions["arbvec"][0],
            therunoptions["arbvec"][1],
            therunoptions["arbvec"][3],
        )
    else:
        theprefilter = tide_filt.NoncausalFilter(
            therunoptions["filterband"],
            transferfunc=therunoptions["filtertype"],
            padtime=therunoptions["padseconds"],
        )

    # read the lagtc generator file
    print("reading lagtc generator")
    lagtcgeneratorfile = f"{args.datafileroot}_desc-lagtcgenerator_timeseries"
    try:
        thepadtime = therunoptions["fastresamplerpadtime"]
    except KeyError:
        thepadtime = therunoptions["padseconds"]
    genlagtc = tide_resample.FastResamplerFromFile(lagtcgeneratorfile, padtime=thepadtime)

    # select the voxels in the mask
    print("figuring out valid voxels")
    validvoxels = np.where(procmask_spacebytime > 0)[0]
    numvalidspatiallocs = np.shape(validvoxels)[0]
    if args.debug:
        print(f"{numvalidspatiallocs=}")
    internalvalidspaceshape = numvalidspatiallocs
    if args.refinedelay:
        derivaxissize = np.max([2, args.regressderivs + 1])
    else:
        derivaxissize = args.regressderivs + 1
    internalvalidspaceshapederivs = (
        internalvalidspaceshape,
        derivaxissize,
    )
    internalvalidfmrishape = (numvalidspatiallocs, np.shape(initial_fmri_x)[0])
    if args.debug:
        print(f"validvoxels shape = {numvalidspatiallocs}")
        print(f"internalvalidfmrishape shape = {internalvalidfmrishape}")

    # slicing to valid voxels
    print("selecting valid voxels")
    fmri_data_valid = fmri_data_spacebytime[validvoxels, :]
    lagtimes_valid = lagtimes_spacebytime[validvoxels]
    sliceoffsets_valid = (
        None if sliceoffsetmap is None else sliceoffsetmap.reshape(numspatiallocs)[validvoxels]
    )
    corrmask_valid = corrmask_spacebytime[validvoxels]
    procmask_valid = procmask_spacebytime[validvoxels]
    if args.sLFOfiltmask:
        sLFOfiltmask_valid = corrmask_spacebytime[validvoxels] + 0.0
    else:
        sLFOfiltmask_valid = np.ones_like(corrmask_spacebytime[validvoxels])
    if args.debug:
        print(f"{fmri_data_valid.shape=}")

    sLFOfitmean, sLFOfitmean_shm = tide_util.allocarray(
        internalvalidspaceshape, rt_outfloattype, shared=usesharedmem
    )
    rvalue, rvalue_shm = tide_util.allocarray(
        internalvalidspaceshape, rt_outfloattype, shared=usesharedmem
    )
    r2value, r2value_shm = tide_util.allocarray(
        internalvalidspaceshape, rt_outfloattype, shared=usesharedmem
    )
    fitNorm, fitNorm_shm = tide_util.allocarray(
        internalvalidspaceshapederivs, rt_outfloattype, shared=usesharedmem
    )
    fitcoeff, fitcoeff_shm = tide_util.allocarray(
        internalvalidspaceshapederivs, rt_outfloattype, shared=usesharedmem
    )
    movingsignal, movingsignal_shm = tide_util.allocarray(
        internalvalidfmrishape, rt_outfloattype, shared=usesharedmem
    )
    lagtc, lagtc_shm = tide_util.allocarray(
        internalvalidfmrishape, rt_floattype, shared=usesharedmem
    )
    filtereddata, filtereddata_shm = tide_util.allocarray(
        internalvalidfmrishape, rt_outfloattype, shared=usesharedmem
    )
    if usesharedmem:
        if args.debug:
            print("allocating shared memory")
        ramlocation = "in shared memory"
    else:
        if args.debug:
            print("allocating memory")
        ramlocation = "locally"

    totalbytes = (
        sLFOfitmean.nbytes
        + rvalue.nbytes
        + r2value.nbytes
        + fitNorm.nbytes
        + fitcoeff.nbytes
        + movingsignal.nbytes
        + lagtc.nbytes
        + filtereddata.nbytes
    )
    thesize, theunit = tide_util.format_bytes(totalbytes)
    ramstring = f"allocated {thesize:.3f} {theunit} {ramlocation}"
    print(ramstring)
    therunoptions["totalretrobytes"] = totalbytes

    oversampfactor = int(therunoptions["oversampfactor"])
    if args.debug:
        print(f"{outputname=}")
    oversamptr = fmritr / oversampfactor
    try:
        threshval = therunoptions["regressfiltthreshval"]
    except KeyError:
        threshval = 0.0
        therunoptions["regressfiltthreshval"] = threshval
    mode = "glm"

    if args.debug:
        print(f"{validvoxels.shape=}")
        np.savetxt(f"{outputname}_validvoxels.txt", validvoxels)

    outputpath = os.path.dirname(outputname)
    rawsources = [
        os.path.relpath(args.fmrifile, start=outputpath),
        os.path.relpath(lagtimesfile, start=outputpath),
        os.path.relpath(corrmaskfile, start=outputpath),
        os.path.relpath(procmaskfile, start=outputpath),
        os.path.relpath(runoptionsfile, start=outputpath),
        os.path.relpath(lagtcgeneratorfile, start=outputpath),
    ]

    bidsbasedict = {
        "RawSources": rawsources,
        "Units": "arbitrary",
        "CommandLineArgs": thecommandline,
    }

    if args.debug:
        # dump the fmri input file going to glm
        theheader = theinputdata.copyheader(numtimepoints=validtimepoints, tr=fmritr)

        maplist = [
            (
                fmri_data_valid,
                "inputdata",
                "bold",
                None,
                "fMRI data that will be subjected to sLFO filtering",
            ),
        ]
        tide_io.savemaplist(
            outputname,
            maplist,
            validvoxels,
            (xsize, ysize, numslices, validtimepoints),
            theheader,
            bidsbasedict,
            filetype=theinputdata.filetype,
            rt_floattype=rt_floattype,
            cifti_hdr=None,
        )

    # refine the delay value prior to calculating the GLM
    if args.refinedelay:
        print("\n\nDelay refinement")
        TimingLGR.info("Delay refinement start")
        LGR.info("\n\nDelay refinement")

        if args.delayoffsetgausssigma < 0.0:
            # set gausssigma automatically
            args.delayoffsetgausssigma = np.mean([xdim, ydim, slicethickness]) / 2.0

            (
                delayoffset,
                regressderivratios,
                medfiltregressderivratios,
                filteredregressderivratios,
                delayoffsetMAD,
            ) = tide_refineDelayMap.refineDelay(
                fmri_data_valid,
                initial_fmri_x,
                xdim,
                ydim,
                slicethickness,
                sLFOfiltmask_valid,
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
                theinputdata.nativespaceshape,
                theinputdata,
                lagtimes_valid,
                therunoptions,
                LGR,
                TimingLGR,
                outputlevel=args.outputlevel,
                gausssigma=args.delayoffsetgausssigma,
                patchthresh=args.delaypatchthresh,
                mindelay=args.mindelay,
                maxdelay=args.maxdelay,
                numpoints=args.numpoints,
                histlen=therunoptions["histlen"],
                rt_floattype=rt_floattype,
                debug=args.debug,
            )

        refinedvoxelstoreport = filteredregressderivratios.shape[0]

        lagtimesrefined_valid = lagtimes_valid + delayoffset

        TimingLGR.info(
            "Delay offset calculation done",
            {
                "message2": refinedvoxelstoreport,
                "message3": "voxels",
            },
        )
        ####################################################
        #  Delay refinement end
        ####################################################

    initialvariance = tide_math.imagevariance(fmri_data_valid, theprefilter, 1.0 / fmritr)

    print("calling regressfrommaps")
    TimingLGR.info("Starting sLFO filtering")
    if args.refinedelay and args.filterwithrefineddelay:
        lagstouse_valid = lagtimesrefined_valid
    else:
        lagstouse_valid = lagtimes_valid
    voxelsprocessed_regressionfilt, regressorset, evset = tide_regressfrommaps.regressfrommaps(
        fmri_data_valid,
        validvoxels,
        initial_fmri_x,
        lagstouse_valid,
        sLFOfiltmask_valid,
        genlagtc,
        mode,
        outputname,
        oversamptr,
        sLFOfitmean,
        rvalue,
        r2value,
        fitNorm[:, : args.regressderivs + 1],
        fitcoeff[:, : args.regressderivs + 1],
        movingsignal,
        lagtc,
        filtereddata,
        LGR,
        TimingLGR,
        threshval,
        args.saveminimumsLFOfiltfiles,
        nprocs_makelaggedtcs=args.nprocs,
        nprocs_regressionfilt=args.nprocs,
        regressderivs=args.regressderivs,
        showprogressbar=args.showprogressbar,
        saveEVsandquit=args.saveEVsandquit,
        debug=args.debug,
    )

    if not args.saveEVsandquit:
        print(f"filtered {voxelsprocessed_regressionfilt} voxels")
        TimingLGR.info(
            "sLFO filtering done",
            {
                "message2": voxelsprocessed_regressionfilt,
                "message3": "voxels",
            },
        )
        finalvariance = tide_math.imagevariance(filtereddata, theprefilter, 1.0 / fmritr)

        divlocs = np.where(finalvariance > 0.0)
        varchange = np.zeros_like(initialvariance)
        varchange[divlocs] = 100.0 * (finalvariance[divlocs] / initialvariance[divlocs] - 1.0)

        # calculate the voxelwise mean of the filtered data
        lfofilteredmeanvalue = np.mean(
            filtereddata,
            axis=1,
        )

        # save regional timecourses if masks are defined
        # read in the anatomic masks
        anatomiclist = [
            ["brainmaskincludename", "brainmaskincludevals", "brainmask"],
            ["graymatterincludename", "graymatterincludevals", "graymattermask"],
            ["whitematterincludename", "whitematterincludevals", "whitemattermask"],
            ["csfincludename", "csfincludevals", "csfmask"],
        ]
        anatomicmasks = []
        for thisanatomic in anatomiclist:
            try:
                thename = therunoptions[thisanatomic[0]]
            except KeyError:
                therunoptions[thisanatomic[0]] = None
            if therunoptions[thisanatomic[0]] is not None:
                anatomicmasks.append(
                    tide_mask.readamask(
                        therunoptions[thisanatomic[0]],
                        theinputdata.nim_hdr,
                        xsize,
                        istext=(theinputdata.filetype == "text"),
                        valslist=therunoptions[thisanatomic[1]],
                        maskname=thisanatomic[2],
                        tolerance=therunoptions["spatialtolerance"],
                        debug=args.focaldebug,
                    )
                )
                anatomicmasks[-1] = np.uint16(np.where(anatomicmasks[-1] > 0.1, 1, 0))
            else:
                anatomicmasks.append(None)
        brainmask = anatomicmasks[0]
        graymask = anatomicmasks[1]
        whitemask = anatomicmasks[2]
        csfmask = anatomicmasks[3]

        tide_io.writebidstsv(
            f"{outputname}_desc-regionalpostfilter_timeseries",
            (genlagtc.yfromx(initial_fmri_x)).astype(rt_floattype),
            1.0 / fmritr,
            columns=[f"sLFO"],
            extraheaderinfo={
                "Description": "Regional timecourse averages after sLFO removal",
            },
            append=False,
        )  # reformat the anatomic masks, if they exist
        if brainmask is None:
            invbrainmask = None

            internalbrainmask = None
            internalinvbrainmask = None
        else:
            invbrainmask = 1 - brainmask
            internalbrainmask = brainmask.reshape((numspatiallocs))
            internalinvbrainmask = invbrainmask.reshape((numspatiallocs))
        if graymask is None:
            internalgraymask = None
        else:
            internalgraymask = graymask.reshape((numspatiallocs))
        if whitemask is None:
            internalwhitemask = None
        else:
            internalwhitemask = whitemask.reshape((numspatiallocs))
        if csfmask is None:
            internalcsfmask = None
        else:
            internalcsfmask = csfmask.reshape((numspatiallocs))
        if brainmask is not None:
            brainvec, dummy = tide_mask.saveregionaltimeseries(
                "whole brain",
                "brain",
                filtereddata,
                internalbrainmask[validvoxels],
                1.0 / fmritr,
                outputname,
                filedesc="regionalpostfilter",
                extrainfo="after sLFO removal",
                suffix="_LFO",
                filter=theprefilter,
                debug=args.debug,
            )
        if graymask is not None:
            grayvec, dummy = tide_mask.saveregionaltimeseries(
                "gray matter",
                "GM",
                filtereddata,
                internalgraymask[validvoxels],
                1.0 / fmritr,
                outputname,
                excludemask=internalinvbrainmask[validvoxels],
                filedesc="regionalpostfilter",
                extrainfo="after sLFO removal",
                suffix="_LFO",
                filter=theprefilter,
                debug=args.debug,
            )
        if whitemask is not None:
            whitevec, dummy = tide_mask.saveregionaltimeseries(
                "white matter",
                "WM",
                filtereddata,
                internalwhitemask[validvoxels],
                1.0 / fmritr,
                outputname,
                excludemask=internalinvbrainmask[validvoxels],
                filedesc="regionalpostfilter",
                extrainfo="after sLFO removal",
                suffix="_LFO",
                filter=theprefilter,
                debug=args.debug,
            )
        if csfmask is not None:
            grayvec, dummy = tide_mask.saveregionaltimeseries(
                "CSF",
                "CSF",
                filtereddata,
                internalcsfmask[validvoxels],
                1.0 / fmritr,
                outputname,
                excludemask=internalinvbrainmask[validvoxels],
                filedesc="regionalpostfilter",
                extrainfo="after sLFO removal",
                suffix="_LFO",
                filter=theprefilter,
                debug=args.debug,
            )

        # save outputs
        TimingLGR.info("Starting output save")
        theheader = copy.deepcopy(lagtimes_header)
        if mode == "glm":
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
                ),
                # (
                #    lfofilteredmeanvalue,
                #    "lfofilterMean",
                #    "map",
                #    None,
                #    "Voxelwise mean of the sLFO filtered data",
                # )
                # (
                #   initialrawvariance,
                #    "lfofilterTotalVarianceBefore",
                #    "map",
                #    None,
                #    "Total variance prior to filtering",
                # ),
                # (
                #    finalrawvariance,
                #    "lfofilterTotalVarianceAfter",
                #    "map",
                #    None,
                #    "Total variance after filtering",
                # ),
                # (
                #    rawvarchange,
                #    "lfofilterTotalVarianceChange",
                #    "map",
                #    "percent",
                #    "Change in total variance after filtering, in percent",
                # ),
            ]
            if args.saveminimumsLFOfiltfiles:
                maplist += [
                    (
                        r2value,
                        "lfofilterR2",
                        "map",
                        None,
                        "Squared R value of the GLM fit (proportion of variance explained)",
                    ),
                ]
            if args.savenormalsLFOfiltfiles:
                maplist += [
                    (rvalue, "lfofilterR", "map", None, "R value of the GLM fit"),
                    (sLFOfitmean, "lfofilterMean", "map", None, "Intercept from GLM fit"),
                ]
        else:
            maplist = [
                (initialvariance, "lfofilterInbandVarianceBefore", "map", None),
                (finalvariance, "lfofilterInbandVarianceAfter", "map", None),
                (varchange, "CVRVariance", "map", None),
                (rvalue, "CVRR", "map", None),
                (r2value, "CVRR2", "map", None),
                (fitcoeff[:, 0], "CVR", "map", "percent"),
            ]
        bidsdict = bidsbasedict.copy()

        if args.debug or args.focaldebug:
            maplist += [
                (
                    lagtimes_valid,
                    "maxtimeREAD",
                    "map",
                    "second",
                    "Lag time in seconds used for calculation",
                ),
                (
                    corrmask_valid,
                    "corrfitREAD",
                    "mask",
                    None,
                    "Correlation mask read for calculation",
                ),
                (
                    sLFOfiltmask_valid,
                    "corrfitUSED",
                    "mask",
                    None,
                    "Correlation mask used for calculation",
                ),
                (
                    procmask_valid,
                    "processedREAD",
                    "mask",
                    None,
                    "Processed mask used for calculation",
                ),
            ]
        if args.savenormalsLFOfiltfiles:
            if args.regressderivs > 0 or args.refinedelay:
                maplist += [
                    (fitcoeff[:, 0], "lfofilterCoeff", "map", None, "Fit coefficient"),
                    (fitNorm[:, 0], "lfofilterNorm", "map", None, "Normalized fit coefficient"),
                ]
                for thederiv in range(1, args.regressderivs + 1):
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
                    (fitcoeff, "lfofilterCoeff", "map", None, "Fit coefficient"),
                    (fitNorm, "lfofilterNorm", "map", None, "Normalized fit coefficient"),
                ]

        if args.refinedelay:
            maplist += [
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
                (
                    delayoffset,
                    "delayoffset",
                    "map",
                    "second",
                    "Delay offset correction from delay refinement",
                ),
                (
                    lagtimesrefined_valid
                    + (0.0 if sliceoffsets_valid is None else sliceoffsets_valid),
                    "maxtimerefined",
                    "map",
                    "second",
                    "Lag time in seconds, refined",
                ),
            ]
            if sliceoffsets_valid is not None:
                maplist += [
                    (
                        sliceoffsets_valid,
                        "sliceoffset",
                        "map",
                        "second",
                        "Slice acquisition time added to the delays in the maxtime maps",
                    )
                ]

        # write the 3D maps
        tide_io.savemaplist(
            outputname,
            maplist,
            validvoxels,
            (xsize, ysize, numslices),
            theheader,
            bidsdict,
            debug=args.debug,
        )

        # write the 4D maps
        theheader = theinputdata.copyheader()
        maplist = []
        if args.saveminimumsLFOfiltfiles:
            maplist = [
                (
                    filtereddata,
                    "lfofilterCleaned",
                    "bold",
                    None,
                    "fMRI data with sLFO signal filtered out",
                ),
            ]
        if args.savemovingsignal:
            maplist += [
                (
                    movingsignal,
                    "lfofilterRemoved",
                    "bold",
                    None,
                    "sLFO signal filtered out of this voxel",
                )
            ]

        if args.saveallsLFOfiltfiles:
            if args.regressderivs > 0:
                if args.debug:
                    print("going down the multiple EV path")
                    print(f"{regressorset[:, :, 0].shape=}")
                maplist += [
                    (
                        regressorset[:, :, 0],
                        "lfofilterEV",
                        "bold",
                        None,
                        "Shifted sLFO regressor to filter",
                    ),
                ]
                for thederiv in range(1, args.regressderivs + 1):
                    if args.debug:
                        print(f"{regressorset[:, :, thederiv].shape=}")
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
                if args.debug:
                    print("going down the single EV path")
                maplist += [
                    (
                        regressorset,
                        "lfofilterEV",
                        "bold",
                        None,
                        "Shifted sLFO regressor to filter",
                    ),
                ]
        if args.makepseudofile:
            print("reading mean image")
            meanfile = f"{args.datafileroot}_desc-mean_map.nii.gz"
            (
                mean_input,
                mean,
                mean_header,
                mean_dims,
                mean_sizes,
            ) = tide_io.readfromnifti(meanfile)
            if not tide_io.checkspacematch(fmri_header, mean_header):
                raise ValueError("mean dimensions do not match fmri dimensions")
            if args.debug:
                print(f"{mean.shape=}")
            mean_spacebytime = mean.reshape((numspatiallocs))
            if args.debug:
                print(f"{mean_spacebytime.shape=}")
            pseudofile = mean_spacebytime[validvoxels, None] + movingsignal[:, :]
            maplist.append((pseudofile, "pseudofile", "bold", None, None))
        tide_io.savemaplist(
            outputname,
            maplist,
            validvoxels,
            (xsize, ysize, numslices, validtimepoints),
            theheader,
            bidsdict,
            debug=args.debug,
        )
        TimingLGR.info("Finishing output save")

        if args.refinecorr:
            TimingLGR.info("Filtering for maxcorrrefined calculation start")
            for thevoxel in range(fmri_data_valid.shape[0]):
                fmri_data_valid[thevoxel, :] = theprefilter.apply(
                    1.0 / fmritr, fmri_data_valid[thevoxel, :]
                )
            TimingLGR.info("Filtering for maxcorrrefined calculation complete")
            TimingLGR.info("GLM for maxcorrrefined calculation start")
            voxelsprocessed_regressionfilt, regressorset, evset = (
                tide_regressfrommaps.regressfrommaps(
                    fmri_data_valid,
                    validvoxels,
                    initial_fmri_x,
                    lagstouse_valid,
                    sLFOfiltmask_valid,
                    genlagtc,
                    mode,
                    outputname,
                    oversamptr,
                    sLFOfitmean,
                    rvalue,
                    r2value,
                    fitNorm[:, : args.regressderivs + 1],
                    fitcoeff[:, : args.regressderivs + 1],
                    movingsignal,
                    lagtc,
                    filtereddata,
                    LGR,
                    TimingLGR,
                    0.0,  # fmri_data has been bandpass filtered; original amplitude threshold is invalid
                    args.saveminimumsLFOfiltfiles,
                    nprocs_makelaggedtcs=args.nprocs,
                    nprocs_regressionfilt=args.nprocs,
                    regressderivs=args.regressderivs,
                    showprogressbar=args.showprogressbar,
                    debug=args.debug,
                )
            )
            TimingLGR.info(
                "GLM for maxcorrrefined calculation done",
                {
                    "message2": voxelsprocessed_regressionfilt,
                    "message3": "voxels",
                },
            )

            maplist = [
                (
                    rvalue,
                    "maxcorrrefined",
                    "map",
                    None,
                    "R value for the lfo component of the delayed regressor, with sign",
                ),
            ]
            theheader = copy.deepcopy(lagtimes_header)
            tide_io.savemaplist(
                outputname,
                maplist,
                validvoxels,
                (xsize, ysize, numslices),
                theheader,
                bidsdict,
                debug=args.debug,
            )
            if args.debug:
                # dump the fmri input file going to glm
                theheader = theinputdata.copyheader(numtimepoints=validtimepoints, tr=fmritr)

                maplist = [
                    (
                        fmri_data_valid,
                        "prefilteredinputdata",
                        "bold",
                        None,
                        "fMRI data after temporal filtering",
                    ),
                ]
                tide_io.savemaplist(
                    outputname,
                    maplist,
                    validvoxels,
                    (xsize, ysize, numslices, validtimepoints),
                    theheader,
                    bidsbasedict,
                    filetype=theinputdata.filetype,
                    rt_floattype=rt_floattype,
                    cifti_hdr=None,
                )
    else:
        # We are terminating early because we only want the regressors
        # write the EVs
        theheader = theinputdata.copyheader()
        maplist = []
        if args.regressderivs > 0:
            if args.debug:
                print("going down the multiple EV path")
                print(f"{regressorset[:, :, 0].shape=}")
            maplist += [
                (
                    regressorset[:, :, 0],
                    "lfofilterEV",
                    "bold",
                    None,
                    "Shifted sLFO regressor to filter",
                ),
            ]
            for thederiv in range(1, args.regressderivs + 1):
                if args.debug:
                    print(f"{regressorset[:, :, thederiv].shape=}")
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
            if args.debug:
                print("going down the single EV path")
            maplist += [
                (
                    regressorset,
                    "lfofilterEV",
                    "bold",
                    None,
                    "Shifted sLFO regressor to filter",
                ),
            ]
        bidsdict = bidsbasedict.copy()
        tide_io.savemaplist(
            outputname,
            maplist,
            validvoxels,
            (xsize, ysize, numslices, validtimepoints),
            theheader,
            bidsdict,
            debug=args.debug,
        )

    # write the runoptions file
    print("writing runoptions")
    if args.refinedelay:
        therunoptions["retroregress_delayoffsetMAD"] = delayoffsetMAD
    therunoptions["retroregress_runtime"] = time.strftime(
        "%a, %d %b %Y %H:%M:%S %Z", time.localtime(time.time())
    )
    (
        therunoptions["retroregress_release_version"],
        therunoptions["retroregress_git_sha"],
        therunoptions["retroregress_git_date"],
        therunoptions["retroregress_git_isdirty"],
    ) = tide_util.version()
    therunoptions["retroregress_python_version"] = str(sys.version_info)
    therunoptions["retroregress_nodename"] = platform.node()

    # clean up shared memory
    if usesharedmem:
        TimingLGR.info("Shared memory cleanup start")
        tide_util.cleanup_shm(sLFOfitmean_shm)
        tide_util.cleanup_shm(rvalue_shm)
        tide_util.cleanup_shm(r2value_shm)
        tide_util.cleanup_shm(fitNorm_shm)
        tide_util.cleanup_shm(fitcoeff_shm)
        tide_util.cleanup_shm(movingsignal_shm)
        tide_util.cleanup_shm(lagtc_shm)
        tide_util.cleanup_shm(filtereddata_shm)
    TimingLGR.info("Shared memory cleanup complete")

    # shut down logging
    TimingLGR.info("Done")
    logging.shutdown()

    # reformat timing information and delete the unformatted version
    timingdata, therunoptions["totalretroruntime"] = tide_util.proctiminglogfile(
        f"{outputname}_retroruntimings.tsv"
    )
    tide_io.writevec(
        np.asarray(timingdata),
        f"{outputname}_desc-formattedretroruntimings_info.tsv",
    )
    Path(f"{outputname}_retroruntimings.tsv").unlink(missing_ok=True)

    # save the modified runoptions file
    tide_io.writedicttojson(therunoptions, f"{outputname}_desc-runoptions_info.json")

    # shut down the loggers
    for thelogger in [LGR, ErrorLGR, TimingLGR]:
        handlers = thelogger.handlers[:]
        for handler in handlers:
            thelogger.removeHandler(handler)
            handler.close()

    # delete the canary file
    Path(f"{outputname}_RETROISRUNNING.txt").unlink()

    # create the finished file
    Path(f"{outputname}_RETRODONE.txt").touch()


def process_args(inputargs: Optional[Any] = None) -> argparse.Namespace:
    """
    Compile arguments for retroregress workflow.

    This function processes input arguments for the retroregress workflow by parsing
    command line arguments or provided input arguments using a predefined parser.

    Parameters
    ----------
    inputargs : Any, optional
        Input arguments to be processed. Can be None (default), a list of strings,
        or other argument formats supported by the underlying parser. Default is None.

    Returns
    -------
    argparse.Namespace
        Parsed arguments namespace containing all processed arguments for the workflow.

    Notes
    -----
    The function relies on `pf.setargs` and `_get_parser` which should be defined
    in the module's scope. The returned arguments can be used directly in the
    retroregress workflow pipeline.

    Examples
    --------
    >>> # Using default arguments
    >>> args = process_args()

    >>> # Using custom input arguments
    >>> args = process_args(['--input', 'data.csv', '--output', 'results.txt'])
    """
    args, argstowrite = pf.setargs(_get_parser, inputargs=inputargs)
    return args
