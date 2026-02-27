"""
# These are function developed by me to perform several day to day tasks.
# They are part of the repository adlmutilities, available at the repository
# link below.
#   Author: André Da Luz Moreira
#   Date: 2025.02
#   Repository: https://github.com/deconildo/MyPythonUtilities.git
#   License: Affero-GPL-3.0-or-later
"""
# =============================================================================
# Load packages
# =============================================================================
import os
import shutil
import numpy as np
import pyvista as pv
from tqdm import tqdm
from pathlib import Path
from typing import Union
from PIL import Image
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# For DICOM data
# (https://pydicom.github.io/)
import pydicom as pd                # pip install pydicom
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# For reading and exporting .mhd files
# (https://simpleitk.readthedocs.io/en/master/index.html)
import SimpleITK as sitk            # pip install SimpleITK
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
from .exceptions import *
from .linAlg import normVector, calcNormal
from .linAlg import createTransformationMatrix, applyTransformation
from .misc import relative_symlink, normImage

# =============================================================================
# Read multiframe dicom files in a folder and return information
# =============================================================================
def getSeriesDescriptions(dicomPath, fVerbose=False):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    # Get all of the contents of the target DICOM folder
    # (which might include files that are not DICOM)
    DicomList = os.listdir(dicomPath)
    if fVerbose:
        print("Analysing SeriesDescription for DICOM files in folder `%s`" % dicomPath)
        print("     %d items found." % len(DicomList))
    # Record the series descriptions on the DICOM files found
    seriesDescriptions = {}
    # ANALYSE!
    if fVerbose:
        enumerator = enumerate(tqdm(DicomList))
    else:
        enumerator = enumerate(DicomList)
    for ii, file in enumerator:
        try:
            # Try reading file as DICOM
            df = pd.dcmread(os.path.join(dicomPath, file))  # PATH
        except:
            continue
        seriesDescriptions[df.SeriesDescription] = file
    if fVerbose:
        for sDesc in seriesDescriptions:
            print("     File: %s / Description: %s" %
                  (seriesDescriptions[sDesc], sDesc))

    return seriesDescriptions

# =============================================================================
#
# =============================================================================
def findDicomInfoFromFolder(dicomPath, MrData=False, fVerbose=False):
    """
    Analyse the contents of the folder containing DICOM slice files.

    This function does not work for multiframe DICOM files.

    INPUTS:
        - dicomPath [string]
            A directory where DICOM files are located.
        - fVerbose [bool]
            Option for results information output.

    OUTPUTS:
        - dicomList [list]
            List of all contents of folder `dicomPath`.
        - instaNums [dictionary]
            Dictionary relating slice instances and the file indices
            in dicomList.
        - sliceLocs [dictionary]
            Dictionary relating slice instances and slice locations (cartesian).
    """

    # Get all of the contents of the target DICOM folder
    # (which might include files that are not DICOM)
    DicomList = os.listdir(dicomPath)
    # DicomList = [os.path.join(dicomPath, file) for file in os.listdir(dicomPath)]
    if fVerbose:
        print("Analysing DICOM contents of folder `%s`" % dicomPath)
        print("     %d items found." % len(DicomList))
    # Create dictionary variables
    # Normal data
    InstaNums = {}
    SliceLocs = {}
    # Normalised slices
    InstaNumsNorm = {}
    SliceLocsNorm = {}
    # ANALYSE!
    if fVerbose:
        enumerator = enumerate(tqdm(DicomList))
    else:
        enumerator = enumerate(DicomList)
    for ii, file in enumerator:
        try:
            # Try reading file as DICOM
            df = pd.dcmread(os.path.join(dicomPath, file))  # PATH
        except:
            continue
        # Store relevant information for all DICOM files
        if df.RescaleType == 'normalized':
            InstaNumsNorm[int(df.InstanceNumber)] = ii
            SliceLocsNorm[int(df.InstanceNumber)] = float(df.SliceLocation)
        else:
            InstaNums[int(df.InstanceNumber)] = ii
            SliceLocs[int(df.InstanceNumber)] = float(df.SliceLocation)
    if len(InstaNums) == 0 and len(InstaNumsNorm) > 0:
        InstaNums = InstaNumsNorm
        SliceLocs = SliceLocsNorm
        InstaNumsNorm = {}
        SliceLocsNorm = {}
    if len(InstaNums) == 0:
        raise DicomDataError("    NO VALID DICOM FILES FOUND!")
    if fVerbose:
        print("     %d valid files found." % len(InstaNums))

    if MrData:
        return DicomList, InstaNums, SliceLocs, InstaNumsNorm, SliceLocsNorm
    else:
        return DicomList, InstaNums, SliceLocs

# =============================================================================
#
# =============================================================================
def findCtTimeSteps(DicomInstaNums, DicomSliceLocs, fVerbose=False):
    """
    Used for sorting CT DICOM slices in time steps.

    CT slices are grouped by time steps!
    Example: for 20 time steps containing 100 slices each, the first 100 files
            represent the full first time step.

    INPUTS:
        - DicomInstaNums [dictionary]
            Dictionary relating slice instances and the file indices
            in dicomList.
        - DicomSliceLocs [dictionary]
            Dictionary relating slice instances and slice locations (cartesian).
        - fVerbose [bool]
            Option for results information output.

    OUTPUTS:
        - DicomDtNumFiles [dictionary]
            The number of files for each time step.
        - DicomDtFileIndi [dictionary]
            The indices of the DICOM files, sorted, for each time step.
        - dtN [integer]
            The number of time steps found.
    """
    if fVerbose:
        print("Analysing and sorting DICOM files list.")
    # Initialise some variables
    dtN = -1
    dtStart = -1
    DicomDtNumFiles = {}
    DicomDtFileIndi = {}
    # Sort slices
    sortedInstances = sorted(DicomInstaNums)
    # Determine if deltaZ is positive or negative
    if DicomSliceLocs[sortedInstances[1]] > DicomSliceLocs[sortedInstances[0]]:
        slicesUp = True
        sliceLocPrev = +1e30  # A large number
    else:
        slicesUp = False
        sliceLocPrev = -1e30  # A small number
    # Go through all files in the right order
    for fileKey in sortedInstances:
        fileIndex = DicomInstaNums[fileKey]
        sliceLoca = DicomSliceLocs[fileKey]
        # Start dt sequence if sliceLoca < sliceLocPrev
        if (sliceLoca < sliceLocPrev) == slicesUp:
            dtN += 1
            dtStart = fileKey
            DicomDtFileIndi[dtN] = {}
        # Store file indices
        DicomDtFileIndi[dtN][fileKey - dtStart] = fileIndex
        # Update variables refering to previous loop
        sliceLocPrev = sliceLoca

    dtN += 1
    for ii in range(dtN):
        DicomDtNumFiles[ii] = len(DicomDtFileIndi[ii])
        if fVerbose:
            print("    %d DICOM files correspond to dt%d." %
                  (DicomDtNumFiles[ii], ii))
    if fVerbose:
        print("    %d time steps found in the DICOM data." % dtN)

    return DicomDtNumFiles, DicomDtFileIndi, dtN

# =============================================================================
#
# =============================================================================
def findMrTimeSteps(DicomInstaNums, DicomSliceLocs, fVerbose=False):
    """
    Used for sorting CT DICOM slices in time steps.

    MR slices are grouped by slice location!
    Example: for 20 time steps containing 100 slices each, the first 20 files
            represent the values for each time step for the first slice.

    INPUTS:
        - DicomInstaNums [dictionary]
            Dictionary relating slice instances and the file indices
            in dicomList.
        - DicomSliceLocs [dictionary]
            Dictionary relating slice instances and slice locations (cartesian).
        - fVerbose [bool]
            Option for results information output.

    OUTPUTS:
        - DicomDtNumFiles [dictionary]
            The number of files for each time step.
        - DicomDtFileIndi [dictionary]
            The indices of the DICOM files, sorted, for each time step.
        - dtN [integer]
            The number of time steps found.
    """
    if fVerbose:
        print("Analysing and sorting DICOM files list.")
    # Inisitalise some variables
    sliceLocPrev = 1e30  # A large number
    dtN = -1
    sliceIndex = -1
    MrDtNumFiles = {}
    MrDtFileIndi = {}
    # Sort slices
    sortedInstances = sorted(DicomInstaNums)
    # Go through all files in the right order
    for fileKey in sortedInstances:
        fileIndex = DicomInstaNums[fileKey]
        sliceLoca = DicomSliceLocs[fileKey]
        if sliceLoca == sliceLocPrev:
            dtN += 1
        else:
            dtN = 0
            sliceIndex += 1
        # Assing the dictionary on the first sequence
        if sliceIndex == 0:
            MrDtFileIndi[dtN] = {}
        # Store the indices sequentially
        MrDtFileIndi[dtN][sliceIndex] = fileIndex
        # Update variables refering to previous loop
        sliceLocPrev = sliceLoca

    dtN += 1
    for ii in range(dtN):
        MrDtNumFiles[ii] = len(MrDtFileIndi[ii])
        if fVerbose:
            print("    %d DICOM files correspond to dt%d." %
                  (MrDtNumFiles[ii], ii))
    if fVerbose:
        print("    %d time steps found in the DICOM data." % dtN)

    return MrDtNumFiles, MrDtFileIndi, dtN

# =============================================================================
# Read a multiframe MR DICOM file
# =============================================================================
def readMultiframeMr(dicomPath, downsXY=1, downsZZ=1):
    # (ADLM) TODO: This is incomplete. It comes from the MultiframeDicom object
    # and it should be used by a general DicomObject capable of handling all
    # of these data types

    # Read file
    df = pd.dcmread(dicomPath)

    # The image data
    dicomData = df.pixel_array
    dicomPosi = df.PatientPosition

    numSlices = len(df.PerFrameFunctionalGroupsSequence)

    # Preallocate variables
    rMat = np.zeros(shape=[numSlices, 3, 3])
    sPos = np.zeros(shape=[numSlices, 3])
    rInt = np.zeros(shape=[numSlices, 1])
    rSlp = np.zeros(shape=[numSlices, 1])
    sSlp = np.zeros(shape=[numSlices, 1])
    vxSz = np.zeros(shape=[numSlices, 3])
    dtNumSl = {}

    # Extract slice specific information
    for ii in range(numSlices):
        sliceData = df.PerFrameFunctionalGroupsSequence[ii]
        sliceOrie = sliceData.PlaneOrientationSequence[0].ImageOrientationPatient

        # Transformation vectors (not perfect due to rounding)
        # X axis
        rMat[ii, :, 0] = sliceOrie[0:3]
        rMat[ii, :, 0] = normVector(rMat[ii, :, 0])
        # Y axis
        rMat[ii, :, 1] = sliceOrie[3:6]
        rMat[ii, :, 1] = normVector(rMat[ii, :, 1])
        # Z axis (force orthogonality with X and Y)
        rMat[ii, :, 2] = calcNormal(
            V1=rMat[ii, :, 0], V2=rMat[ii, :, 1])
        # Y axis (force orthogonality with X and Z)
        rMat[ii, :, 1] = calcNormal(
            V1=rMat[ii, :, 2], V2=rMat[ii, :, 0])

        # Positioning and voxel sizes
        sPos[ii, :] = sliceData.PlanePositionSequence[0].ImagePositionPatient
        vxSz[ii, 0:2] = sliceData.PixelMeasuresSequence[0].PixelSpacing
        vxSz[ii, 2] = sliceData.PixelMeasuresSequence[0].SliceThickness
        # Get data transformation parameters
        pixTrans = sliceData.PixelValueTransformationSequence[0]
        rInt[ii] = float(pixTrans.RescaleIntercept)
        rSlp[ii] = float(pixTrans.RescaleSlope)
        sSlp[ii] = sliceData[0x2005140f][0][0x2005100e].value

    # # An array with the slice locations
    # slLoc = sPos[:, 2].flatten()

    # Determine slices that have the same coordinates
    sPosCopy = sPos
    posCoord = {}
    posNum = 0
    while len(sPosCopy > 0):
        # Find all slices with the same coordinates
        posCoord[posNum] = sPosCopy[0,:]
        findIndices = np.where(
            np.all(sPos == posCoord[posNum], axis=1))[0]

        # Now we know how many time steps there are
        if posNum == 0:
            # Number of time steps
            dtN = len(findIndices)
            # Number of slices (per time step)
            tcN = int(len(sPos)/dtN)
            # This is an array containing the slice indices per time step
            tVsPos = np.zeros(shape=[dtN, tcN], dtype=np.uint16)

        # Store the indices of the slices with same coordinates
        tVsPos[:, posNum] = findIndices

        # Update sPosCopy getting rid of the slices in this iteration
        findIndices = np.where(~np.all(sPosCopy == posCoord[posNum], axis=1))[0]
        sPosCopy = sPosCopy[findIndices, :]

        # Update position number
        posNum += 1

    slicePos = {}
    sliceRot = {}
    sliceVSz = {}
    matrixSz = {}
    sliceRIn = {}
    sliceRSl = {}
    sliceSSl = {}
    dataMatr = {}
    dtNumSls = {}
    dsVecX = np.arange(0, dicomData.shape[2], downsXY)
    dsVecY = np.arange(0, dicomData.shape[1], downsXY)
    dsVecZ = np.arange(0, tVsPos[0,:].size, downsZZ)
    for tI in range(tVsPos.shape[0]):
        # Position
        slicePos[tI] = sPos[tVsPos[tI,0], :]

        # Rotation matrix
        sliceRot[tI] = rMat[tVsPos[tI,0], :, :]

        # Voxel size
        sliceVSz[tI] = vxSz[tVsPos[tI,0], :]
        # Check using the slice positions and rotation matrix
        # (slice thickness necessarily corresponds to spacing, which can also be negative)
        delX = sPos[tVsPos[tI,1], :] - sPos[tVsPos[tI,0], :]
        invRot = np.linalg.inv(sliceRot[tI])
        invDelX = np.matmul(invRot, delX.reshape(-1,1))
        sliceVSz[tI][0:2] *= downsXY
        sliceVSz[tI][2] = np.round(invDelX[2], 5)*downsZZ

        # Matrix size
        matrixSz[tI] = np.array([dsVecX.size, dsVecY.size, dsVecZ.size])

        # Data matrix
        dataMatr[tI] = np.zeros((dsVecZ.size, dsVecY.size, dsVecX.size)).astype(dicomData.dtype)
        for dsI, slI in enumerate(dsVecZ):
            gloI = tVsPos[tI, slI]
            dataMatr[tI][dsI, :, :] = dicomData[gloI][dsVecY][dsVecX]
        # DICOM value corrections
        sliceRIn[tI] = rInt[tVsPos[tI,0]]
        sliceRSl[tI] = rSlp[tVsPos[tI,0]]
        sliceSSl[tI] = sSlp[tVsPos[tI,0]]
        dtNumSls[tI]  = dsVecZ.size


    # Assign tags to variables
    dicomTags = (r"%s" %df.__str__()).encode('ascii', 'ignore')
    del df.PixelData

    return {
        "numSlices": numSlices,
        "dtN" : dtN,
        "dtNumSls" : dtNumSls,
        "dicomTags" : dicomTags,
        "dicomObj" : df,
        "slicePos" : slicePos,
        "sliceRot" : sliceRot,
        "sliceVSz" : sliceVSz,
        "matrixSz" : matrixSz,
        "sliceRIn" : sliceRIn,
        "sliceRSl" : sliceRSl,
        "sliceSSl" : sliceSSl,
        "dataMatr" : dataMatr
    }


# =============================================================================
#
# =============================================================================
def copySortedDataToFolders(DicomList, DtNumFiles, DtFileIndi, dtN,
                            dicomPath, outputPath=".",
                            renameFiles=True, createSymLink=False,
                            relPath=False, fVerbose=False):
    """
    This function is based on the outputs from `findDicomInfoFromFolder` and
    `findCtTimeSteps`.
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """

    if createSymLink:
        actionString = "linked"
    else:
        actionString = "copied"

    for dt in range(dtN):
        outputPathDt = os.path.join(outputPath, "%03d" % dt)
        os.makedirs(outputPathDt, exist_ok=True)
        for sI in range(DtNumFiles[dt]):
            # From the slice index, get the file index
            fileIndex = DtFileIndi[dt][sI]
            # Set paths and copy!
            sourcePath = os.path.join(dicomPath, DicomList[fileIndex])
            if renameFiles:
                fName = "dt%03d_%05d.dcm" % (dt, sI)
            else:
                fName = DicomList[fileIndex]
            destPath = os.path.join(outputPathDt, fName)
            if os.path.exists(destPath):
                os.remove(destPath)
            if createSymLink:
                if relPath:
                    relative_symlink(target=sourcePath,
                                     destination=destPath)
                    # os.path.relpath(sourcePath, outputPathDt)
                else:
                    os.symlink(sourcePath, destPath)
            else:
                shutil.copy(sourcePath, destPath)

        if fVerbose:
            print("    %d files %s to folder for dt = %d" %
                  (DtNumFiles[dt], actionString, dt))


# =============================================================================
#
# =============================================================================
def sortDicomDataToFolders(dicomPath, outputPath, CtData=False, MrData=False,
                           dryRun=False, checkNumFiles=False, renameFiles=True,
                           createSymLink=False, relPath=False, fVerbose=False):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    if CtData == MrData:
        raise DataError(
            "   [ERROR]: Data type must be selected by setting either 'CtData' or 'MrData' to True.")
    if CtData:
        DicomList, InstaNums, SliceLocs = findDicomInfoFromFolder(
            dicomPath=dicomPath, fVerbose=fVerbose)
        DtNumFiles, DtFileIndi, dtN = findCtTimeSteps(
            InstaNums, SliceLocs, fVerbose)
    else:
        DicomList, InstaNums, SliceLocs, InstaNumsNorm, SliceLocsNorm = findDicomInfoFromFolder(
            dicomPath=dicomPath, MrData=MrData, fVerbose=fVerbose)
        DtNumFiles, DtFileIndi, dtN = findMrTimeSteps(
            InstaNums, SliceLocs, fVerbose)
        if len(InstaNumsNorm) > 0:
            DtNumFilesNorm, DtFileIndiNorm, dtNNorm = findMrTimeSteps(
                InstaNumsNorm, SliceLocsNorm, fVerbose)
    if checkNumFiles:
        validDicom = len(InstaNums)
        print("Number of files per time step: %f (should be an integer)." %
              (validDicom/(dtN)))
        notOkFols = np.fromiter(DtNumFiles.values(),
                                dtype=int) != (validDicom/(dtN))

        if notOkFols.sum() > 0:
            for ii in range(dtN):
                if notOkFols[ii]:
                    print("   [ERROR]: dt = %d has the incorrect number of files (%d files)." %
                          (ii, DtNumFiles[ii]))
            print("           FILES WILL STILL BE SORTED, BUT SHOULD BE CHECKED!")
        else:
            print("   All folders have the correct number of files!")

        if MrData and len(InstaNumsNorm) > 0:
            validDicom = len(InstaNumsNorm)
            print("Verifying folder with normalized MR data.")
            print("Number of files per time step: %f (should be an integer)." %
                  (validDicom/(dtNNorm)))
            notOkFols = np.fromiter(
                DtNumFiles.values(), dtype=int) != (validDicom/(dtN))
            if notOkFols.sum() > 0:
                for ii in range(dtNNorm):
                    if notOkFols[ii]:
                        print("   [ERROR]: dt = %d has the incorrect number of files (%d files)." %
                              (ii, DtNumFilesNorm[ii]))
                print("           FILES WILL STILL BE SORTED, BUT SHOULD BE CHECKED!")
            else:
                print("   All folders have the correct number of files!")

    if dryRun:
        print("    No file copied at this time (dryRun=True).")
        return 0

    if createSymLink:
        actionString = "linked"
    else:
        actionString = "copied"

    for dt in range(dtN):
        outputPathDt = os.path.join(outputPath, "%03d" % dt)
        os.makedirs(outputPathDt, exist_ok=True)
        for sI in range(DtNumFiles[dt]):
            # From the slice index, get the file index
            fileIndex = DtFileIndi[dt][sI]
            # Set paths and copy!
            sourcePath = os.path.join(dicomPath, DicomList[fileIndex])
            if renameFiles:
                fName = "dt%03d_%05d.dcm" % (dt, sI)
            else:
                fName = DicomList[fileIndex]
            destPath = os.path.join(outputPathDt, fName)
            if os.path.exists(destPath):
                os.remove(destPath)
            if createSymLink:
                if relPath:
                    relative_symlink(target=sourcePath,
                                     destination=destPath)
                    # os.path.relpath(sourcePath, outputPathDt)
                else:
                    os.symlink(sourcePath, destPath)
            else:
                shutil.copy(sourcePath, destPath)

        if fVerbose:
            print("    %d files %s to folder for dt = %d" %
                  (DtNumFiles[dt], actionString, dt))

    if MrData and len(InstaNumsNorm) > 0:
        for dt in range(dtNNorm):
            outputPathDt = os.path.join(outputPath, "Norm_%03d" % dt)
            os.makedirs(outputPathDt, exist_ok=True)
            for sI in range(DtNumFilesNorm[dt]):
                # From the slice index, get the file index
                fileIndex = DtFileIndiNorm[dt][sI]
                # Set paths and copy!
                sourcePath = os.path.join(dicomPath, DicomList[fileIndex])
                if renameFiles:
                    fName = "dt%03d_%05d.dcm" % (dt, sI)
                else:
                    fName = DicomList[fileIndex]
                destPath = os.path.join(outputPathDt, fName)
                if os.path.exists(destPath):
                    os.remove(destPath)
                if createSymLink:
                    if relPath:
                        relative_symlink(target=sourcePath,
                                         destination=destPath)
                        # os.path.relpath(sourcePath, outputPathDt)
                    else:
                        os.symlink(sourcePath, destPath)
                else:
                    shutil.copy(sourcePath, destPath)

            if fVerbose:
                print("    %d normalized files %s to folder for dt = %d" %
                      (DtNumFiles[dt], actionString, dt))

# =============================================================================
#
# =============================================================================
def loadMhdFile(fileName, scFactor=1, fVerbose=False, fileType="mhd"):
    '''
    This funciton reads a '.mhd' file using SimpleITK and
    returns the image array and spatial information (see outputs).

    It is defined in generic form to read any type of image (be it scan
    data, registration displacements or any other type of data).

    INPUTS:
        - fileName [string]
            A file name (or a path) pointing to an .mhd file.
        - scFactor [any number]
            A scale factor. This will be applied to the data, the origin point
            and the spacing.
        - fVerbose [bool] -> Optional
            Option for results information output.
    OUTPUTS:
        - mhdmatrix [numpy array]
            Matrix containing image data. The matrix indices follow the order
            z,y,x(,N). N is only used if the data is 4D.
        - origin [numpy array]
            Origin point.
        - spacing [numpy array]
            Voxel (or pixel) spacing.
        - matdim [numpy array]
            The dimensions for matrix mhdmatrix.
        - direction [numpy array]
            Tranformation vectors; length 9 (3 vectors in a sequence).
        - numcomp [integer]
            Number of components for the data. For scalar images this method
            returns 1. For vector images the number of components for each
            voxel/pixel is returned.
    '''
    # Make sure the file path has the correct extension
    fileName = str(Path(fileName).stem) + "." + fileType

    if fVerbose:
        print("    Reading file:", fileName)

    # Reads the image using SimpleITK
    itkimage = sitk.ReadImage(fileName)

    # Convert the image to a  numpy array.
    mhdmatrix = sitk.GetArrayFromImage(itkimage)

    # Read the origin of the data (coordinates at indices iX=iY-iZ=0).
    origin = np.array(itkimage.GetOrigin())

    # Read the direction (representing rotation)
    direction = np.array(itkimage.GetDirection())

    # Read the spacing along each dimension
    spacing = np.array(itkimage.GetSpacing())

    # Read the matrix dimensions
    matdim = np.array(itkimage.GetSize())

    # Number of components
    numcomp = itkimage.GetNumberOfComponentsPerPixel()

    # Apply scaling factor
    if scFactor != 1:
        if fVerbose:
            print("    Applying scaling to data from .%s." % fileType)
        mhdmatrix *= scFactor
        origin *= scFactor
        spacing *= scFactor

    if fVerbose:
        print("     Matrix size: ", mhdmatrix.shape)
        fourD = numcomp > 1
        print("     4-dimensional matrix: ", fourD)
        if fourD:
            print("     4th dimension length: ", numcomp)
        print("     Matrix origin: ", origin)
        print("     Matrix spacing: ", spacing)
        print("     Matrix transformation: ", direction)

    return mhdmatrix, origin, spacing, matdim, direction, numcomp

# =============================================================================
#
# =============================================================================
def convertDicomDataToFile(dataMatrix, isVector=None,
                           dataOrigin=np.zeros(3),
                           dataSpacing=np.ones(3),
                           dataTransform=None,
                           folderPath=None, fileName=None,
                           useCompression=True, fileType="mhd",
                           fVerbose=False):
    '''
    Converts a given matrix to a file (.mhd by default)

    INPUTS:
        - dataMatrix [numpy array]
            The first three dimensions should be (z,y,x).
            A fourth dimension can be provided (time, velocity 3D, etc).
        - isVector [boolean] -> Optional
            True for outputting 4D images. If image is 4D and isVector=False,
            the image will be normalised.
        - dataOrigin [numpy array] -> Optional
            Origin point.
        - dataSpacing [numpy array] -> Optional
            Voxel (or pixel) spacing.
        - dataTransform [numpy array] -> Optional
            Tranformation vectors; length 9 (3 vectors in a sequence).
        - folderPath [string] -> Optional
            Destination folder path.
        - fileName [string] -> Optional
            File name.
        - fVerbose [bool] -> Optional
            Option for results information output.
    OUTPUTS:
        None.
    '''
    # Determine is the data matrix has a 4th dimension
    if isVector is None:
        isVector = dataMatrix.ndim > 3
    # If the data is 4D and isVector=False, get the norm of the array
    if not isVector and dataMatrix.ndim > 3:
        if fVerbose:
            # print("     [WARNING]: Normalising fourth dimenstion of matrix.")
            print("     [WARNING]: Using only first component of fourth dimenstion of matrix.")
        # dataMatrix = np.linalg.norm(dataMatrix, axis=3)
        dataMatrix = dataMatrix[:,:,:,0]
    # Transformation matrix
    if dataTransform is None:
        dataTransform = np.array([1, 0, 0, 0, 1, 0])
    v1 = dataTransform[0:3]
    v2 = dataTransform[3:6]
    v3 = np.cross(v1, v2)    # Previous non-orthogonal vectors due to rounding
    dataTransformNew = np.zeros(9)
    dataTransformNew[0:6] = dataTransform[0:6]
    dataTransformNew[6:9] = v3
    # Final file name
    if fileName is None:
        fileName = "DicomMatrixToFile"
    # Make sure the file path has the correct extension
    fileName = str(Path(fileName).stem) + "." + fileType
    # Fix the out folder path variables (if needed)
    if folderPath is None:
        if fVerbose:
            print("     Output folder path not provided. Saving to execution directory.")
        folderPath = "."
    elif not os.path.exists(folderPath):
        raise OSError("Output folder path not found.")
    # Make the full path to the output file
    filePath = os.path.join(folderPath, fileName)
    # Flip Z data if Z spacing is negative
    if dataSpacing[2] < 0:
        dataMatrix = np.flip(dataMatrix, axis=0)
        dataOrigin[2] += dataSpacing[2]*(dataMatrix.shape[0]-1)
        dataSpacing[2] *= -1
    # Print out information
    if fVerbose:
        print("Exporting data as .%s file." % fileType)
        print("     Output file: ", fileName)
        print("     Matrix size: ", dataMatrix.shape)
        print("     4-dimensional matrix: ", isVector)
        print("     Matrix origin: ", dataOrigin)
        print("     Matrix spacing: ", dataSpacing)
        print("     Matrix transformation: ", dataTransformNew)
    # Export .mhd
    sitk_img = sitk.GetImageFromArray(dataMatrix, isVector=isVector)
    sitk_img.SetSpacing(dataSpacing)
    sitk_img.SetOrigin(dataOrigin)
    sitk_img.SetDirection(dataTransformNew)
    sitk.WriteImage(sitk_img, filePath, useCompression=useCompression)

# =============================================================================
# CONVERT A SINGLE DICOM FILE TO AN IMAGE FILE FOR EASE OF ACCESS
# =============================================================================
def dicomToImage(dicomPath : Union[Path, str]=None,
                 df : pd.dataset.FileDataset=None,
                 outputPath : Union[Path, str]=Path("./ImageOut")):
    """
    Extracts the image information from a single DICOM file or object, and
    saves it as an image.

    INPUTS:
        dicomPath           : Path or str
            The path to the DICOM file. Ignored if df is provided.
        df                  : pd.dataset.FileDataset
            A DICOM object to be converted to image.
        outputPath          : Path or str
            The file path for the output image.

    OUTPUTS:
        None.
    """
    if df is None:
        try:
            df = pd.dcmread(dicomPath)
        except:
            raise DicomDataError("The provided path does not correspond to a valid DICOM file.")

    data = 255*normImage(df.pixel_array)
    # Make sure the output folder exists
    outputPath = Path(outputPath)
    outputPath.parent.mkdir(exist_ok=True, parents=True)

    img = Image.fromarray(data)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(outputPath.with_suffix(".png"))

# =============================================================================
# MAKE A FANCY 3D SLICE IN SPACE
# =============================================================================
def makeVtk3Dslice(sliceData, p0, vX, vY, dX, dY, outputPath="."):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    pointCoord = np.empty(shape=[sliceData.shape[0]+1,
                                 sliceData.shape[1]+1, 3])
    pointCoord[0, 0, :] = p0 - 0.5*dX*vX - 0.5*dY*vY
    # Fill the first row
    for ii in range(1, pointCoord.shape[1]):
        pointCoord[0, ii, :] = pointCoord[0, ii-1, :] + dX*vX
    # pointCoord[0, 1:, :] = pointCoord[0, 0, :] + dX*np.arange(1,pointCoord.shape[1]).reshape(-1,1)*vX.reshape(1,3)
    for ii in range(1, pointCoord.shape[0]):
        pointCoord[ii, :, :] = pointCoord[ii-1, :, :] + dY*vY.reshape(1,3)

    # print(pointCoord[0,0,:])
    points = pointCoord.reshape(-1,3)
    # for ii in range(pointCoord.shape[1]):
    #     print(points[ii+1,:]-points[ii,:])
    # print(points[0:(pointCoord.shape[1]+1),:])

    cells = np.empty(shape=[sliceData.shape[0]*sliceData.shape[1],5], dtype=np.uint64)
    celltypes = [pv.CellType.QUAD for _ in range(cells.shape[0])]

    for iY in range(sliceData.shape[0]):
        for iX in range(sliceData.shape[1]):
            iCell = iX + (iY*sliceData.shape[1])
            iPtA = iX + 0 + ((iY+0)*pointCoord.shape[1])
            iPtB = iX + 1 + ((iY+0)*pointCoord.shape[1])
            iPtC = iX + 1 + ((iY+1)*pointCoord.shape[1])
            iPtD = iX + 0 + ((iY+1)*pointCoord.shape[1])
            cells[iCell] = [4, iPtA, iPtB, iPtC, iPtD]
            # if iY<10:
            #     print(cells[iCell])
    grid = pv.UnstructuredGrid(cells.flatten(), celltypes, points)
    # Assign values
    sliceData = sliceData.reshape(sliceData.shape[0], sliceData.shape[1], -1)
    for ii in range(sliceData.shape[2]):
        grid.cell_data["values"] = sliceData[:,:,ii].astype(np.int16).flatten()
        if sliceData.shape[2]==1:
            grid.save(outputPath + ".vtk")
            break
        grid.save(outputPath + "_%03d.vtk" % ii)
        # grid.save(outputPath + "_%03d.ply" % ii)

# =============================================================================
# MAKE A FANCY 3D VOLUME IN SPACE
# =============================================================================
def makeVtk3Dvolume(volumeData, dataOrigin=np.zeros(3),
                    dataSpacing=np.ones(3), dataTransform=None,
                    folderPath=None, fileName=None, extension="vtk",
                    fVerbose=False):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    # Transformation matrix
    if dataTransform is None:
        dataTransform = np.array([1, 0, 0, 0, 1, 0])
    v1 = dataTransform[0:3]
    v2 = dataTransform[3:6]
    v3 = np.cross(v1, v2)    # Previous non-orthogonal vectors due to rounding
    tMat = createTransformationMatrix(v1, v2, v3, dataOrigin)

    # Coordinates
    dX = dataSpacing[0]
    dY = dataSpacing[1]
    dZ = dataSpacing[2]
    # Vectors
    xVec = dX*(np.arange(volumeData.shape[2]+1) - 0.5)
    yVec = dY*(np.arange(volumeData.shape[1]+1) - 0.5)
    zVec = dZ*(np.arange(volumeData.shape[0]+1) - 0.5)
    # print(xVec, yVec, zVec)
    # Matrices
    zMat, yMat, xMat = np.meshgrid(zVec, yVec, xVec, indexing="ij")
    # Transformed
    points = applyTransformation(
        xx=xMat, yy=yMat, zz=zMat, tMatrix=tMat, merOut=True
    )

    cells = np.empty(shape=[volumeData.size,9], dtype=np.uint64)
    celltypes = [pv.CellType.VOXEL for _ in range(cells.shape[0])]

    for iZ in range(volumeData.shape[0]):
        for iY in range(volumeData.shape[1]):
            for iX in range(volumeData.shape[2]):
                iCell = iX + \
                        (iY*volumeData.shape[2]) + \
                        (iZ*volumeData.shape[2]*volumeData.shape[1])
                iPtA = (iX+0) + ((iY+0)*zMat.shape[2]) + ((iZ+0)*zMat.shape[2]*zMat.shape[1])
                iPtB = (iX+1) + ((iY+0)*zMat.shape[2]) + ((iZ+0)*zMat.shape[2]*zMat.shape[1])
                iPtC = (iX+0) + ((iY+1)*zMat.shape[2]) + ((iZ+0)*zMat.shape[2]*zMat.shape[1])
                iPtD = (iX+1) + ((iY+1)*zMat.shape[2]) + ((iZ+0)*zMat.shape[2]*zMat.shape[1])
                iPtE = (iX+0) + ((iY+0)*zMat.shape[2]) + ((iZ+1)*zMat.shape[2]*zMat.shape[1])
                iPtF = (iX+1) + ((iY+0)*zMat.shape[2]) + ((iZ+1)*zMat.shape[2]*zMat.shape[1])
                iPtG = (iX+0) + ((iY+1)*zMat.shape[2]) + ((iZ+1)*zMat.shape[2]*zMat.shape[1])
                iPtH = (iX+1) + ((iY+1)*zMat.shape[2]) + ((iZ+1)*zMat.shape[2]*zMat.shape[1])
                cells[iCell] = [
                    8, iPtA, iPtB, iPtC, iPtD, iPtE, iPtF, iPtG, iPtH
                ]

    grid = pv.UnstructuredGrid(cells.flatten(), celltypes, points)

    # Final file name
    if fileName is None:
        fileName = "MatrixToMhd"
     # If an extension is provided, remove it
    if fileName.endswith("."+extension):
        fileName = fileName[:-4]
    # Fix the out folder path variables (if needed)
    if folderPath is None:
        if fVerbose:
            print("     Output folder path not provided. Saving to execution directory.")
        folderPath = "."
    elif not os.path.exists(folderPath):
        raise OSError("Output folder path not found.")
    # Make the full path to the output file
    filePath = os.path.join(folderPath, fileName)

    # Assign values
    volumeData = volumeData.reshape(
        volumeData.shape[0], volumeData.shape[1], volumeData.shape[2], -1
    )
    for ii in range(volumeData.shape[3]):
        grid.cell_data["values"] = volumeData[:,:,:,ii].astype(np.int16).flatten()
        if volumeData.shape[3]==1:
            grid.save(filePath + ".%s" % extension)
            break
        grid.save(filePath + "_%03d.%s" % (ii, extension))

# =============================================================================
# END
# =============================================================================
