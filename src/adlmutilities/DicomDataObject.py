"""
# These are function developed by me to perform several day to day tasks.
# They are part of the repository adlmutilities, available at the repository
# link below.
#   Author: André Da Luz Moreira
#   Date: 2025.02
#   Repository: https://github.com/deconildo/MyPythonUtilities.git
#   License: Affero-GPL-3.0-or-later
"""
# =========================================================================== #
# Import packages, etc
# =========================================================================== #
import numpy as np
import os
from datetime import date
from tqdm import tqdm
from numbers import Number
from pathlib import Path
from shutil import rmtree, copyfile
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# string and random are used in creating patient ID tags
import string
import random
import copy
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
from . import linAlg
from .exceptions import *
from .dicomUtils import *
from .misc import printFuncAndCaller, printWarning, classLookup
from .fileWriters import dicomTagsToFile

"""
TODO:
    - Correctly identify the types of function INPUTS
    - Correctly identify the types of function OUTPUTS
"""
# =========================================================================== #
# MAIN CLASS
# =========================================================================== #
class DicomDataObject(object):
    """
    Add class description.
    """
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# INITIALISE!!
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    def __init__(self,
                 dicomObject=None,
                 PatientId=None,
                 PathDicom=None,
                 PathOUT="DataOut",
                 DicomDataType="DICOM",
                 DicomHeartRate=None,
                 DicomNumberOfDimensions=1,
                 Dicom4dMrWithContrast=False,
                 DicomDownsamplingFactorXY=1,
                 DicomDownsamplingFactorZZ=1,
                 DicomCorrectLevels=False,
                 ExportToSingleFolder=True,
                 ExportToSortedFolder=False,
                 ExportToMhd=False,
                 Verbose=False,
                 Debug=False):
        if self.__class__.__name__ == "DicomDataObject":
            self.setVerbose(Verbose)
            self.setDebug(Debug)
        # This in kinda useless, but I have it here for debugging
        if self.getVerbose():
            print("\n* Initialising `DicomDataObject` class.")
            if self.getDebug():
                print("     DEBUG MODE IS ON!")
        # The day is always set
        self._Today = date.today()
        # Check if it's a copy of a default initialisation
        copyConstr = False
        for subC in classLookup(type(dicomObject)):
            if subC.__name__ == "DicomDataObject":
                copyConstr = True
                break
        # Main initialisation
        if copyConstr:
            self.__copyConstruct(source=dicomObject)
            self.clearDicomActiveVariables()
        else:
            # Set the general object-specific variables
            self.setPatientId(PatientId=PatientId)
            self.setPathDicom(PathDicom=PathDicom)
            self.setPathOUT(PathOUT=PathOUT)
            self.setDicomDataType(DicomDataType=DicomDataType)
            self.setDicomHeartRate(DicomHeartRate=DicomHeartRate)
            self.setDicomNumberOfDimensions(
                DicomNumberOfDimensions=DicomNumberOfDimensions)
            self.setDicom4dMrWithContrast(
                Dicom4dMrWithContrast=Dicom4dMrWithContrast)
            self.setDicomTimes()
            self.setDicomDownsamplingFactorXY(
                DicomDownsamplingFactorXY=DicomDownsamplingFactorXY)
            self.setDicomDownsamplingFactorZZ(
                DicomDownsamplingFactorZZ=DicomDownsamplingFactorZZ)
            self.setDicomCorrectLevels(DicomCorrectLevels=DicomCorrectLevels)
            self.setExportToSingleFolder(ExportToSingleFolder=ExportToSingleFolder)
            self.setExportToSortedFolder(ExportToSortedFolder=ExportToSortedFolder)
            self.setExportToMhd(ExportToMhd=ExportToMhd)
            # Set some base variables as empty
            self.clearDicomInfoVariables()
            self.clearInterpSlcVariables()

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# COPY CONSTRUCTOR
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    def __copyConstruct(self, source):
        if self.getVerbose():
            print("     Initialising as a copy from a '%s' object." %
                  type(source).__name__)
        self._PatientId = source._PatientId
        self._PathDicom = source._PathDicom
        self._PathOUT = source._PathOUT
        self._PathOutSingle = source._PathOutSingle
        self._PathOutMhd = source._PathOutMhd
        self._PathOutVtk = source._PathOutVtk
        self._DicomDataType = source._DicomDataType
        self._DicomHeartRate = source._DicomHeartRate
        self._DicomNumberOfSteps = source._DicomNumberOfSteps
        self._DicomNumberOfDimensions = source._DicomNumberOfDimensions
        self._Dicom4dMrWithContrast = source._Dicom4dMrWithContrast
        self._DicomTimes = source._DicomTimes
        self._DicomDownsamplingFactorXY = source._DicomDownsamplingFactorXY
        self._DicomDownsamplingFactorZZ = source._DicomDownsamplingFactorZZ
        self._DicomCorrectLevels = source._DicomCorrectLevels
        self._ExportToSingleFolder = source._ExportToSingleFolder
        self._ExportToSortedFolder = source._ExportToSortedFolder
        self._ExportToMhd = source._ExportToMhd
        self._DicomList = source._DicomList
        self._DicomInstaNums = source._DicomInstaNums
        self._DicomSliceLocs = source._DicomSliceLocs
        self._DicomNumDtFound = source._DicomNumDtFound
        self._DicomDtNumFiles = source._DicomDtNumFiles
        self._DicomDtFileIndi = source._DicomDtFileIndi
        self._DicomDtOriginPt = source._DicomDtOriginPt
        self._DicomDtRotation = source._DicomDtRotation
        self._DicomDtVoxSpace = source._DicomDtVoxSpace
        self._DicomDtMatrixSz = source._DicomDtMatrixSz
        self._DicomDtResInter = source._DicomDtResInter
        self._DicomDtResSlope = source._DicomDtResSlope
        self._DicomDtSclSlope = source._DicomDtSclSlope
        self._DicomDtDataMatr = source._DicomDtDataMatr
        self._DicomDtGencTags = source._DicomDtGencTags
        self._DicomDtGencText = source._DicomDtGencText
        try:
            self._InterpSlcTrf = source._InterpSlcTrf
            self._InterpSlcRes = source._InterpSlcRes
            self._InterpSlcSpc = source._InterpSlcSpc
            self._InterpSlcRot = source._InterpSlcRot
            self._InterpTimRng = source._InterpTimRng
            self._InterpolatedData = source._InterpolatedData
            self._InterpolatedRefPnts = source._InterpolatedRefPnts
            self._InterpolatedRefRotM = source._InterpolatedRefRotM
            self._InterpSlcIds = source._InterpSlcIds
        except:
            self.clearInterpSlcVariables()
        try:
            self.setInterpTimStp(source.getInterpTimStp())
        except:
            self.setInterpTimStp()

        self.clearInterpolationTempVars()

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# SETTERS / GETTERS - VARIABLES PERTAINING TO GENERAL OBJECT AND DICOM DATA
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # _Debug
    def getDebug(self) -> bool:
        return self._Debug

    def setDebug(self, Debug: bool) -> None:
        self._Debug = Debug
        if Debug:
            print("     WARNING: Debug set to True. I'll be SUPER noisy!\n")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _Verbose
    def getVerbose(self) -> bool:
        return self._Verbose

    def setVerbose(self, Verbose: bool) -> None:
        self._Verbose = Verbose
        if Verbose:
            print("     WARNING: Verbose set to True. I'll be noisy!\n")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _PatientId
    def getPatientId(self) -> str:
        return self._PatientId

    def setPatientId(self,
                     PatientId: str = None,
                     randomId: bool = False,
                     fVerbose: bool = None) -> None:
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if randomId or PatientId is None:
            self._PatientId = ("%04d.%02d.%02d_" % (
                self._Today.year, self._Today.month, self._Today.day))
            self._PatientId += "".join(random.choices(
                string.ascii_uppercase+string.digits, k=12))
        else:
            self._PatientId = PatientId
        if fVerbose:
            print("Patient ID set to: %s" % self._PatientId)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _PathDicom
    @property
    def dicomPath(self) -> str:
        return self.getPathDicom()

    def getPathDicom(self) -> str:
        if self._PathDicom is None:
            raise DicomDataError("DICOM data path not defined.")
        return self._PathDicom

    def setPathDicom(self,
                     PathDicom: Union[Path, str] = None,
                     fVerbose: bool = None) -> None:
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if isinstance(PathDicom, (str, Path)):
            self._PathDicom = PathDicom
        elif PathDicom is None:
            pass
        else:
            raise InputError("The path provided is invalid.")

        if PathDicom is not None:
            if fVerbose:
                print("DICOM data path variable set to: %s" % self._PathDicom)
                if not os.path.exists(self._PathDicom):
                    print("[WARNING]: provided DICOM data path does not exist.")
        else:
            if fVerbose:
                print("DICOM data path NOT set.")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _PathOUT
    def getPathOut(self):
        if self._PathOUT is None:
            raise DataError("Data output path not defined.")
        return self._PathOUT

    def setPathOUT(self, PathOUT: str = None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        self._PathOUT = PathOUT
        if PathOUT is not None:
            self._PathOutSingle = os.path.join(self._PathOUT, "AllData")
            self._PathOutMhd = os.path.join(self._PathOUT, "mhdFiles")
            self._PathOutVtk = os.path.join(self._PathOUT, "vtkFiles")
            if fVerbose:
                print("Data output path set to: %s" % self._PathOUT)
                if not os.path.exists(self._PathOUT):
                    print("[WARNING]: provided data output path does exist (will be created automatically).")
                print("DICOM data output path set to: %s" %
                      self._PathOutSingle)
                print("MHD data output path set to: %s" % self._PathOutMhd)
                print("VTK data output path set to: %s" % self._PathOutVtk)
        else:
            if fVerbose:
                print("Data output paths NOT set.")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDataType
    def getDicomDataType(self):
        return self._DicomDataType

    def setDicomDataType(self, DicomDataType: str = None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if DicomDataType in ["DICOM", "CT", "MRI", "4DFLOWMRI", "MRI_multiframe", "4DFLOWMRI_multiframe"]:
            self._DicomDataType = DicomDataType
            if fVerbose:
                print("DICOM data type set to %s." % DicomDataType)
        else:
            self._DicomDataType = "DICOM"
            if fVerbose:
                print("No valid input provided. Data type set to DICOM.")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Check if data is multiframe
    def __checkMultiframe(self):
        if self.getDicomDataType()[-10:] == "multiframe":
            return True
        return False

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomHeartRate
    def getDicomHeartRate(self):
        return self._DicomHeartRate

    def setDicomHeartRate(self, DicomHeartRate: int =None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if isinstance(DicomHeartRate, (int, float)):
            self._DicomHeartRate = int(DicomHeartRate)
            if fVerbose:
                print("Heart rate set to %d [bpm]." % self._DicomHeartRate)
            self.setDicomTimes()
        else:
            self._DicomHeartRate = None
            if fVerbose:
                print("No valid input provided. Heart rate set to 'None'.")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomNumberOfSteps
    def getDicomNumberOfSteps(self):
        if self._DicomNumberOfSteps is None:
            self.sortDicomTimeSteps()
        return self._DicomNumberOfSteps

    def setDicomNumberOfSteps(self, DicomNumberOfSteps: int = None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if isinstance(DicomNumberOfSteps, (int, float)):
            self._DicomNumberOfSteps = int(DicomNumberOfSteps)
            if fVerbose:
                print("Number of DICOM time steps set to: %d" %
                      self._DicomNumberOfSteps)
            self.setDicomTimes()
        else:
            self._DicomNumberOfSteps = None
            if fVerbose:
                print("No valid input provided. Number of DICOM time steps set to 'None'.")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomNumberOfDimensions
    def getDicomNumberOfDimensions(self):
        return self._DicomNumberOfDimensions

    def setDicomNumberOfDimensions(self,
                                   DicomNumberOfDimensions: int = None,
                                   fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if DicomNumberOfDimensions == 1 or DicomNumberOfDimensions == 3:
            self._DicomNumberOfDimensions = DicomNumberOfDimensions
            if fVerbose:
                print("Number of DICOM dimensions set to %d." %
                      self._DicomNumberOfDimensions)
        elif DicomNumberOfDimensions == 4:
            self._DicomNumberOfDimensions = DicomNumberOfDimensions
            if fVerbose:
                print("Number of DICOM dimensions set to %d (4D data with contrast)." %
                      self._DicomNumberOfDimensions)
        else:
            self._DicomNumberOfDimensions = 1
            if fVerbose:
                print("No valid input provided. Number of DICOM dimensions set to default (%d)." %
                      self._DicomNumberOfDimensions)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _Dicom4dMrWithContrast
    def getDicom4dMrWithContrast(self):
        return self._Dicom4dMrWithContrast

    def setDicom4dMrWithContrast(self,
                                 Dicom4dMrWithContrast: bool = None,
                                 fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if isinstance(Dicom4dMrWithContrast, bool):
            self._Dicom4dMrWithContrast = Dicom4dMrWithContrast
            if fVerbose:
                print("Dicom4dMrWithContrast set to: ", Dicom4dMrWithContrast)
        else:
            self._Dicom4dMrWithContrast = False
            if fVerbose:
                print("No valid input provided. Dicom4dMrWithContrast set to: False")
        if fVerbose:
            if self.getDicom4dMrWithContrast():
                print("     4D Flow MRI constrast will be included, if found.")
            else:
                print(
                    "     4D Flow MRI constrast will NOT be included, EVEN if found.")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomTimes
    def getDicomTimes(self):
        return self._DicomTimes

    def getDicomTime(self, cDt):
        return self._DicomTimes[cDt]

    def setDicomTimes(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        try:
            self._DicomTimes = np.arange(
                0, 60/self._DicomHeartRate, (60/self._DicomHeartRate)/self._DicomNumberOfSteps)
            if fVerbose:
                print("The DICOM data correspond to the following %d time values:" %
                      self._DicomNumberOfSteps)
                print(self._DicomTimes)
        except:
            self._DicomTimes = None
            if fVerbose:
                print(
                    "DICOM time values not calculated (YET!). Heart Rate of Number of Steps not set.")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDownsamplingFactorXY
    def getDicomDownsamplingFactorXY(self):
        return self._DicomDownsamplingFactorXY

    def setDicomDownsamplingFactorXY(self, DicomDownsamplingFactorXY: int = None):
        try:
            if self._DicomDownsamplingFactorXY != DicomDownsamplingFactorXY:
                self.clearDicomActiveVariables()
        except:
            pass
        if DicomDownsamplingFactorXY is None:
            self._DicomDownsamplingFactorXY = 1
        else:
            self._DicomDownsamplingFactorXY = DicomDownsamplingFactorXY

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDownsamplingFactorZZ
    def getDicomDownsamplingFactorZZ(self):
        return self._DicomDownsamplingFactorZZ

    def setDicomDownsamplingFactorZZ(self, DicomDownsamplingFactorZZ: int = None):
        try:
            if self._DicomDownsamplingFactorZZ != DicomDownsamplingFactorZZ:
                self.clearDicomActiveVariables()
        except:
            pass
        if DicomDownsamplingFactorZZ is None:
            self._DicomDownsamplingFactorZZ = 1
        else:
            self._DicomDownsamplingFactorZZ = DicomDownsamplingFactorZZ

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomCorrectLevels
    def getDicomCorrectLevels(self):
        return self._DicomCorrectLevels

    def setDicomCorrectLevels(self, DicomCorrectLevels: bool):
        self._DicomCorrectLevels = DicomCorrectLevels

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _ExportToSingleFolder
    def getExportToSingleFolder(self):
        return self._ExportToSingleFolder

    def setExportToSingleFolder(self, ExportToSingleFolder):
        # ADD VERBOSE AND VARIABLE CHECKING
        self._ExportToSingleFolder = ExportToSingleFolder

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _ExportToSortedFolder
    def getExportToSortedFolder(self):
        return self._ExportToSortedFolder

    def setExportToSortedFolder(self, ExportToSortedFolder):
        # ADD VERBOSE AND VARIABLE CHECKING
        self._ExportToSortedFolder = ExportToSortedFolder

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _ExportToMhd
    def getExportToMhd(self):
        return self._ExportToMhd

    def setExportToMhd(self, ExportToMhd):
        # ADD VERBOSE AND VARIABLE CHECKING
        self._ExportToMhd = ExportToMhd

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# SETTERS / GETTERS - VARIABLES PERTAINING TO THE WHOLE DICOM DATASET
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # _DicomList
    def getDicomList(self, dmN):
        if len(self._DicomList) == 0:
            self.extractDicomInfo()
        return self._DicomList[dmN]

    def setDicomList(self, dmN, dicomList):
        self._DicomList[dmN] = dicomList

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomInstaNums
    def getDicomInstanceNumbers(self, dmN):
        if len(self._DicomInstaNums) == 0:
            self.extractDicomInfo()
        return self._DicomInstaNums[dmN]

    def setDicomInstanceNumbers(self, dmN, dicomInstNums):
        self._DicomInstaNums[dmN] = dicomInstNums

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomSliceLocs
    def getDicomSliceLocations(self, dmN):
        if len(self._DicomSliceLocs) == 0:
            self.extractDicomInfo()
        return self._DicomSliceLocs[dmN]

    def setDicomSliceLocations(self, dmN, dicomSliceLocs):
        self._DicomSliceLocs[dmN] = dicomSliceLocs

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomNumDtFound
    def getDicomNumDtFound(self):
        if self._DicomNumDtFound == -1:
            self.sortDicomTimeSteps()
        return self._DicomNumDtFound

    def setDicomNumDtFound(self, numDtFound):
        self._DicomNumDtFound = numDtFound

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtNumFiles
    def getDicomDtNumFiles(self, dmN):
        if len(self._DicomDtNumFiles) == 0:
            self.sortDicomTimeSteps()
        return self._DicomDtNumFiles[dmN]

    def setDicomDtNumFiles(self, dmN, dicomDtNumFiles):
        self._DicomDtNumFiles[dmN] = dicomDtNumFiles

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtFileIndi
    def getDicomDtFileIndi(self, dmN):
        if len(self._DicomDtFileIndi) == 0:
            self.sortDicomTimeSteps()
        return self._DicomDtFileIndi[dmN]

    def setDicomDtFileIndi(self, dmN, dicomDtFileIndi):
        self._DicomDtFileIndi[dmN] = dicomDtFileIndi


    def checkDicomActiveDicts(self, dmN):
        if dmN not in self._DicomDtDataMatr.keys():
            self._DicomDtOriginPt[dmN] = {}
            self._DicomDtRotation[dmN] = {}
            self._DicomDtVoxSpace[dmN] = {}
            self._DicomDtMatrixSz[dmN] = {}
            self._DicomDtResInter[dmN] = {}
            self._DicomDtResSlope[dmN] = {}
            self._DicomDtSclSlope[dmN] = {}
            self._DicomDtDataMatr[dmN] = {}

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtOriginPt
    def getDicomDtOriginPt(self, dmN, dtN=0):
        return self._DicomDtOriginPt[dmN][dtN]

    def setDicomDtOriginPt(self, dmN, dtN, originPt):
        self.checkDicomActiveDicts(dmN)
        self._DicomDtOriginPt[dmN][dtN] = originPt

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtRotation
    def getDicomDtRotation(self, dmN, dtN=0):
        return self._DicomDtRotation[dmN][dtN]

    def setDicomDtRotation(self, dmN, dtN, dtRot):
        self.checkDicomActiveDicts(dmN)
        self._DicomDtRotation[dmN][dtN] = dtRot

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtVoxSpace
    def getDicomDtVoxSpace(self, dmN, dtN=0):
        return self._DicomDtVoxSpace[dmN][dtN]

    def setDicomDtVoxSpace(self, dmN, dtN, voxSpace):
        self.checkDicomActiveDicts(dmN)
        self._DicomDtVoxSpace[dmN][dtN] = voxSpace

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtMatrixSz
    def getDicomDtMatrixSz(self, dmN, dtN=0):
        return self._DicomDtMatrixSz[dmN][dtN]

    def setDicomDtMatrixSz(self, dmN, dtN, matSize):
        self.checkDicomActiveDicts(dmN)
        self._DicomDtMatrixSz[dmN][dtN] = matSize

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtResInter
    def getDicomDtResInter(self, dmN, dtN=0):
        return self._DicomDtResInter[dmN][dtN]

    def setDicomDtResInter(self, dmN, dtN, resInt):
        self.checkDicomActiveDicts(dmN)
        self._DicomDtResInter[dmN][dtN] = resInt

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtResSlope
    def getDicomDtResSlope(self, dmN, dtN=0):
        return self._DicomDtResSlope[dmN][dtN]

    def setDicomDtResSlope(self, dmN, dtN, resSlope):
        self.checkDicomActiveDicts(dmN)
        self._DicomDtResSlope[dmN][dtN] = resSlope

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtSclSlope
    def getDicomDtSclSlope(self, dmN, dtN=0):
        return self._DicomDtSclSlope[dmN][dtN]

    def setDicomDtSclSlope(self, dmN, dtN, sclSlope):
        self.checkDicomActiveDicts(dmN)
        self._DicomDtSclSlope[dmN][dtN] = sclSlope

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _DicomDtDataMatr
    def getDicomDtDataMatr(self, dmN, dtN=0):
        return self._DicomDtDataMatr[dmN][dtN]

    def setDicomDtDataMatr(self, dmN, dtN, dataMatrix):
        self.checkDicomActiveDicts(dmN)
        self._DicomDtDataMatr[dmN][dtN] = dataMatrix

    def clearDicomDtDataMatr(self, dmN=None, dtN=None, full=False):
        if full:
            self._DicomDtDataMatr = {}
        elif dmN is not None:
            return self._DicomDtDataMatr.pop(dmN)
        elif dtN is not None:
            return self._DicomDtDataMatr[self.getDicomActiveDimension(fVerbose=False)].pop(dtN)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Check if a data matrix exists
    def checkDataMatrix(self, dmN, dtN):
        if dmN in self._DicomDtDataMatr.keys() and dtN in self._DicomDtDataMatr[dmN].keys():
            return True
        return False

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# SETTERS / GETTERS - VARIABLES PERTAINING TO THE ACTIVE DICOM TIME STEP
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # Get the active DICOM time step
    def getDicomActiveTimeStep(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print("Retrieving active DICOM time step (dt = %d)." % self.DicomActiveDt)
        if self.DicomActiveDt < 0 or self.DicomActiveDt >= self.getDicomNumDtFound():
            raise DicomDataError(
                "     Active time step %d should be larger or equal to 0 and smaller than %d (NumberOfTimes-1)" % (self.DicomActiveDt, (self.getDicomNumDtFound()-1)))

        return self.DicomActiveDt

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Set the active DICOM time step
    def setDicomActiveTimeStep(self, cDt, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        # Check the input is an integer and that the range is valid
        if isinstance(cDt, float):
            printWarning(
                "Provided time step is a float and will be converted to 'int'.")
            cDt = int(cDt)
        if cDt < 0 or cDt >= self.getDicomNumDtFound():
            raise DicomDataError(
                "     Active time step %d should be larger or equal to 0 and smaller than %d (NumberOfTimes-1)" % (cDt, (self.getDicomNumDtFound()-1)))
        # Verbose
        if fVerbose:
            print("Setting active DICOM time step to dt = ", cDt)
        # Finalise
        self.DicomActiveDt = cDt

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Get the active DICOM dimension
    def getDicomActiveDimension(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print("Retrieving active DICOM dimension (dim = %d)." %
                  self.DicomActiveDimension)
        if self.DicomActiveDimension < 0 or self.DicomActiveDimension >= (self.getDicomNumberOfDimensions()+1):
            raise DicomDataError("     Active dimension %d should be larger or equal to 0 and smaller than %d (NumberOfDimensions+1)" %
                                 (self.DicomActiveDimension, (self.getDicomNumberOfDimensions()+1)))
        else:
            return self.DicomActiveDimension

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Set the active DICOM dimension
    def setDicomActiveDimension(self, dim, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if dim < 0 or dim >= (self.getDicomNumberOfDimensions()+1):
            raise DicomDataError("     Active dimension %d should be larger or equal to 0 and smaller than %d (NumberOfDimensions+1)" %
                                 (dim, (self.getDicomNumberOfDimensions()+1)))
        if fVerbose:
            print("Setting active DICOM dimension to dim = ", dim)
        self.DicomActiveDimension = dim

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Get CT data matrix information for active CT time step from DICOM object
    def setDicomProperties_frmSlice(self,
                                  df0,
                                  dVz=None,
                                  cDt=None,
                                  cDi=None,
                                  fVerbose=None):
        """
        """
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print(
                "Extracting DICOM data origin, spacing, matrix size and rescaling at initial slice.")

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Get current time and dimension indices
        if cDt is None:
            cDt = self.getDicomActiveTimeStep(fVerbose=False)
        if cDi is None:
            cDi = self.getDicomActiveDimension(fVerbose=False)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Get the tag information from the DICOM file
        self._DicomDtGencText[cDt] = (r"%s" % df0.__str__()).encode('ascii', 'ignore')
        self._DicomDtGencTags[cDt] = copy.deepcopy(df0)
        del self._DicomDtGencTags[cDt].PixelData

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Get data origin point
        self.setDicomDtOriginPt(cDi, cDt, np.array(df0.ImagePositionPatient))

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Get the data rotation information
        dtRot = np.empty(shape=[3, 3])
        # X axis
        dtRot[:, 0] = linAlg.normVector(np.array(df0.ImageOrientationPatient[0:3]))
        # Y axis (might not be orthogonal to X because of rounding)
        dtRot[:, 1] = linAlg.normVector(np.array(df0.ImageOrientationPatient[3:6]))
        # Z axis (force orthogonality with X and Y)
        dtRot[:, 2] = linAlg.calcNormal(V1=dtRot[:, 0], V2=dtRot[:, 1])
        # Y axis (force orthogonality with X and Z)
        dtRot[:, 1] = linAlg.calcNormal(V1=dtRot[:, 2], V2=dtRot[:, 0])
        # Assign it
        self.setDicomDtRotation(cDi, cDt, dtRot)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Set voxel spacing in 3D matrix (accounting for downsampling)
        dVx = self.getDicomDownsamplingFactorXY()*float(df0.PixelSpacing[0])
        dVy = self.getDicomDownsamplingFactorXY()*float(df0.PixelSpacing[1])
        if dVz is None:
            # The 0.5 term has to do with overlap.
            # TO-DO: find how to extract the overlap from one DICOM file
            #               (is it even possible??)
            dVz = -0.5*self.getDicomDownsamplingFactorZZ() * \
                float(df0.SliceThickness)
        self.setDicomDtVoxSpace(cDi, cDt, np.array([dVx, dVy, dVz]))

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Define downsampling vectors in X and Y
        self.DownsamplingIndVecX = np.arange(
            0, int(df0.Columns), self.getDicomDownsamplingFactorXY())
        self.DownsamplingIndVecY = np.arange(
            0, int(df0.Rows), self.getDicomDownsamplingFactorXY())

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Set 3D matrix size (accounting for downsampling)
        self.setDicomDtMatrixSz(
            cDi, cDt,
            np.array([self.DownsamplingIndVecX.size,
                      self.DownsamplingIndVecY.size,
                      self.DownsamplingIndVecZ.size])
        )

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Dicom rescaling parameters
        self.setDicomDtResInter(cDi, cDt, int(df0.RescaleIntercept))
        self.setDicomDtResSlope(cDi, cDt, int(df0.RescaleSlope))
        # (ADLM) This is specific to Phillips scanners.
        self.setDicomDtSclSlope(cDi, cDt, None)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Print things if verbose
        if fVerbose and cDt==0:
            self.printDicomDataInformation()

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Check that some parameters are consistent between dimensions
        if cDi > 0:
            if fVerbose:
                print(
                    "Comparing new DICOM information for dimension %d with previous dimension." % cDi)
                self.printDicomDataInformation(cDi=cDi)
            if self.getDicomDtOriginPt(cDi, cDt) != self.getDicomDtOriginPt(cDi-1, cDt):
                raise DicomDataError("ORIGIN POINTS DO NOT MATCH.")
            if self.getDicomDtVoxSpace(cDi, cDt) != self.getDicomDtVoxSpace(cDi-1, cDt):
                raise DicomDataError("VOXEL SPACINGS DO NOT MATCH.")
            if self.getDicomDtMatrixSz(cDi, cDt) != self.getDicomDtMatrixSz(cDi-1, cDt):
                raise DicomDataError("MATRIX SIZES DO NOT MATCH.")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def setDicomProperties_Multiframe(self,
                                     cDi=None,
                                     fVerbose=None):
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            # TODO: Set print message here.
            print()

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Get current dimension indices
        if cDi is None:
            cDi = self.getDicomActiveDimension(fVerbose=fVerbose)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Read the and pre-process the multifram file
        mfDataDict = readMultiframeMr(
            dicomPath=self.getPathDicom(),
            downsXY=self.getDicomDownsamplingFactorXY(),
            downsZZ=self.getDicomDownsamplingFactorZZ()
        )

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        self.setDicomDtNumFiles(0, mfDataDict["dtNumSls"])
        self.setDicomDtFileIndi(0, None)
        self.setDicomNumDtFound( mfDataDict["dtN"])

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Get the tag information from the DICOM file
        self._DicomDtGencText[0] = mfDataDict["dicomTags"]
        self._DicomDtGencTags[0] = mfDataDict["dicomObj"]

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        timeRange = range(self.getDicomNumDtFound())
        for cDt in timeRange:
            self.setDicomDtOriginPt(cDi, cDt, mfDataDict["slicePos"][cDt])
            self.setDicomDtRotation(cDi, cDt, mfDataDict["sliceRot"][cDt])
            self.setDicomDtVoxSpace(cDi, cDt, mfDataDict["sliceVSz"][cDt])
            self.setDicomDtMatrixSz(cDi, cDt, mfDataDict["matrixSz"][cDt])
            self.setDicomDtResInter(cDi, cDt, mfDataDict["sliceRIn"][cDt])
            self.setDicomDtResSlope(cDi, cDt, mfDataDict["sliceRSl"][cDt])
            self.setDicomDtSclSlope(cDi, cDt, mfDataDict["sliceSSl"][cDt])
            self.setDicomDtDataMatr(cDi, cDt, mfDataDict["dataMatr"][cDt])

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Set active variables for the active CT time step
    def setDicomActiveVariables(self,
                                cDt=None, cDi=None,
                                resetDicomObj=True, fVerbose=None):
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print(
                "Assigning variables associated with the active DICOM time step and dimension.")
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #

        # Get current time and dimension indices
        if cDt is None:
            cDt = self.getDicomActiveTimeStep(fVerbose=False)
        if cDi is None:
            cDi = self.getDicomActiveDimension(fVerbose=False)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Get existing data for active variables
        self.DicomActiveOriginPt = self.getDicomDtOriginPt(cDi, cDt)
        self.DicomActiveRotation = self.getDicomDtRotation(cDi, cDt)
        self.DicomActiveVxSpacin = self.getDicomDtVoxSpace(cDi, cDt)
        self.DicomActiveMatrSize = self.getDicomDtMatrixSz(cDi, cDt)
        self.DicomActiveRescIntp = self.getDicomDtResInter(cDi, cDt)
        self.DicomActiveRescSlop = self.getDicomDtResSlope(cDi, cDt)
        self.DicomActiveScalSlop = self.getDicomDtSclSlope(cDi, cDt)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # And initialise the others
        if resetDicomObj:
            # TO-DO: Should this be here??? These dictionaries are reset in
            # clearDicomActiveVariables()
            self.DicomActiveStoreDicom = {}
            for ii in range(self.getDicomNumberOfDimensions()):
                self.DicomActiveStoreDicom[ii] = {}
        if fVerbose:
            self.printDicomDataInformation()

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # DicomActiveOriginPt
    def getDicomActiveOriginPt(self):
        return self.DicomActiveOriginPt

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # DicomActiveRotation
    def getDicomActiveRotation(self):
        return self.DicomActiveRotation

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # DicomActiveVxSpacin
    def getDicomActiveVxSpacin(self):
        return self.DicomActiveVxSpacin

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # DicomActiveMatrSize
    def getDicomActiveMatrSize(self):
        return self.DicomActiveMatrSize

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # DicomActiveRescIntp
    def getDicomActiveRescIntp(self):
        return self.DicomActiveRescIntp

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # DicomActiveRescSlop
    def getDicomActiveRescSlop(self):
        return self.DicomActiveRescSlop

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # DicomActiveScalSlop
    def getDicomActiveScalSlop(self):
        return self.DicomActiveScalSlop

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # DicomActive3dMatrix
    def getDicomActive3dMatrix(self, cDt=None, cDi=None,
                               rescaleDicomData=True, fVerbose=None):
        # Time input
        if cDt is None:
            cDt = self.getDicomActiveTimeStep(fVerbose=False)
        else:
            self.setDicomActiveTimeStep(cDt=cDt, fVerbose=False)

        # Dimension input
        if cDi is None:
            cDi = self.getDicomActiveDimension(fVerbose=False)
        else:
            self.setDicomActiveDimension(dim=cDi, fVerbose=False)

        # Verify if the data exists
        if not self.checkDataMatrix(cDi, cDt):
            if self.getDicomDataType() == "MRI_multiframe":
                self.setDicomProperties_Multiframe(cDi=0, fVerbose=fVerbose)
            else:
                self.__DicomDataToMatrix(
                    cDt=cDt, cDi=cDi,
                    rescaleDicomData=rescaleDicomData,
                    fVerbose=fVerbose
                )

        self.setDicomActiveVariables(fVerbose=fVerbose)

        # Apply rescaling if needed
        if rescaleDicomData:
            return self.rescaleDicomData(
                dataMatrix=self.getDicomDtDataMatr(cDi, cDt)
            )

        # Or just return the data
        return self.getDicomDtDataMatr(cDi, cDt)

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# SETTERS / GETTERS - VARIABLES PERTAINING TO DATA TO SLICE INTERPOLATION
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # All 3 interpolation result parameters
    def __setInterpolation(self, iData, iRefP, iRotM, sliceId):
        self.__setInterpolatedData(iData=iData, sliceId=sliceId)
        self.__setInterpolatedRefPnt(iRefP=iRefP, sliceId=sliceId)
        self.__setInterpolatedRefRotM(iRotM=iRotM, sliceId=sliceId)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpolatedData
    def __setInterpolatedData(self, iData, sliceId):
        self._InterpolatedData[sliceId] = iData

    def getInterpolatedData(self, iTime = None, sliceId=None):
        if sliceId is None:
            return self._InterpolatedData
        try:
            if iTime is None:
                return self._InterpolatedData[sliceId]
            else:
                timeInd = np.nonzero(np.array(self.getInterpTimRng())==iTime)[0][0]
                return self._InterpolatedData[sliceId][timeInd]
        except:
            return None

    def checkInterpolatedData(self, sliceId):
        return sliceId in self._InterpolatedData

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpolatedRefPnts
    def __setInterpolatedRefPnt(self, iRefP, sliceId):
        self._InterpolatedRefPnts[sliceId] = np.array(iRefP).reshape(3)

    def getInterpolatedRefPnt(self, sliceId=None):
        if sliceId is None:
            return self._InterpolatedRefPnts
        try:
            return self._InterpolatedRefPnts[sliceId]
        except:
            return None

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpolatedRefRotM
    def __setInterpolatedRefRotM(self, iRotM, sliceId):
        self._InterpolatedRefRotM[sliceId] = iRotM

    def getInterpolatedRefRotM(self, sliceId=None):
        if sliceId is None:
            return self._InterpolatedRefRotM
        try:
            return self._InterpolatedRefRotM[sliceId]
        except:
            return None

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Interpolated slice transformation matrix
    def __makeInterpolatedTmat(self, rotM, refP):
        tMat = np.eye(4)
        tMat[0:3, 0:3] = rotM
        tMat[0:3, 3] = refP

        return tMat

    def getInterpolatedTmat(self, sliceId):
        try:
            return self.__makeInterpolatedTmat(
                rotM=self.getInterpolatedRefRotM(sliceId=sliceId),
                refP=self.getInterpolatedRefPnt(sliceId=sliceId)
            )
        except:
            return False

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpSlcTrf
    def setIntSliceInfo(self, ptMV, ptAp, vcNm):
        ptMV = np.array(ptMV)
        ptAp = np.array(ptAp)

        vZ = linAlg.normVector(np.array(vcNm))
        vY = linAlg.normVector(ptAp-ptMV)
        vX = linAlg.calcNormal(vY, vZ)

        self._InterpSlcTrf = linAlg.createTransformationMatrix(
            v1=vX, v2=vY, v3=vZ, cP=ptMV)

    def getIntSliceInfo(self):
        return self._InterpSlcTrf

    def defineInterpSlicePlane(self, refPt, vNm, vP1=None):
        """
        Inputs:
            refPt       [np.array, size (3,)]
                A reference point (think of it as a CS origin)

            vNm         [np.array, size (3,)]
                A vector normal to the plane (equivalent to Z)

            vP1         [np.array, size (3,)]
                A vector defining the rotation axis (equivalent to X)
        Outputs:
            tMat        [np.array, size (4,4)]
        """
        # Let's start by making sure vNm has length 1
        vNm = linAlg.normVector(np.array(vNm))

        # If no point in-plane vector is given, we make it random
        if vP1 is None:
            # Give it a random value
            vP1 = np.random.rand(3)

        # Now we make sure vP1 lies on the plane (i.e. it's normal to vNm)
        _, pV = linAlg.distancePointToPlane(planePt=refPt,
                                            planeNm=vNm,
                                            point=refPt+vP1,
                                            fullOut=True)
        # Make sure this projection has length 1
        vP1 = linAlg.normVector(pV)

        # The third component of
        vP2 = linAlg.calcNormal(vP1, vNm)

        return linAlg.createTransformationMatrix(
            v1=vP2, v2=vP1, v3=vNm, cP=refPt)

    def setIntSlicePlane(self, refPt, vNm, vP1=None):
        """
        Inputs:
            refPt       [np.array, size (3,)]
                A reference point (think of it as a CS origin)

            vNm         [np.array, size (3,)]
                A vector normal to the plane (equivalent to Z)

            vP1         [np.array, size (3,)]
                A vector defining the rotation axis (equivalent to X)
        Outputs:
            None
        """

        # Store the rotation and translation as a transformation matrix
        self._InterpSlcTrf = self.defineInterpSlicePlane(refPt, vNm, vP1)

    def setIntSlicePlane3CV(self, ptMV, ptAp, vcNm):
        # Let's make sure these two are arrays
        ptMV = np.array(ptMV)
        ptAp = np.array(ptAp)

        # Then we define the rotation axis from MV to Apex
        vP1 = linAlg.normVector(ptAp-ptMV)

        self.setIntSliceInfo(refPt=ptMV, vNm=vcNm, vP1=vP1)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpSlcRes
    def setIntSliceResolution(self, resX=None, resY=None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if resX is None or resY is None:
            return 0
        elif resY is None:
            self._InterpSlcRes[0] = resX
        elif resX is None:
            self._InterpSlcRes[1] = resY
        else:
            self._InterpSlcRes = [resX, resY]
        if fVerbose:
            print("         Resolution for interpolation slices set to: ",
                  self._InterpSlcRes)

    def getIntSliceResolution(self):
        return self._InterpSlcRes

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpSlcSpc
    def setIntSliceSpacing(self, spcX=None, spcY=None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if spcX is None or spcY is None:
            return 0
        elif spcY is None:
            self._InterpSlcSpc[0] = spcX
        elif spcX is None:
            self._InterpSlcSpc[1] = spcY
        else:
            self._InterpSlcSpc = [spcX, spcY]
        if fVerbose:
            print("         Spacing for interpolation slices set to: ",
                  self._InterpSlcSpc)

    def getIntSliceSpacing(self):
        return self._InterpSlcSpc

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpSlcRot
    def setInterpSlcRot(self, rot=0, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        # Process the slice rotation angles
        if isinstance(rot, Number):
            rot = np.array([rot])
        elif isinstance(rot, np.ndarray):
            rot = rot.reshape(-1)
        elif isinstance(rot, (list, range)):
            rot = np.array(rot).reshape(-1)
        else:
            raise InputError(
                "Rotation angles input ('rot') not valid. Check function")
        self._InterpSlcRot = rot
        if fVerbose:
            print("     Rotations for interpolated slices assigned to: ",
                  self._InterpSlcRot)

    def getInterpSlcRot(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if fVerbose and self._InterpSlcRot is None:
            print("     Rotations for interpolated slices have not been set.")
        return self._InterpSlcRot


    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpTimStp
    def setInterpTimStp(self, dtStep=1):
        self.interpTimStp = dtStep

    def getInterpTimStp(self):
        try:
            return self.interpTimStp
        except:
            self.setInterpTimStp()
            return self.interpTimStp

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpTimRng
    def setInterpTimRng(self, cDt0=-1, cDt1=None, init=False):
        if not init:
            prevRange = self.getInterpTimRng()
        else:
            prevRange = None

        if isinstance(cDt0, Number):
            # If only a time step is provided, set it as active
            if cDt1 is None:
                self._InterpTimRng = [cDt0]
            # Otherise create a range variable
            else:
                self._InterpTimRng = range(cDt0, cDt1, self.getInterpTimStp())
        elif isinstance(cDt0, (list, np.ndarray)):
            self._InterpTimRng = range(cDt0[0], cDt0[1])
        elif isinstance(cDt0, range):
            self._InterpTimRng = cDt0

        # If -1, get the full time range
        if self._InterpTimRng[0] == -1:
            self._InterpTimRng = range(0, self.getDicomNumberOfSteps(), self.getInterpTimStp())

        try:
            return prevRange == self.getInterpTimRng()
        except:
            return 0

    def getInterpTimRng(self):
        if self._InterpTimRng is None:
            self.setInterpTimRng(init=True)
        return self._InterpTimRng

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # _InterpSlcIds
    def setInterpSlcIds(self, sliceId=None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if not hasattr(self, "_InterpSlcIds"):
            self._InterpSlcIds = []
        if sliceId is not None:
            if not isinstance(sliceId, str):
                sliceId = str(sliceId)
            self._InterpSlcIds.append(sliceId)

    def getInterpSlcIds(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose and self._InterpSlcIds is None:
            print("     Interpolated slices have not been set.")
        return self._InterpSlcIds

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# CLEAN-UP FUNCTIONS
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # Clear all variables related to the DICOM files
    def clearDicomInfoVariables(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print("Clearing variables associated with the DICOM information.")
        # Files info
        self._DicomList = {}
        self._DicomInstaNums = {}
        self._DicomSliceLocs = {}
        # Sorting info
        self._DicomNumDtFound = -1
        self.setDicomNumberOfSteps()
        self._DicomDtNumFiles = {}
        self._DicomDtFileIndi = {}
        # 4D Flow MRI specific variable
        self._Dicom4dFlowContrastSubF = -1
        # Clear dependant variables
        self.clearDicomDataInformation(fVerbose=fVerbose)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Clear the variables containing information from CT data analysis
    def clearDicomDataInformation(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print("Clearing variables associated with the DICOM slices information.")
        self._DicomDtOriginPt = {}
        self._DicomDtRotation = {}
        self._DicomDtVoxSpace = {}
        self._DicomDtMatrixSz = {}
        self._DicomDtResInter = {}
        self._DicomDtResSlope = {}
        self._DicomDtSclSlope = {}
        self._DicomDtDataMatr = {}
        self._DicomDtGencTags = {}
        self._DicomDtGencText = {}
        self.clearDicomActiveVariables(fVerbose=fVerbose)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Clear the active CT data variables
    def clearDicomActiveVariables(self, full=False, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print("Clearing variables associated with the active DICOM series.")
        if full:
            self.clearDicomDtDataMatr(full=full)
        elif not self.__checkMultiframe():
            try:
                self.clearDicomDtDataMatr(
                    dtN=self.DicomActiveDt
                )
            except:
                pass
        self.DicomActiveDt = -1
        self.DicomActiveDimension = -1
        self.DicomActiveOriginPt = np.zeros([1, 3])
        self.DicomActiveRotation = np.eye(3)
        self.DicomActiveVxSpacin = np.zeros([1, 3])
        self.DicomActiveMatrSize = np.zeros([1, 3])
        self.DicomActive3dMatrix = np.zeros(0)
        self.DicomActiveMatAcDim = 0
        self.DicomActiveRescIntp = 0
        self.DicomActiveRescSlop = 0
        self.DicomActiveScalSlop = 0
        self.DownsamplingIndVecX = np.zeros(0)
        self.DownsamplingIndVecY = np.zeros(0)
        self.DownsamplingIndVecZ = np.zeros(0)
        self.DicomActiveStoreDicom = {}
        for ii in range(self.getDicomNumberOfDimensions()):
            self.DicomActiveStoreDicom[ii] = {}

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Clear the reference information for data interpolation
    def clearInterpSlcVariables(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print("     Clearing up variables associated with interpolation slices.")

        self._InterpTimRng = None
        self._InterpSlcTrf = None
        self.setIntSliceResolution(resX=1024, resY=1024, fVerbose=fVerbose)
        self.setIntSliceSpacing(spcX=0.25, spcY=0.25, fVerbose=fVerbose)
        self.setInterpSlcRot(fVerbose=fVerbose)
        self.setInterpSlcIds(fVerbose=fVerbose)
        self.clearInterpolatedData(fVerbose=fVerbose)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Clear any interpolated data
    def clearInterpolatedData(self, full=True, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print("     Clearing interpolated slice data.")
        self._InterpolatedData = {}
        if full:
            self._InterpolatedRefPnts = {}
            self._InterpolatedRefRotM = {}
        self.clearInterpolationTempVars(fVerbose=fVerbose)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def clearInterpolationTempVars(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if fVerbose:
            print("     Clearing interpolation matrix data.")

        self.InterpDataMatrix = None
        self.InterpDataTMatOrg = None
        self.InterpDataTMatInv = None
        self.InterpDataMatProp = None


    def clearForSaving(self, fVerbose=None):
        self.clearDicomActiveVariables(fVerbose=fVerbose)
        self.clearDicomDtDataMatr(full=True)
        self.clearInterpolationTempVars(fVerbose=fVerbose)

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# REPORTING FUNCTIONS
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # Print active CT information
    def printDicomDataInformation(self, cDt=None, cDi=None):
        if cDt is None:
            cDt = self.getDicomActiveTimeStep(fVerbose=False)
        if cDi is None:
            cDi = self.getDicomActiveDimension(fVerbose=False)
        print("+ + Retrieving DICOM information:")
        print("    DICOM dt: %d" % cDt)
        if self.getDicomTimes() is not None:
            print("    DICOM t: %f [s]" % self.getDicomTime(cDt))
        print("    DICOM Origin coordinates:", self.getDicomDtOriginPt(cDi, cDt))
        xMax = self.getDicomDtOriginPt(cDi, cDt)[0] + (
            self.getDicomDtMatrixSz(cDi, cDt)[0]-1)*self.getDicomDtVoxSpace(cDi, cDt)[0]
        yMax = self.getDicomDtOriginPt(cDi, cDt)[1] + (
            self.getDicomDtMatrixSz(cDi, cDt)[1]-1)*self.getDicomDtVoxSpace(cDi, cDt)[1]
        zMax = self.getDicomDtOriginPt(cDi, cDt)[2] + (
            self.getDicomDtMatrixSz(cDi, cDt)[2]-1)*self.getDicomDtVoxSpace(cDi, cDt)[2]
        print("    DICOM End point coordinates:", np.array([xMax, yMax, zMax]))
        print("    DICOM voxel spacing coordinates:",
              self.getDicomDtVoxSpace(cDi, cDt))
        print("    DICOM matrix dimensions:", self.getDicomDtMatrixSz(cDi, cDt))
        print("    DICOM slope rescaling:", self.getDicomDtResSlope(cDi, cDt))

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# AUXILIARY FUNCTIONS
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    #
    def createAnonymisationVariables(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        self.setPatientId(randomId=True, fVerbose=fVerbose)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def dtRange(self, allTimeSteps=True):
        if allTimeSteps:
            return range(self.getDicomNumberOfSteps())
        else:
            return [self.getDicomActiveTimeStep(fVerbose=False)]

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def dimRange(self, allDims=True):
        if allDims:
            return range(self.getDicomNumberOfDimensions())
        else:
            return [self.getDicomActiveDimension(fVerbose=False)]

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def createOutputFolders(self,
                            createSubFolder: str = None,
                            createAllDicom: bool = None,
                            createMhd: bool = None,
                            fVerbose: bool = None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if createAllDicom is None:
            createAllDicom = self._ExportToSingleFolder
        if createMhd is None:
            createMhd = self._ExportToMhd
        # Create the OUT folder
        os.makedirs(self.getPathOut(), exist_ok=True)
        # Create other folders if needed
        if createAllDicom:
            os.makedirs(self._PathOutSingle, exist_ok=True)
        if createMhd:
            os.makedirs(self._PathOutMhd, exist_ok=True)
        if createMhd:
            os.makedirs(self._PathOutVtk, exist_ok=True)
        if createSubFolder is not None:
            pathToFolder = os.path.join(self.getPathOut(), createSubFolder)
            os.makedirs(pathToFolder, exist_ok=True)

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# COORDINATE TRANSFORMATION FUNCTIONS
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # Transform from interpolated slice coordinates to global
    def slicePointsToGlobal(self, points, tMat=None, sliceId=0, dX=None, dY=None):
        """
        Inputs:
            points [Nx2] numpy array
                The input image coordinates in pixels
            sliceId (defalt value = 0)
                The rotation angle for the selected slice

        Outputs:
            transformedPoints [Nx3] numpy array
                The corrected coordinates in the same units as used for the
                image data.
        """
        # Retrieve the in-plane spacing
        if dX is None:
            dX = self.getIntSliceSpacing()[0]
        if dY is None:
            dY = self.getIntSliceSpacing()[1]
        # Retrieve the transformation to global coordinates
        if tMat is None:
            tMat = self.getInterpolatedTmat(sliceId=sliceId)
        # Convert inputs from pixels to dimensions
        xx = points[:, 0]*dX
        yy = points[:, 1]*dY
        zz = np.zeros_like(yy)
        # Transform
        return linAlg.applyTransformation(xx=xx, yy=yy, zz=zz, tMatrix=tMat, merOut=True)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Transform from global coordinates to interpolated slice
    def globalPointsToSlice(self, points, tMat=None, sliceId=0, dX=None, dY=None):
        # Retrieve the in-plane spacing
        if dX is None:
            dX = self.getIntSliceSpacing()[0]
        if dY is None:
            dY = self.getIntSliceSpacing()[1]
        # Retrieve the transformation to global coordinates
        if tMat is None:
            tMat = self.getInterpolatedTmat(sliceId=sliceId)

        tMat = np.linalg.inv(tMat)

        # Transform
        locCoord = linAlg.applyTransformation(
            xx=points[:, 0], yy=points[:, 1], zz=points[:, 2],
            tMatrix=tMat, merOut=True
        )
        # Convert from dimensions to pixels
        locCoord[:, 0] /= dX
        locCoord[:, 1] /= dY

        return locCoord[:, 0:2]

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# MAIN FUNCTIONS - IMAGE READING
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # Extract basic info from DICOM files
    def extractDicomInfo(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if self.getDicomNumberOfDimensions() > 1 and self.getDicomDataType() == "4DFLOWMRI":
            for ii in range(self.getDicomNumberOfDimensions()):
                # The fourth dimension would be the contrast, which is imbedded
                # in a velocity set
                if ii > 2:
                    continue
                # (ADLM) TODO: I'm not sure if the contrast is ever put
                # in a separate folder
                componentPath = os.path.join(
                    self.getPathDicom(), "4DFLOW_" + chr(88+ii))
                if not os.path.exists(componentPath):
                    MrDataError(
                        "   4D Flow MRI folder %s does not exist." % componentPath)
                dicomList, dicomInstNums, dicomSliceLocs, InstaNumsNorm, SliceLocsNorm = findDicomInfoFromFolder(
                    dicomPath=componentPath, MrData=True, fVerbose=fVerbose
                )

                self.setDicomList(ii, dicomList)
                self.setDicomInstanceNumbers(ii, dicomInstNums)
                self.setDicomSliceLocations(ii, dicomSliceLocs)

                if len(InstaNumsNorm) > 0:
                    self.setDicomList(3, self.getDicomList(ii))
                    self.setDicomInstanceNumbers(3, InstaNumsNorm)
                    self.setDicomSliceLocations(3, SliceLocsNorm)
                    self._Dicom4dFlowContrastSubF = 88+ii
            if len(self._DicomList[3]) > 0 and self.getDicom4dMrWithContrast():
                self.setDicomNumberOfDimensions(
                    DicomNumberOfDimensions=4, fVerbose=fVerbose)
        elif self.getDicomNumberOfDimensions() > 1 and self.getDicomDataType() == "4DFLOWMRI_multiframe":
            # (ADLM) TODO: This should be
            """
            MISSING
            """
            pass
        elif self.getDicomDataType() == "MRI_multiframe":
            # (ADLM) TODO: Make it capable of reading multiframe DICOM.
            """
            MISSING
            """
            self.setDicomList(0, None)
            self.setDicomInstanceNumbers(0, None)
            self.setDicomSliceLocations(0, None)
        else:   # CT
            dicomList, dicomInstNums, dicomSliceLocs = findDicomInfoFromFolder(
                dicomPath=self.getPathDicom(), fVerbose=fVerbose
            )

            self.setDicomList(0, dicomList)
            self.setDicomInstanceNumbers(0, dicomInstNums)
            self.setDicomSliceLocations(0, dicomSliceLocs)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def sortDicomTimeSteps(self, fVerbose=None):
        # THIS ONLY WORKS FOR CT. NEEDS TO BE FIXED!!!!!
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        if len(self._DicomList) == 0:
            self.extractDicomInfo(fVerbose=fVerbose)
        # Reset information on DICOM information
        self.clearDicomDataInformation()
        # Get the sorting information
        if self.getDicomNumberOfDimensions() > 1 and self.getDicomDataType() == "4DFLOWMRI":
            numDtFound = np.empty(self.getDicomNumberOfDimensions())
            for ii in range(self.getDicomNumberOfDimensions()):
                dicomDtNumFiles, dicomDtFileIndi, numDtFound[ii] = findMrTimeSteps(
                    InstaNums=self.getDicomInstanceNumbers(dmN=ii),
                    SliceLocs=self.getDicomSliceLocations(dmN=ii),
                    fVerbose=fVerbose
                )
                self.setDicomDtNumFiles(ii, dicomDtNumFiles)
                self.setDicomDtFileIndi(ii, dicomDtFileIndi)
            # Check that the number of time steps is consistent
            if np.all(numDtFound == numDtFound[0]):
                self.setDicomNumDtFound(numDtFound[0])
            else:
                raise MrDataError("Number of time steps not consistent in data.")
        elif self.getDicomNumberOfDimensions() > 1 and self.getDicomDataType() == "4DFLOWMRI_multiframe":
            # (ADLM) TODO: For multiframe everything should be done in one step.
            """
            MISSING
            """
            pass
        elif self.getDicomDataType() == "MRI":
            dicomDtNumFiles, dicomDtFileIndi, numDtFound = findMrTimeSteps(
                DicomInstaNums=self.getDicomInstanceNumbers(dmN=0),
                DicomSliceLocs=self.getDicomSliceLocations(dmN=0),
                fVerbose=fVerbose
            )
            self.setDicomDtNumFiles(0, dicomDtNumFiles)
            self.setDicomDtFileIndi(0, dicomDtFileIndi)
            self.setDicomNumDtFound(numDtFound)
        elif self.getDicomDataType() == "MRI_multiframe":
            # (ADLM) TODO: For multiframe everything should be done in one step.
            """
            MISSING
            """
            self.setDicomProperties_Multiframe(cDi=0, fVerbose=fVerbose)
        elif self.getDicomDataType() == "CT":
            dicomDtNumFiles, dicomDtFileIndi, numDtFound = findCtTimeSteps(
                DicomInstaNums=self.getDicomInstanceNumbers(dmN=0),
                DicomSliceLocs=self.getDicomSliceLocations(dmN=0),
                fVerbose=fVerbose
            )
            self.setDicomDtNumFiles(0, dicomDtNumFiles)
            self.setDicomDtFileIndi(0, dicomDtFileIndi)
            self.setDicomNumDtFound(numDtFound)
        self.setDicomNumberOfSteps(self.getDicomNumDtFound())

        # Stop here if multiframe
        if self.getDicomDataType() in ("4DFLOWMRI_multiframe", "MRI_multiframe"):
            return 0

        # Check the number of files per time step
        # (ADLM) TODO: Check this
        for ii in self._DicomInstaNums:
            if self._DicomInstaNums[ii] is None:
                continue
            validDicom = len(self._DicomInstaNums[ii])
            if fVerbose:
                print("Checking sorted time steps at Dimension # ", ii)
                print("     Number of files per time step: %f (should be an integer)." %
                      (validDicom/(self.getDicomNumDtFound())))

            notOkFols = np.fromiter(self._DicomDtNumFiles[ii].values(), dtype=int) != (validDicom/(self.getDicomNumDtFound()))

            if notOkFols.sum() > 0:
                for jj in range(self.getDicomNumDtFound()):
                    if notOkFols[jj]:
                        print("   [ERROR]: dt = %d has the incorrect number of files (%d files)." %
                            (jj, self._DicomDtNumFiles[ii][jj]))
                raise DataError("Incorrect number of files per time step found.")
            elif fVerbose:
                print("     All folders have the correct number of files!")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Sort files to folders
    def sortDicomInFolders(self, fVerbose=None):
        """
        I don't know if this works. Needs checking.

        The function `copySortedDataToFolders` has not been tested.
        """
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        for cDi in range(self.getDicomNumberOfDimensions()):
            if self.getDicomList(dmN=cDi) is None:
                continue
            if self.getDicomDataType() == "CT":
                dicomPath = self.getPathDicom()
                outputPath = os.path.join(self.getPathOut(), "sortedDicom")
            else:
                dicomPath = os.path.join(self.getPathDicom(), "4DFLOW_" + chr(88+cDi))
                outputPath = os.path.join(self.getPathOut(), "sortedDicom_" + chr(88+cDi))
            copySortedDataToFolders(DicomList=self.getDicomList(dmN=cDi),
                                    DtNumFiles=self.getDicomDtNumFiles(dmN=cDi),
                                    DtFileIndi=self.getDicomDtFileIndi(dmN=cDi),
                                    dtN=self._DicomNumDtFound,
                                    dicomPath=dicomPath,
                                    outputPath=outputPath,
                                    fVerbose=fVerbose)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Get the data from DICOM slices and assemble them to a matrix
    # (ADLM) : This is only for single frame data
    def __DicomDataToMatrix(self, cDt=None, cDi=None, rescaleDicomData=True,
                            fourDFlowWithContrast=False, fVerbose=None):
        """
        """
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if len(self._DicomDtNumFiles) == 0:
            self.sortDicomTimeSteps(fVerbose=fVerbose)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # If a time step is provided, set it as active
        if cDt is not None:
            self.setDicomActiveTimeStep(cDt, fVerbose=False)
        else:
            cDt = self.getDicomActiveTimeStep(fVerbose=False)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # If a dimension index is provided, set it as active
        if cDi is not None:
            self.setDicomActiveDimension(dim=cDi, fVerbose=False)
        else:
            cDi = self.getDicomActiveDimension(fVerbose=False)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Define array with interp. slices, accounting for downsampling
        self.DownsamplingIndVecZ = np.arange(
            0, self.getDicomDtNumFiles(dmN=cDi)[cDt], self.getDicomDownsamplingFactorZZ())

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Adjust DICOM files path
        if self.getDicomNumberOfDimensions()>1 and self.getDicomDataType()=="4DFLOWMRI":
            if cDi == 3:
                chNumber = self._Dicom4dFlowContrastSubF
            else:
                chNumber = 88+cDi
            dicomReadPath = os.path.join(self.getPathDicom(),"4DFLOW_" + chr(chNumber))
        else:
            dicomReadPath = self.getPathDicom()

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Get the slices
        if fVerbose:
            sliceRange = tqdm(range(self.DownsamplingIndVecZ.size))
        else:
            sliceRange = range(self.DownsamplingIndVecZ.size)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Iterate through slices
        curPropNeeded = False
        for zI in sliceRange:
            # Get correct index considering downsampling in Z
            sI = self.DownsamplingIndVecZ[zI]

            # Get the file index for the file list in the CT folder
            fileIndex = self.getDicomDtFileIndi(dmN=cDi)[cDt][sI]

            # Read the file
            sourcePath = os.path.join(dicomReadPath, self.getDicomList(dmN=cDi)[fileIndex])
            df = pd.dcmread(sourcePath)

            # Extract multiple properties from DICOM tags
            if zI == 0:
                self.setDicomProperties_frmSlice(df0=df)
                # if cDi == 0:
                # Assign active CT variables
                self.setDicomActiveVariables(fVerbose=False)
                curPropNeeded = True

            # Calculate the distance between slices -> precise thickness
            # (this is done when the second slice is read)
            if curPropNeeded and zI > 0:
                # Retrieve the first DICOM object
                df0 = self.DicomActiveStoreDicom[cDi][0]
                # Find the distance between slices
                dVz = (np.array(df.ImagePositionPatient)[2] - \
                        np.array(df0.ImagePositionPatient)[2])
                self.setDicomProperties_frmSlice(df0=df0, dVz=dVz)
                # if cDi == 0:
                # Assign active CT variables
                self.setDicomActiveVariables(resetDicomObj=False, fVerbose=False)
                curPropNeeded = False

            # Store DICOM data for later use
            self.DicomActiveStoreDicom[cDi][sI] = df

            # Get image array, with downsampling
            image2d = df.pixel_array[self.DownsamplingIndVecY][:,self.DownsamplingIndVecX]

            # Initialise data matrix
            if zI == 0 and cDi==0:
                dataMatrix = np.zeros(
                    shape=[self.DicomActiveMatrSize[2],
                            self.DicomActiveMatrSize[1],
                            self.DicomActiveMatrSize[0]]
                ).astype(image2d.dtype)

            # Store the DICOM image data in 3D matrix
            dataMatrix[zI, :, :] = image2d

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # # Rescale matrix
        # if rescaleDicomData:
        #     self.rescaleDicomData(dataMatrix=dataMatrix, fVerbose=fVerbose)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Store matrix
        self.setDicomDtDataMatr(dmN=cDi, dtN=cDt, dataMatrix=dataMatrix)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def rescaleDicomData(self, dataMatrix=None, cDt=None, cDi=None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()

        if dataMatrix is None:
            if cDt is None:
                cDt = self.getDicomActiveTimeStep(fVerbose=False)
            if cDi is None:
                cDi = self.getDicomActiveDimension(fVerbose=False)
            if fVerbose:
                print("Rescaling data in DICOM matrix for dimension %d." % cDi)
            dataMatrix = self.getDicomActive3dMatrix(cDt=cDt, cDi=cDi)

        # Make it more economic by making it 32 bits
        outpMatrix = np.zeros_like(dataMatrix).astype(np.float32)
        outpMatrix += dataMatrix
        outpMatrix *= self.getDicomActiveRescSlop()
        outpMatrix += self.getDicomActiveRescIntp()
        if self.getDicomActiveScalSlop() is not None:
            outpMatrix *= 1/(self.getDicomActiveRescSlop()+self.getDicomActiveScalSlop())

        return outpMatrix

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # These were the drafts of a function to calculate gradients of CT data to
    # try to better visualise cardiac structures, such as valves
    def processedCtGradients(self,sigmaGaussian=3.875):
        return 0
        from scipy.ndimage import gaussian_filter as gf
        smoothF = [3.875]
        # Gradients in y,x,z directions
        gradientData = np.gradient(self.DicomActiveVxSpacin)
        outputDataSm = np.zeros(shape=[self.DicomActiveVxSpacin.shape[0],
                                       self.DicomActiveVxSpacin.shape[1],
                                       self.DicomActiveVxSpacin.shape[2],3])
        outputDataSm[:,:,:,0] = gf((1/self.DicomActiveVxSpacin[1])*gradientData[0],sigma=smoothF)
        outputDataSm[:,:,:,1] = gf((1/self.DicomActiveVxSpacin[0])*gradientData[1],sigma=smoothF)
        outputDataSm[:,:,:,2] = gf((1/self.DicomActiveVxSpacin[2])*gradientData[2],sigma=smoothF)
        return np.linalg.norm(outputDataSm,axis=3)

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# AUXILIARY FUNCTIONS - IMAGE CONVERSION
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    def __convertDicomToOther(self, outFormat:str,
                            cDt=None, cDi=None,
                            processGradients=False,
                            allTimeSteps=False,
                            fileNaming="DicomData",
                            createLink=False,
                            rescaleDicomData=True,
                            fVerbose=None):
        """
        """
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Is data multi dimensional?
        multDim = self.getDicomNumberOfDimensions() > 1
        # If a dimension index is provided, set it as active
        if cDi is not None:
            self.setDicomActiveDimension(dim=cDi, fVerbose=False)
            # Even if the data is 4D, set the multDim variable to zero
            multDim = False
        else:
            # This is just to avoid breaking the dimRange function
            self.setDicomActiveDimension(dim=0, fVerbose=False)

        # A dimension index variable
        dimensionRange = self.dimRange(allDims=multDim)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # If a time step is provided, set it as active
        if cDt is not None and not allTimeSteps:
            self.setDicomActiveTimeStep(cDt, fVerbose=False)
        elif allTimeSteps and multDim:
            raise InputError("4D matrices cannot be exported to a .mhd file with all time steps.")
        else:
            pass

        # A time step range variable
        timeStepRange = self.dtRange(allTimeSteps=allTimeSteps)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # The combinations between dimensions and times
        dimRgMat, timRgMat = np.meshgrid(dimensionRange, timeStepRange)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if fVerbose:
            print("DICOM data will be converted to .mhd file.")
            if allTimeSteps:
                print("     For ALL time steps")
            else:
                print("     For dt = %d" % self.DicomActiveDt)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Get the necessary data!
        NpArrDc = None
        for cDi, cDt in zip(dimRgMat.flatten(), timRgMat.flatten()):
            # Get the 3D matrix with data
            activeDataMatrix = self.getDicomActive3dMatrix(
                cDt=cDt, cDi=cDi, rescaleDicomData=rescaleDicomData
            )

            if processGradients:
                # (ADLM) TODO: This currently does not do anything.
                # Verify. Delete?
                activeDataMatrix = self.processedCtGradients()

            # This is a 4D matrix with 3D + time
            if allTimeSteps:
                if NpArrDc is None:
                    NpArrDc = np.zeros(
                        shape=np.append(activeDataMatrix.shape,
                                        [self.getDicomNumberOfSteps()])).astype(np.int16)
                NpArrDc[:, :, :, cDt] = self.DicomActive3dMatrix
            # This is a purely 4D matrix
            elif multDim:
                if NpArrDc is None:
                    NpArrDc = np.zeros(
                        shape=np.append(activeDataMatrix.shape,
                                        [self.getDicomNumberOfDimensions()])).astype(np.int16)
                NpArrDc[:, :, :, cDi] = activeDataMatrix
            # This is a 3D matrix
            else:
                NpArrDc = activeDataMatrix

            # Clear stuff (always)
            self.clearDicomActiveVariables(fVerbose=fVerbose)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Recover the time step's general information
        self.setDicomActiveTimeStep(cDt=cDt, fVerbose=False)
        self.setDicomActiveDimension(dim=0, fVerbose=False)
        self.setDicomActiveVariables(fVerbose=False)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Update the file name variable
        fileNaming += "_dsXY%d_dsZ%d" % (self.getDicomDownsamplingFactorXY(),
                                         self.getDicomDownsamplingFactorZZ())
        if processGradients:
            fileNaming += "_GRAD"
        if allTimeSteps:
            fileNaming += "_AllTimes"
        else:
            fileNaming += "_dt%03d" % (self.DicomActiveDt)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Make sure required folders exist
        self.createOutputFolders(createMhd=True)
        # Define if exported data is multidimentionsional
        # (this is true if allTimeSteps is True or DICOM data is multidimentionsional )
        if multDim or allTimeSteps:
            isVector = True
        else:
            isVector = False
        # Export!
        dataTransform = np.empty(6)
        dataTransform[0:3] = self.DicomActiveRotation[0:3, 0]
        dataTransform[3:6] = self.DicomActiveRotation[0:3, 1]
        # dataTransform = None
        if outFormat in ("mhd", "nii.gz"):
            pOut = self._PathOutMhd
            convertDicomDataToFile(dataMatrix=NpArrDc,
                            isVector=isVector,
                            dataOrigin=self.DicomActiveOriginPt,
                            dataSpacing=self.DicomActiveVxSpacin,
                            dataTransform=dataTransform,
                            folderPath=pOut,
                            fileName=fileNaming,
                            fileType=outFormat,
                            fVerbose=fVerbose)
        elif outFormat in ("vtk", "vtu"):
            pOut = self._PathOutVtk
            makeVtk3Dvolume(volumeData=NpArrDc, #[:,0,0].reshape(-1,1,1),
                            dataOrigin=self.DicomActiveOriginPt,
                            dataSpacing=self.DicomActiveVxSpacin,
                            dataTransform=dataTransform,
                            folderPath=pOut,
                            fileName=fileNaming,
                            extension=outFormat,
                            fVerbose=fVerbose)

        if not allTimeSteps and createLink and cDt in self.getInterpTimRng():
            filePath = os.path.join(pOut, fileNaming)

            lnkDir = pOut + "_lnk"
            linkPath = os.path.join(lnkDir, fileNaming)

            try:
                relative_symlink(target=filePath + "." + outFormat,
                                destination=linkPath + "." + outFormat)
                if outFormat == "mhd":
                    relative_symlink(target=filePath + ".zraw",
                                    destination=linkPath + ".zraw")
            except:
                copyfile(src=filePath + "." + outFormat, dst=linkPath + "." + outFormat)
                if outFormat == "mhd":
                    copyfile(src=filePath + ".zraw", dst=linkPath + ".zraw")


# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# MAIN FUNCTIONS - IMAGE CONVERSION
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # Convert the DICOM data to .mhd
    def convertDicomDtToMhd(self,
                            cDt=None, cDi=None,
                            processGradients=False,
                            allTimeSteps=False,
                            fileNaming="DicomData",
                            rescaleDicomData=True,
                            fVerbose=None):
        """
        """
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        self.__convertDicomToOther(
            outFormat="mhd", cDt=cDt, cDi=cDi,
            processGradients=processGradients, allTimeSteps=allTimeSteps,
            fileNaming=fileNaming, rescaleDicomData=rescaleDicomData,
            fVerbose=fVerbose
        )

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Convert the DICOM data to .vtk
    def convertDicomDtToVtk(self,
                            cDt=None, cDi=None,
                            processGradients=False,
                            allTimeSteps=False,
                            fileNaming="DicomData",
                            rescaleDicomData=True, outFormat="vtk",
                            fVerbose=None):
        """
        """
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        self.__convertDicomToOther(
            outFormat=outFormat, cDt=cDt, cDi=cDi,
            processGradients=processGradients, allTimeSteps=allTimeSteps,
            fileNaming=fileNaming, rescaleDicomData=rescaleDicomData,
            fVerbose=fVerbose
        )

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Convert all time frames in the DICOM data to .mhd
    def convertAllDicomToFiles(self, exportTags=True, fFormat="mhd", fVerbose=None):
        self.createOutputFolders()
        if len(self._DicomDtNumFiles) == 0:
            self.sortDicomTimeSteps(fVerbose=fVerbose)

        # Variables for creating links
        lnkDir = self._PathOutMhd + "_lnk"
        if os.path.exists(lnkDir):
            rmtree(lnkDir)
        os.makedirs(lnkDir, exist_ok=True)

        # For each time step in the CT data
        for cDt in self.dtRange():
            self.__convertDicomToOther(outFormat=fFormat, cDt=cDt, createLink=True)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Convert all time frames in the DICOM data to .vtk
    def convertAllDicomToVtk(self, outFormat="vtk", fVerbose=None):
        self.createOutputFolders()
        if len(self._DicomDtNumFiles) == 0:
            self.sortDicomTimeSteps(fVerbose=fVerbose)

        # Variables for creating links
        lnkDir = self._PathOutVtk + "_lnk"
        if os.path.exists(lnkDir):
            rmtree(lnkDir)
        os.makedirs(lnkDir, exist_ok=True)

        # For each time step in the CT data
        for cDt in self.dtRange():
            self.__convertDicomToOther(outFormat=outFormat, cDt=cDt, createLink=True)


    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    def exportDicomTags(self):
        tagsFilePath = os.path.join(self.getPathOut(), "dicomTags.txt")
        try:
            with open(tagsFilePath, "wb") as outText:
                outText.write(self._DicomDtGencText[0])
        except Exception as e:
            print(e)
            print(self._DicomDtGencText[0])


# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# AUXILIARY FUNCTIONS - IMAGE INTERPOLATION
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    #
    def _interpCheckRange(self, rangeStr:list):
        for sliceId in rangeStr:
            if not self.checkInterpolatedData(sliceId):
                return False

        return True

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def _interpAssembleMatrix(self, rescaleDicomData=False, fVerbose=None):
        # Make sure DICOM data folder has been checked before
        if len(self._DicomDtNumFiles) == 0:
            self.sortDicomTimeSteps(fVerbose=fVerbose)
        # Get the interpolation times
        timeRange = self.getInterpTimRng()
        # Get the range of data extra dimensions
        dimRange = self.dimRange(allDims=True)
        # The combinations between dimensions and times
        dimRgMat, timRgMat = np.meshgrid(dimRange, timeRange)
        # Initialise the BIG data matrix
        dicomData = None
        # Clear any active DICOM variables (PRE)
        self.clearDicomActiveVariables(fVerbose=fVerbose)
        # Retrieve the data matrices per time step
        matrixProp = None
        for dtI, (cDt, cDi) in enumerate(zip(timRgMat.flatten(), dimRgMat.flatten())):
            # Get the 3D matrix with data
            activeDataMatrix = self.getDicomActive3dMatrix(
                cDt=cDt, cDi=cDi, rescaleDicomData=rescaleDicomData
            )

            if fVerbose and dtI==0:
                self.printDicomDataInformation()

            # Assign it to dicomData
            if dicomData is None:
                # The matrix dimension (num of times added)
                bigMatDim = list(activeDataMatrix.shape) + [len(timeRange)] + [len(dimRange)]
                dicomData = np.zeros(shape=bigMatDim).astype(activeDataMatrix.dtype)

            dicomData[:, :, :, dtI, cDi] = activeDataMatrix

            # Calculate useful values (since ActiveDicom variables will be wiped)
            if matrixProp is None:
                matrixProp = {}
                matrixProp["nVoxX"] = self.DicomActiveMatrSize[0]
                matrixProp["nVoxY"] = self.DicomActiveMatrSize[1]
                matrixProp["nVoxZ"] = self.DicomActiveMatrSize[2]
                matrixProp["voxDx"] = self.DicomActiveVxSpacin[0]
                matrixProp["voxDy"] = self.DicomActiveVxSpacin[1]
                matrixProp["voxDz"] = self.DicomActiveVxSpacin[2]
                matrixProp["invDx"] = 1/self.DicomActiveVxSpacin[0]
                matrixProp["invDy"] = 1/self.DicomActiveVxSpacin[1]
                matrixProp["invDz"] = 1/self.DicomActiveVxSpacin[2]

                # Transformation from local data coordinates to global
                tMatData = np.eye(4)
                tMatData[0:3, 0:3] = self.DicomActiveRotation
                tMatData[0:3, 3] = self.DicomActiveOriginPt

            # Clear any active DICOM variables
            self.clearDicomActiveVariables(fVerbose=fVerbose)

        # Transformation from global to local data coordinates
        tMatDinv = np.linalg.inv(tMatData)

        self.InterpDataMatrix = dicomData
        self.InterpDataTMatOrg = tMatData
        self.InterpDataTMatInv = tMatDinv
        self.InterpDataMatProp = matrixProp

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def _interpPrintInfo(self):
        resX, resY = self.getIntSliceResolution()
        spcX, spcY = self.getIntSliceSpacing()

        print("     Slice resolution: ", (resX, resY))
        print("     Slice pixel sizes: ", (spcX, spcY))
        print("     Slice dimensions: ", (resX*spcX, resY*spcY), " [mm x mm]")

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def _interpSlicesCoords(self, resX=None, resY=None, spcX=None, spcY=None):
        # Slice properties
        if resX is None:
            resX = self.getIntSliceResolution()[0]
        if resY is None:
            resY = self.getIntSliceResolution()[1]
        if spcX is None:
            spcX = self.getIntSliceSpacing()[0]
        if spcY is None:
            spcY = self.getIntSliceSpacing()[1]

        # Coordinate vectors
        sliceX0 = (np.arange(resX) - round(resX/2))*spcX
        sliceY0 = (np.arange(resY) - round(resY/2))*spcY

        # Coordinate matrices
        sliceX0, sliceY0 = np.meshgrid(sliceX0, sliceY0)

        return sliceX0, sliceY0

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def _interpSlice(self, tMatSlice):
        # SLICE VARIABLES
        # Slice properties
        resX, resY = self.getIntSliceResolution()
        # Coordinate vectors
        sliceX0, sliceY0 = self._interpSlicesCoords(resX=resX, resY=resY)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # ASSEMBLE IMAGE MATRIX (if necessary)
        if self.InterpDataMatrix is None:
            self._interpAssembleMatrix(rescaleDicomData=True)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Data matrix properties
        nVoxX = self.InterpDataMatProp["nVoxX"]
        nVoxY = self.InterpDataMatProp["nVoxY"]
        nVoxZ = self.InterpDataMatProp["nVoxZ"]
        voxDx = self.InterpDataMatProp["voxDx"]
        voxDy = self.InterpDataMatProp["voxDy"]
        voxDz = self.InterpDataMatProp["voxDz"]
        invDx = self.InterpDataMatProp["invDx"]
        invDy = self.InterpDataMatProp["invDy"]
        invDz = self.InterpDataMatProp["invDz"]

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Transformation matrix to local coordinates OF DATA
        tMatToDat = np.matmul(self.InterpDataTMatInv, tMatSlice)
        # Slice coordinates in data local coordinates
        sliceX, sliceY, sliceZ = linAlg.applyTransformation(xx=sliceX0,
                                                            yy=sliceY0,
                                                            tMatrix=tMatToDat,
                                                            sepOut=True)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Initialise a few variables
        ptCrd = np.empty(3)
        intDat = np.zeros(
            shape=(8, len(self.getInterpTimRng()), self.getDicomNumberOfDimensions())
            ).astype(self.InterpDataMatrix.dtype)
        sliceData = np.zeros(
            shape=(len(self.getInterpTimRng()), resY, resX, self.getDicomNumberOfDimensions())
            ).astype(self.InterpDataMatrix.dtype)
        # This is a value used for empty coordinates
        try:
            invalidValue = np.finfo(sliceData.dtype).min
        except:
            invalidValue = np.iinfo(sliceData.dtype).min
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Iterate through pixels -> yeah, sad :(
        for yI in range(resY):
            for xI in range(resX):
                # Curr point
                ptCrd[0] = sliceX[yI, xI]
                ptCrd[1] = sliceY[yI, xI]
                ptCrd[2] = sliceZ[yI, xI]
                # Indices on data matrix (for first edge)
                indX0 = int(np.floor(ptCrd[0]*invDx))
                indY0 = int(np.floor(ptCrd[1]*invDy))
                indZ0 = int(np.floor(ptCrd[2]*invDz))
                # For now, only points INSIDE data matrix will be
                # assigned values
                withinBounds = (indX0 >= 0 and indX0 < (nVoxX-1) and
                                indY0 >= 0 and indY0 < (nVoxY-1) and
                                indZ0 >= 0 and indZ0 < (nVoxZ-1))
                if withinBounds:
                    l1 = invDx*(ptCrd[0] - indX0*voxDx)
                    l2 = invDy*(ptCrd[1] - indY0*voxDy)
                    l3 = invDz*(ptCrd[2] - indZ0*voxDz)

                    intDat = self.InterpDataMatrix[
                        indZ0:(indZ0+2), indY0:(indY0+2), indX0:(indX0+2)
                    ].reshape([8]+list(self.InterpDataMatrix.shape[3:]))

                    sliceData[:, yI, xI, :] = linAlg.triLinInterp3d(
                        vls=intDat, lF=(l1, l2, l3))
                else:
                    sliceData[:, yI, xI, :] = invalidValue

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # The reference point is the first slice point in global coordinates
        sliceRefP = linAlg.applyTransformation(xx=sliceX0[0, 0],
                                                yy=sliceY0[0, 0],
                                                tMatrix=tMatSlice,
                                                sepOut=True)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        return sliceData, sliceRefP

# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
# MAIN FUNCTIONS - IMAGE INTERPOLATION
# * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * #
    # Calculate the interpolation of image data to a given slice
    def interpolateDataToSlice(self, slicePt, sliceNm, sliceVec=None, cDt=-1,
                               resX=None, resY=None, spcX=None, spcY=None,
                               clearTempData=False, fVerbose=None):
        """
        Inputs:
            clearTempData   [bool]
            fVerbose        [bool]
        """
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # If the interpolation range has changed, clear variables
        if self.setInterpTimRng(cDt):
            self.clearInterpolationTempVars(fVerbose=fVerbose)
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if resX is not None or resY is not None:
            prevRes = self.getIntSliceResolution()
            self.setIntSliceResolution(resX, resY)
        else:
            prevRes = None
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if spcX is not None or spcY is not None:
            prevSpc = self.getIntSliceSpacing()
            self.setIntSliceSpacing(spcX, spcY)
        else:
            prevSpc = None
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        tMatSlice = self.defineInterpSlicePlane(refPt=slicePt,
                                                vNm=sliceNm,
                                                vP1=sliceVec)
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Perform the interpolation to the slice coordinates
        iData, iRefP = self._interpSlice(tMatSlice=tMatSlice)
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Make the correct transformation matrix from the image corner
        tMatSlice = self.__makeInterpolatedTmat(rotM=tMatSlice[0:3, 0:3],
                                              refP=iRefP)
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if prevRes is not None:
            self.setIntSliceResolution(prevRes[0], prevRes[1])
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if prevSpc is not None:
            self.setIntSliceSpacing(prevSpc[0], prevSpc[1])
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if clearTempData:
            self.clearInterpolationTempVars(fVerbose=fVerbose)

        return iData, tMatSlice

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    #
    def createInterpSlices_Grid(self, gridSize=[5,5], gridSpace=[],
                                resetInterp=False, clearTempData=True,
                                fVerbose=None):
        """
        CURRENTLY EMPTY AND JUST A PLACE-HOLDER.
        Inputs:
        """
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        return 0

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Calculate values for 3C-view slices (and rotations) from DICOM data
    def createInterpSlices_Rotated(self, rot=None,
                                   resetInterp=False, clearTempData=True,
                                   fVerbose=None):
        """
        Inputs:
            rot
                Float, int, or list/np.ndarray of float/int.
                Values of rotation for the slice in DEGREES.
        """
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # PROCESS INPUTS
        # Process the slice rotation angles
        if rot is None:
            rot = [0]
        else:
            self.setInterpSlcRot(rot=rot, fVerbose=fVerbose)
            rot = self.getInterpSlcRot(fVerbose=fVerbose)
        # Slice ids in string format
        rotStr = ["%07.3f"%rAng for rAng in rot]
        # Reset interpolated data if needed
        if resetInterp:
            self.clearInterpolatedData(fVerbose=fVerbose)
        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Check if anything needs to be done
        if self._interpCheckRange(rangeStr=rotStr):
            if fVerbose:
                print("DICOM data will be not be interpolated. All done before.")
            return None
        # VERBOSE
        if fVerbose:
            print("DICOM data will be interpolated to custom slices.")
            self._interpPrintInfo()
            print("     Interpolation angles:", rot)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        for rAng, rAngStr in zip(rot, rotStr):
            if fVerbose:
                print("     Starting interpolation at angle ", rAngStr, " [deg]")
            if self.checkInterpolatedData(rAngStr):
                if fVerbose:
                    print("     Skipping. Interpolation previously performed.")
                continue
            if rAngStr not in self.getInterpSlcIds():
                self.setInterpSlcIds(sliceId=rAngStr)

            # Transformation matrix to global coordinates
            tMatSlice = linAlg.createRotationsMatrix(
                a1=0, a2=rAng, a3=0, degrees=True, matSeq="ZYX")
            tMatSlice = np.matmul(self.getIntSliceInfo(), tMatSlice)

            # Perform the interpolation to the slice coordinates
            iData, iRefP = self._interpSlice(tMatSlice=tMatSlice)

            # Store this information
            self.__setInterpolation(iData=iData, iRefP=iRefP,
                                  iRotM=tMatSlice[0:3, 0:3],
                                  sliceId=rAngStr)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        if clearTempData:
            self.clearInterpolationTempVars(fVerbose=fVerbose)

    #   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   - #
    # Convert the slices in a non-3D (stacked) dataset and store them as if
    # they were interpolations
    def fakeInterpolationFromMultiframe(self,
                                   resetInterp=False, clearTempData=True,
                                   idString="",
                                   fVerbose=None):
        """
        Inputs:
        """
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self.getDebug():
            printFuncAndCaller()

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # I want all time steps, so
        self.setInterpTimRng()

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Reset interpolated data if needed
        if resetInterp:
            self.clearInterpolatedData(fVerbose=fVerbose)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # ASSEMBLE IMAGE MATRIX (if necessary)
        if self.InterpDataMatrix is None:
            self._interpAssembleMatrix(rescaleDicomData=False)

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        # Data matrix properties
        nVoxZ = self.InterpDataMatProp["nVoxZ"]
        voxDz = self.InterpDataMatProp["voxDz"]

        #      ~      ~      ~      ~      ~      ~      ~      ~      ~      #
        delZ_Tmax = np.eye(4)
        sliceX0, sliceY0 = self._interpSlicesCoords()
        sliceX0 = sliceX0[0,0]
        sliceY0 = sliceY0[0,0]
        sliceZ0 = np.zeros_like(sliceX0)
        for slI in range(nVoxZ):
            slIds = "%s%03d" % (idString, slI)
            if slIds not in self.getInterpSlcIds():
                self.setInterpSlcIds(sliceId=slIds)

            iData = self.InterpDataMatrix[:, slI, :, :, :]

            sliceZ = slI*voxDz

            delZ_Tmax[2,3] = sliceZ
            tMatSlice = np.matmul(
                self.InterpDataTMatOrg,
                delZ_Tmax
            )

            # The reference point is the first slice point in global coordinates
            iRefP = linAlg.applyTransformation(
                xx=sliceX0, yy=sliceY0, zz=sliceZ0+sliceZ,
                tMatrix=tMatSlice, sepOut=True
            )

            # Store this information
            self.__setInterpolation(iData=iData, iRefP=iRefP,
                                  iRotM=tMatSlice[0:3, 0:3],
                                  sliceId=slIds)

# =========================================================================== #
# END
# =========================================================================== #
