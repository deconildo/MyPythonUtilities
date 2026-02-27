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
# Import packages, etc
# =============================================================================
import numpy as np
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# For Ensight files files from CFD
# (https://docs.pyvista.org/)
from pyvista import EnSightReader   # pip install pyvista
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
from .misc import myCheckNumpyVar
from .exceptions import *
from .linAlg import createRotationsMatrix, applyTransformation, rotAroundZ

# =============================================================================
# MAIN CLASS
# =============================================================================
class CfdDataReader(object):
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# INITIALISE!!
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    def __init__(self,
                 PathCFD=None,
                 CfdSoftware=None,
                 CfdUnits="m",
                 CfdNumOfBlocks=2,
                 CfdCellData=True,
                 CfdFieldType="vector",
                 CfdFieldExportNorm=True,
                 CfdFieldExportComponents=False,
                 CfdRotAroundZ=False,
                 CfdApplyModifiers=False,
                 CfdDisp=np.array([0, 0, 0]),
                 CfdRotX=0,
                 CfdRotY=0,
                 CfdRotZ=0,
                 CfdMirr=-1,
                 InterpKerSize=5,
                 InterpDataRescaleMin=1e3,
                 InterpDataRescaleMax=3e3,
                 InterpDataBoundsMin=0,
                 InterpDataBoundsMax=6e3,
                 InterpPtA=None,
                 InterpPtB=None,
                 InterpMatDim=None,
                 InterpMatSpa=None,
                 Verbose=False):
        if self.__class__.__name__ == "CfdDataReader":
            self.setVerbose(Verbose)
        # This in kinda useless, but I have it here for debugging
        if self.getVerbose():
            print("\n* Initialising `CfdDataReader` class.")

        # Set some base variables as empty
        self.clearCfdReaderVariables()
        self.clearInterpolationVariables()

        # Set the general object-specific variables
        self.setPathCFD(PathCFD=PathCFD)
        self.setCfdSoftware(CfdSoftware=CfdSoftware)
        self.setCfdUnits(CfdUnits=CfdUnits)
        self.setCfdNumOfBlocks(CfdNumOfBlocks=CfdNumOfBlocks)
        self.setCfdCellData(CfdCellData=CfdCellData)
        self.setCfdFieldType(CfdFieldType=CfdFieldType)
        self.setCfdFieldExportNorm(CfdFieldExportNorm=CfdFieldExportNorm)
        self.setCfdFieldExportComponents(
            CfdFieldExportComponents=CfdFieldExportComponents)
        self.setCfdRotAroundZ(CfdRotAroundZ=CfdRotAroundZ)
        self.setCfdApplyModifiers(CfdApplyModifiers=CfdApplyModifiers)
        self.setCfdDisp(CfdDisp=CfdDisp, createTransf=False)
        self.setCfdRotX(CfdRotX=CfdRotX, createTransf=False)
        self.setCfdRotY(CfdRotY=CfdRotY, createTransf=False)
        self.setCfdRotZ(CfdRotZ=CfdRotZ, createTransf=False)
        self.createTransformationMatrix()
        self.setCfdMirr(CfdMirr=CfdMirr)
        self.setInterpKerSize(InterpKerSize=InterpKerSize)
        self.setInterpDataRescaleMin(
            InterpDataRescaleMin=InterpDataRescaleMin, fVerbose=False)
        self.setInterpDataRescaleMax(
            InterpDataRescaleMax=InterpDataRescaleMax, fVerbose=False)
        self.setInterpDataBoundsMin(
            InterpDataBoundsMin=InterpDataBoundsMin, fVerbose=False)
        self.setInterpDataBoundsMax(
            InterpDataBoundsMax=InterpDataBoundsMax)
        self.setInterpPtA(InterpPtA=InterpPtA)
        self.setInterpPtB(InterpPtB=InterpPtB)
        self.setInterpMatDim(InterpMatDim=InterpMatDim)
        self.setInterpMatSpa(InterpMatSpa=InterpMatSpa)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# SETTERS AND GETTERS!
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    # _Verbose
    def getVerbose(self):
        return self._Verbose

    def setVerbose(self, Verbose: bool):
        self._Verbose = Verbose
        if Verbose:
            print("     WARNING: Verbose set to True. I'll be noisy!\n")

    # _PathCFD
    def getCfdSoftware(self):
        if self._PathCFD is None:
            raise CfdDataError("CFD data path not defined.")
        return self._PathCFD

    def setPathCFD(self, PathCFD: str = None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        self._PathCFD = PathCFD
        if PathCFD is not None:
            if fVerbose:
                print("CFD data path (Ensight format) set to: %s" %
                      self._PathCFD)
        else:
            if fVerbose:
                print("CFD data path (Ensight format) NOT set.")

    # _CfdSoftware
    def getCfdSoftware(self):
        return self._CfdSoftware

    def setCfdSoftware(self, CfdSoftware: str):
        self._CfdSoftware = CfdSoftware

    # _CfdUnits
    def getCfdUnits(self):
        return self._CfdUnits

    def setCfdUnits(self, CfdUnits: str):
        self._CfdUnits = CfdUnits

    # _CfdNumOfBlocks
    def getCfdNumOfBlocks(self):
        return self._CfdNumOfBlocks

    def setCfdNumOfBlocks(self, CfdNumOfBlocks: int):
        self._CfdNumOfBlocks = CfdNumOfBlocks

    # _CfdCellData
    def getCfdCellData(self):
        return self._CfdCellData

    def setCfdCellData(self, CfdCellData: bool):
        self._CfdCellData = CfdCellData

    # _CfdFieldType
    def getCfdFieldType(self):
        return self._CfdFieldType

    def setCfdFieldType(self, CfdFieldType : str):
        if CfdFieldType != "vector" and CfdFieldType!="scalar":
            raise CfdDataError("'CfdFieldType' must be set to 'vector' or 'scalar'.")
        self._CfdFieldType = CfdFieldType

    # _CfdFieldExportNorm
    def getCfdFieldExportNorm(self):
        return self._CfdFieldExportNorm

    def setCfdFieldExportNorm(self, CfdFieldExportNorm: bool):
        self._CfdFieldExportNorm = CfdFieldExportNorm

    # _CfdFieldExportComponents
    def getCfdFieldExportComponents(self):
        return self._CfdFieldExportComponents

    def setCfdFieldExportComponents(self, CfdFieldExportComponents : bool):
        self._CfdFieldExportComponents = CfdFieldExportComponents

    # _CfdRotAroundZ
    def getCfdRotAroundZ(self):
        return self._CfdRotAroundZ

    def setCfdRotAroundZ(self, CfdRotAroundZ : bool):
        self._CfdRotAroundZ = CfdRotAroundZ

    # _CfdApplyModifiers
    def getCfdApplyModifiers(self):
        return self._CfdApplyModifiers

    def setCfdApplyModifiers(self, CfdApplyModifiers : bool):
        self._CfdApplyModifiers = CfdApplyModifiers

    # _CfdDisp
    def getCfdDisp(self):
        return self._CfdDisp

    def setCfdDisp(self, CfdDisp: np.ndarray = np.array([0, 0, 0]),
                        createTransf: bool = True):
        myCheckNumpyVar(CfdDisp, size=3)
        self._CfdDisp = CfdDisp.reshape(3)
        if createTransf:
            self.createTransformationMatrix()

    # _CfdRotX
    def getCfdRotX(self):
        return self._CfdRotX

    def setCfdRotX(self,  CfdRotX: float = 0,
                   createTransf: bool = True):
        self._CfdRotX = CfdRotX
        if createTransf:
            self.createTransformationMatrix()

    # _CfdRotY
    def getCfdRotY(self):
        return self._CfdRotY

    def setCfdRotY(self,  CfdRotY: float = 0,
                   createTransf: bool = True):
        self._CfdRotY = CfdRotY
        if createTransf:
            self.createTransformationMatrix()

    # _CfdRotZ
    def getCfdRotZ(self):
        return self._CfdRotZ

    def setCfdRotZ(self,  CfdRotZ:  float = 0,
                   createTransf: bool = True):
        self._CfdRotZ = CfdRotZ
        if createTransf:
            self.createTransformationMatrix()

    # _CfdMirr
    def getCfdMirr(self):
        return self._CfdMirr

    def setCfdMirr(self, CfdMirr: int = -1):
        if CfdMirr > -1 and CfdMirr < 3:
            self._CfdMirr = CfdMirr

    # _InterpKerSize
    def getInterpKerSize(self):
        return self._InterpKerSize

    def setInterpKerSize(self, InterpKerSize):
        InterpKerSize = int(InterpKerSize)
        if InterpKerSize%2 == 0:
            InterpKerSize +=1
        self._InterpKerSize = InterpKerSize

    # _InterpDataRescaleMin
    def getInterpDataRescaleMin(self):
        return self._InterpDataRescaleMin

    def setInterpDataRescaleMin(self, InterpDataRescaleMin, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        self._InterpDataRescaleMin = InterpDataRescaleMin
        if fVerbose:
            self.printInterpolationMinMaxRanges()

    # _InterpDataRescaleMax
    def getInterpDataRescaleMax(self):
        return self._InterpDataRescaleMax

    def setInterpDataRescaleMax(self, InterpDataRescaleMax, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        self._InterpDataRescaleMax = InterpDataRescaleMax
        if fVerbose:
            self.printInterpolationMinMaxRanges()

    # _InterpDataBoundsMin
    def getInterpDataBoundsMin(self):
        return self._InterpDataBoundsMin

    def setInterpDataBoundsMin(self, InterpDataBoundsMin, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        self._InterpDataBoundsMin = InterpDataBoundsMin
        if fVerbose:
            self.printInterpolationMinMaxRanges()

    # _InterpDataBoundsMax
    def getInterpDataBoundsMax(self):
        return self._InterpDataBoundsMax

    def setInterpDataBoundsMax(self, InterpDataBoundsMax, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        self._InterpDataBoundsMax = InterpDataBoundsMax
        if fVerbose:
            self.printInterpolationMinMaxRanges()

    # _InterpPtA
    def getInterpPtA(self):
        return self._InterpPtA

    def setInterpPtA(self, InterpPtA=None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if InterpPtA is None:
            checkDep = myCheckNumpyVar(self.getInterpPtA(), raiseError=False) \
                and myCheckNumpyVar(self.getInterpMatDim(), raiseError=False) \
                and myCheckNumpyVar(self.getInterpMatSpa(), raiseError=False)
            if checkDep:
                if fVerbose:
                    print("Calculating interpolation matrix edge point A.")
                self._InterpPtA = self.getInterpPtB() - (self.getInterpMatDim()-1) * self.getInterpMatSpa()
            else:
                if fVerbose:
                    print("Interpolation matrix edge point A not set.")
                self._InterpPtA = None
        else:
            if fVerbose:
                print("Interpolation matrix edge point A set with input.")
            InterpPtA = np.array(InterpPtA).flatten()
            myCheckNumpyVar(InterpPtA, size=3)
            self._InterpPtA = InterpPtA
        if fVerbose:
            print("         InterpPtA = ", self._InterpPtA)

    # _InterpPtB
    def getInterpPtB(self):
        return self._InterpPtB

    def setInterpPtB(self, InterpPtB=None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if InterpPtB is None:
            checkDep = myCheckNumpyVar(self.getInterpPtA(), raiseError=False) \
                and myCheckNumpyVar(self.getInterpMatDim(), raiseError=False) \
                and myCheckNumpyVar(self.getInterpMatSpa(), raiseError=False)
            if checkDep:
                if fVerbose:
                    print("Calculating interpolation matrix edge point B.")
                self._InterpPtB = self.getInterpPtA() + (self.getInterpMatDim()-1) * self.getInterpMatSpa()
            else:
                if fVerbose:
                    print("Interpolation matrix edge point B not set.")
                self._InterpPtB = None
        else:
            if fVerbose:
                print("Interpolation matrix edge point B set with input.")
            InterpPtB = np.array(InterpPtB).flatten()
            myCheckNumpyVar(InterpPtB, size=3)
            self._InterpPtB = InterpPtB
        if fVerbose:
            print("         InterpPtB = ", self._InterpPtB)

    # _InterpMatDim
    def getInterpMatDim(self):
        if self._InterpPtA is None:
            return False
        return self._InterpMatDim

    def setInterpMatDim(self, InterpMatDim=None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if InterpMatDim is None:
            checkDep = myCheckNumpyVar(self.getInterpPtA(), raiseError=False) \
                and myCheckNumpyVar(self.getInterpPtB(), raiseError=False) \
                and myCheckNumpyVar(self.getInterpMatSpa(), raiseError=False)
            if checkDep:
                if fVerbose:
                    print("Calculating interpolation matrix dimensions.")
                self._InterpMatDim = ((self.getInterpPtB() -
                                      self.getInterpPtA())/self.getInterpMatSpa()).round()
                # The spacing is recalculated to make sure everything works
                # (this is required due to the rounding above)
                self.setInterpMatSpa()
            else:
                if fVerbose:
                    print("Interpolation matrix dimensions not set.")
                self._InterpMatDim = None
        else:
            if fVerbose:
                print("Interpolation matrix dimensions set with input.")
            InterpMatDim = np.array(InterpMatDim).flatten()
            myCheckNumpyVar(InterpMatDim, size=3)
            self._InterpMatDim = InterpMatDim
        if fVerbose:
            print("         InterpMatDim = ", self._InterpMatDim)

    # _InterpMatSpa
    def getInterpMatSpa(self):
        if self._InterpPtA is None:
            return False
        return self._InterpMatSpa

    def setInterpMatSpa(self, InterpMatSpa=None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()

        if InterpMatSpa is None:
            checkDep = myCheckNumpyVar(self.getInterpPtA(), raiseError=False) \
                and myCheckNumpyVar(self.getInterpPtB(), raiseError=False) \
                and myCheckNumpyVar(self.getInterpMatDim(), raiseError=False)
            if checkDep:
                if fVerbose:
                    print("Calculating interpolation matrix spacing.")
                self._InterpMatSpa = (self.getInterpPtB() -
                                self.getInterpPtA())/self.getInterpMatDim()
            else:
                if fVerbose:
                    print("Interpolation matrix spacing not set.")
                    self._InterpMatSpa = None
        else:
            if fVerbose:
                print("Interpolation matrix spacing set with input.")
            InterpMatSpa = np.array(InterpMatSpa).flatten()
            myCheckNumpyVar(InterpMatSpa, size=3)
            self._InterpMatSpa = InterpMatSpa
        if fVerbose:
            print("         InterpMatSpa = ", self._InterpMatSpa)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# GENERAL VARIABLES PERTAINING TO THE CFD DATASET
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# THESE ARE NOT IN USE AND NEED TO BE VERIFIED / FIXED
    # _CfdReader
    def getCfdReader(self):
        if not self._CfdReader:
            self.createCfdReaderVariables()
        return self._CfdReader

    # _CfdBlocks
    def getCfdBlocks(self):
        if not self._CfdBlocks:
            return None
        return self._CfdBlocks

    # _CfdFieldName
    def getCfdFieldName(self):
        if not self._CfdFieldName:
            return None
        return self._CfdFieldName

    # _CfdTimes
    def getCfdTimes(self):
        if not self._CfdTimes:
            return None
        return self._CfdTimes

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# CLEAN-UP FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    # Clear the variables from createCfrReader()
    def clearCfdReaderVariables(self, fVerbose: bool =None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if fVerbose:
            print("Clearing variables associated with the CFD reader.")
        self._CfdReader = False
        self._CfdBlocks = False
        self._CfdFieldName = False
        self._CfdFieldType = False
        self._CfdTimes = False
        self.clearCfdActiveVariables(fVerbose=fVerbose)

    # Clean the CFD data from memory
    def clearCfdActiveVariables(self, fVerbose : bool =None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if fVerbose:
            print("Clearing variables associated with the active CFD data block.")
        self.CfdActiveMesh = []
        self.CfdActiveBlockName = ""
        self.CfdActiveRegioData = []
        self.CfdActivePointData = np.zeros([1, 3])
        if self._CfdFieldType == "vector":
            self.CfdActiveFieldData = np.zeros([1, 3])
        else:
            self.CfdActiveFieldData = np.zeros([1, 1])
        self.CfdActiveFieldNorm = np.zeros([1, 1])
        self.CfdActiveTimeValue = -1

    #
    def clearInterpolationVariables(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if fVerbose:
            print("Clearing variables associated with the data interpolation.")
        self.InterpolationIndVecX = np.zeros(0)
        self.InterpolationIndVecY = np.zeros(0)
        self.InterpolationIndVecZ = np.zeros(0)
        self.InterpolationMatrixX = np.zeros(0)
        self.InterpolationMatrixY = np.zeros(0)
        self.InterpolationMatrixZ = np.zeros(0)
        self.InterpolationMatrixS = np.zeros(0)
        self.InterpolationIndices = np.zeros(0)
        self._InterpPtA = None
        self._InterpPtB = None
        self._InterpMatDim = None
        self._InterpMatSpa = None

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# TESTING FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #
    def checkCfdInputs(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if self._PathCFD is None or self._CfdSoftware is None:
            if fVerbose:
                print("Path to CFD data and/or CFD software must be set.")
                print("     Path to CFD data: " + str(self._PathCFD))
                print("     CFD software: " + str(self._CfdSoftware))
            return False
        else:
            if fVerbose:
                print("     Path to CFD data: " + self._PathCFD)
                print("     CFD software: " + self._CfdSoftware)
            return True

    # Check interpolation inputs
    def checkInterpRequirements(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        vars = (self.getInterpKerSize(),
                self.getInterpPtA(),
                self.getInterpPtB(),
                self.getInterpMatDim(),
                self.getInterpMatSpa()
                )
        for vv in vars:
            if vv is None:
                raise CfdDataError("Interpolation variables not properly set.")



# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# REPORTING FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    # Interpolation-specific variables
    def printInterpolationMinMaxRanges(self):
        print("Interpolation variables used for applying CFD data to matrix are:")
        print("     minMatrixValue  = %04d, maxMatrixValue  = %04d" % (
            self._InterpDataRescaleMin, self._InterpDataRescaleMax))
        print("     minCfdField = %f, maxCfdField = %f" % (
            self._InterpDataBoundsMin, self._InterpDataBoundsMax))

    # Print the bounds of the active block in the CFD data
    def printCfdActiveDataBounds(self):
        print("Active CFD bounds:")
        xMin = np.min(self.CfdActivePointData[:, 0])
        yMin = np.min(self.CfdActivePointData[:, 1])
        zMin = np.min(self.CfdActivePointData[:, 2])
        xMax = np.max(self.CfdActivePointData[:, 0])
        yMax = np.max(self.CfdActivePointData[:, 1])
        zMax = np.max(self.CfdActivePointData[:, 2])
        print("     Xmin = %f, Xmax = %f" % (xMin, xMax))
        print("     Ymin = %f, Ymax = %f" % (yMin, yMax))
        print("     Zmin = %f, Zmax = %f" % (zMin, zMax))


# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# DATA MODIFIERS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    # Scale CFD data using a scaling factor
    def scaleCfdData(self, sField = False, sFactor = 1e3, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if fVerbose:
            print("     Scaling point data from using scaling factor s = %f" % sFactor)
        self.CfdActivePointData *= sFactor
        if sField:
            if fVerbose:
                print("     Scaling field data from using scaling factor s = %f" % sFactor)
            self.CfdActiveFieldData *= sFactor

    # Mirror the CFD data along a given axis
    def mirrorCfdData(self, axisNum = None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if axisNum is None:
            axisNum = self.getCfdMirr()
        if axisNum < 0 or axisNum > 2:
            print("     Valid axis numbers are x=0, y=1, z=2.")
            raise InputError("Invalid axis number ", axisNum)
        if fVerbose:
            print("     Mirrorring point data on axis %s." % chr(88+axisNum))
        self.CfdActivePointData[:, axisNum] *= -1
        if self._CfdFieldType == "vector":
            if fVerbose:
                print("     Mirrorring field data on axis %s." % chr(88+axisNum))
            self.CfdActiveFieldData[:, axisNum] *= -1

    # Normalise the field data
    def normaliseCfdField(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        if fVerbose:
            print("     Calculating the norm of the vector field %s." %
                  self._CfdFieldName)
        self.CfdActiveFieldNorm = np.linalg.norm(
            self.CfdActiveFieldData, axis=1)

    # Apply transformation to data points (and field)
    def transformCfdData(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        # Transform points
        if fVerbose:
            print("     Applying transformations to CFD points.")
            print("         Transformation matrix:.")
            print(self._tMatrixPts)
        _, _, _, self.CfdActivePointData = applyTransformation(xx=self.CfdActivePointData[:, 0],
                                                               yy=self.CfdActivePointData[:, 1],
                                                               zz=self.CfdActivePointData[:, 2],
                                                               tMatrix=self._tMatrixPts)
        # Transform field
        if self._CfdFieldType == "vector":
            if fVerbose:
                print("     Applying transformations to CFD field valies.")
                print("         Transformation matrix:.")
                print(self._tMatrixDat)
            _, _, _, self.CfdActiveFieldData = applyTransformation(xx=self.CfdActiveFieldData[:, 0],
                                                                   yy=self.CfdActiveFieldData[:, 1],
                                                                   zz=self.CfdActiveFieldData[:, 2],
                                                                   tMatrix=self._tMatrixDat)

    # Apply a rotation only around the Z axis
    def rotateCfdAroundZ(self, angle=180, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        xx, yy = rotAroundZ(xx=self.CfdActivePointData[:, 0],
                            yy=self.CfdActivePointData[:, 1],
                            alpha=angle, degrees=True)
        self.CfdActivePointData[:, 0] = xx
        self.CfdActivePointData[:, 1] = yy
        if self._CfdFieldType == "vector":
            xx, yy = rotAroundZ(xx=self.CfdActiveFieldData[:, 0],
                                yy=self.CfdActiveFieldData[:, 1],
                                alpha=angle, degrees=True)
            self.CfdActiveFieldData[:, 0] = xx
            self.CfdActiveFieldData[:, 1] = yy

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# AUXILIARY FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    #
    def findCorrespondingCfdTime(self, refTime, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        # Calculate the absolute difference between ctTime and available CFD times
        DeltaTimes = abs(self.getCfdTimes() - refTime)
        # And locate the minimum value
        CfdTime = self._CfdTimes[np.where(
            DeltaTimes == DeltaTimes.min())[0][0]]
        if fVerbose:
            print("Locating corresponding CFD time.")
            print("     ReferenceTime = %f, CfdTime = %f" % (refTime, CfdTime))
        # Assign active CFD time
        self.CfdActiveTimeValue = CfdTime

    #
    def createTransformationMatrix(self, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()

        self._tMatrixPts = createRotationsMatrix(a1=self.getCfdRotZ(),
                                                 a2=self.getCfdRotX(),
                                                 a3=self.getCfdRotY(),
                                                 cP=self.getCfdDisp(),
                                                 matSeq="ZXY")

        self._tMatrixDat = createRotationsMatrix(a1=self.getCfdRotZ(),
                                                 a2=self.getCfdRotX(),
                                                 a3=self.getCfdRotY(),
                                                 matSeq="ZXY")

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# MAIN FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    #
    def createCfdReaderVariables(self,
                                 fieldName=None, fieldType=None,
                                 fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        """
        Create a "reader" variable using PyVista's Ensight reader.

        Inputs:
            - pathToCase [string]
                Path to Ensight .case file.
            - self._CfdSoftware [string]
                Name of software used for simulation. Accepted values are:
                    - "OpenFOAM"
                    - "CFX"
                    - "Fluent"
        Outputs:
            - reader [pyvista.utilities.reader.EnSightReader]
                PyVista reader for Ensight case.
            - cfdBlocks [list of strings]
                Names of the blocks containing the relevant data.
            - cfdField [string]
                Name of the field used for interpolation
        """
        if fVerbose:
            print("Creating CFD data reader object.")
        # Check required inputs
        if not self.checkCfdInputs():
            raise CfdDataError("     ERROR: CFD reader variables not created.")

        # Reader
        self._CfdReader = EnSightReader(self._PathCFD)
        # Times
        self._CfdTimes = self._CfdReader.time_values

        # Set field properties, if provided
        print(fieldName, fieldType)
        if (fieldName is None) ^ (fieldType is None):
            raise CfdDataError(
                "Both 'fieldName' and 'fieldName' must be provided.")
        if fieldName is not None:
            self._CfdFieldName = fieldName
            self._CfdFieldType = fieldType
        else:
            # This means a velocity field will be set below, so vector it is
            self.setCfdFieldType("vector")

        # Assign software-specific variables
        if self._CfdSoftware == "OpenFOAM":
            # This is the default region naming in OpenFOAM
            defCfdDomain = 'region%s'
            # Create the correct number of OpenFOAM fluid domains
            self._CfdBlocks = [defCfdDomain % chr(
                ii) for ii in range(65, 65+self._CfdNumOfBlocks)]
            if fieldName is None:
                self._CfdFieldName = 'U'
        elif self._CfdSoftware == "CFX":
            # This is the default naming from CFX
            defCfdDomain = 'FLUID%d domain                                                                  '
            # Create the correct number of CFX fluid domains
            self._CfdBlocks = [defCfdDomain %
                               ii for ii in range(1, self._CfdNumOfBlocks+1)]
            if fieldName is not None:
                self._CfdFieldName = 'Velocity'
        elif self._CfdSoftware == "Fluent":
            # This is the default naming from Fluent
            # defCfdDomain = '' # NOT SET
            self._CfdBlocks = ['la_vol-tet-cells',
                               'aorta_vol-tet-cells']
            if fieldName is None:
                self._CfdFieldName = 'velocity'
        else:
            self._CfdBlocks = []
            self._CfdFieldName = ""
            raise(
                "     ERROR: CFD software not recognised and must be set using 'setCfdSoftware()'. Specific variables will be blank.")
        if fVerbose:
            print("     Created reader object for file %s" %
                  self.getCfdSoftware())
            print("          CFD software name: %s" % self.getCfdSoftware())
            print("          %d time values found." % len(self.getCfdTimes()))
            print(self.getCfdTimes())
            print("          Block names:")
            print(self.getCfdBlocks())
            print("          Selected field name: %s" % self.getCfdFieldName())
            print("          Selected field type: %s" % self.getCfdFieldType())

    # From a given blockName, get point coordinates and field values
    def setCfdActiveBlockData(self,blockName,fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        self.CfdActiveBlockName = blockName
        # Update cfd block name
        self.CfdActiveRegioData = self.CfdActiveMesh[self.CfdActiveBlockName]
        if fVerbose:
            print("     Retrieving CFD data from block: %s" % self.CfdActiveBlockName)
            print(self.CfdActiveRegioData)

        # Get point and field data
        if self._CfdCellData:
            if fVerbose:
                print("         Extracting CELL data from CFD (coordinates and field).")
            self.CfdActivePointData = self.CfdActiveRegioData.cell_centers().points
            self.CfdActiveFieldData = self.CfdActiveRegioData.cell_data[self._CfdFieldName]
        else:
            if fVerbose:
                print("         Extracting POINT data from CFD (coordinates and field).")
            self.CfdActivePointData = self.CfdActiveRegioData.points
            self.CfdActiveFieldData = self.CfdActiveRegioData.point_data[self._CfdFieldName]
        # Fix CFX simulation data
        if self._CfdApplyModifiers:
            if fVerbose:
                print("         Transforming CFD data based on provided inputs.")
            # Make sure the final rotation does not happen
            self._CfdRotAroundZ = False
            # [Step1] Mirror the data on a given axis
            if self.getCfdMirr() > -1:
                self.mirrorCfdData(axisNum=1, fVerbose=fVerbose)
            # [Step2] Rotate data around Z (default angle is 90 [deg])
            if fVerbose:
                print("          Step [2].")
            self.transformCfdData(fVerbose=fVerbose)
        # Convert point units to [mm]
        if self._CfdUnits == "m":
            self.scaleCfdToMilimetres()
        # "Fix" the flipped orientation in CFD simulations (if needed)
        if self._CfdRotAroundZ:
            self.rotateCfdAroundZ()
        # Calculate the norm of vector field)
        if not self.getCfdFieldType() == "vector" or self.getCfdFieldExportNorm():
            self.normaliseCfdField()
        # Print uptdated CFD block bounds
        if fVerbose:
            self.printCfdActiveDataBounds()

    #
    def interpolateCfdToMatrix(self, time, matPnt=None, matDim=None, matSpa=None, fVerbose=None):
        if fVerbose is None:
            fVerbose = self.getVerbose()
        # Prepare matrix size inputs
        if matPnt is not None:
            self.setInterpPtA(matPnt)
        matPnt = self.getInterpPtA()
        if matDim is not None:
            self.setInterpMatDim(matDim)
        matDim = self.getInterpMatDim()
        if matSpa is not None:
            self.setInterpMatSpa(matDim)
        matSpa = self.getInterpMatSpa()
        self.checkInterpRequirements()
        #
        if not self._CfdReader:
            self.createCfdReaderVariables()
        # Variable used to avoid division by zero
        deltaSmall = 1e-9
        # Define interpolation kernel
        intKerHalf = int((self.getInterpKerSize()-1)/2)
        intKerVect = np.linspace(-intKerHalf,
                                 intKerHalf,
                                 self.getInterpKerSize())
        intKerX, intKerY, intKerZ = np.meshgrid(intKerVect,
                                                intKerVect,
                                                intKerVect)
        intKerX *= matSpa[0]
        intKerY *= matSpa[1]
        intKerZ *= matSpa[2]

        # matrixDimensions = [dimZ, dimY, dimX]
        matrixDimensions = [matDim[2],
                            matDim[1],
                            matDim[0]]

        # Define the matrices needed for interpolation
        calcScalar = not self.getCfdFieldType() == "vector" or self._CfdFieldExportNorm
        calcVector = self.getCfdFieldType() == "vector" and self._CfdFieldExportComponents
        # Denominator, numerator and matrix
        interpDen = np.zeros(shape=matrixDimensions)
        if calcScalar:
            interpNumS = np.zeros(shape=matrixDimensions)
            self.InterpolationMatrixS = np.zeros(shape=matrixDimensions)
        if calcVector:
            interpNumX = np.zeros(shape=matrixDimensions)
            interpNumY = np.zeros(shape=matrixDimensions)
            interpNumZ = np.zeros(shape=matrixDimensions)
            self.InterpolationMatrixX = np.zeros(shape=matrixDimensions)
            self.InterpolationMatrixY = np.zeros(shape=matrixDimensions)
            self.InterpolationMatrixZ = np.zeros(shape=matrixDimensions)

        # Set the ensight reader to the correct time and read it
        self.findCorrespondingCfdTime(refTime=time)
        self._CfdReader.set_active_time_value(self.CfdActiveTimeValue)
        self.CfdActiveMesh = self._CfdReader.read()
        if fVerbose:
            print("Reading CFD mesh.")
            print(self.CfdActiveMesh)

        # For each mesh block, get point and field data and update interpolation
        # matrices
        for cfdBlock in self.getCfdBlocks():
            # Get the CFD results and assign them to the specific variables
            self.setCfdActiveBlockData(cfdBlock)
            # Calculate the indices for all points in the CFD data within the
            # matrix.
            pIndices = np.array(
                (self.CfdActivePointData-matPnt) / matSpa).round().astype(np.int16)
            # And from these, the coordinates of the closest voxel in the matrix
            pCTcoord = np.array([pIndices[:, 0]*matSpa[0] + matPnt[0],
                                 pIndices[:, 1]*matSpa[1] + matPnt[1],
                                 pIndices[:, 2]*matSpa[2] + matPnt[2]]).T

            # Determine how much of the interpolation kernel will be used
            # (relevant to points close to the boundaries of CT matrix)
            intKerIndSta = (~(pIndices > intKerHalf) * (intKerHalf-pIndices)).astype(int)
            intKerIndEnd = (~(pIndices < (matDim-1-intKerHalf))*(intKerHalf-pIndices+matDim)+(pIndices < (matDim-1-intKerHalf))*(self.getInterpKerSize()-1)).astype(int)

            # Iterate through the points in the CFD block
            for ii in range(self.CfdActivePointData.shape[0]):
                # Skip any CFD point located outside the CT boundaries
                if ((pIndices[ii] > (matDim-1)).any() or
                    (pIndices[ii] < np.zeros(3)).any()):
                    continue

                # 1/Distances from affected CT voxels to CFD point
                interpDisINV = 1/(np.linalg.norm([self.CfdActivePointData[ii][0]-(pCTcoord[ii][0]+intKerX),
                                                  self.CfdActivePointData[ii][1]-(pCTcoord[ii][1]+intKerY),
                                                  self.CfdActivePointData[ii][2]-(pCTcoord[ii][2]+intKerZ)], axis=0) + deltaSmall)

                # Indices in the interpolation matrices
                iXs = pIndices[ii][0]+intKerIndSta[ii][0]-intKerHalf
                iXe = pIndices[ii][0]+intKerIndEnd[ii][0]-intKerHalf
                iYs = pIndices[ii][1]+intKerIndSta[ii][1]-intKerHalf
                iYe = pIndices[ii][1]+intKerIndEnd[ii][1]-intKerHalf
                iZs = pIndices[ii][2]+intKerIndSta[ii][2]-intKerHalf
                iZe = pIndices[ii][2]+intKerIndEnd[ii][2]-intKerHalf

                # Update global interpolation matrices
                # NUMERATOR
                if calcScalar:
                    interpNumS[iZs:iZe,
                               iYs:iYe,
                               iXs:iXe] += interpDisINV[intKerIndSta[ii][2]:intKerIndEnd[ii][2],
                                                        intKerIndSta[ii][1]:intKerIndEnd[ii][1],
                                                        intKerIndSta[ii][0]:intKerIndEnd[ii][0]]*self.CfdActiveFieldNorm[ii]
                if calcVector:
                    interpNumX[iZs:iZe,
                               iYs:iYe,
                               iXs:iXe] += interpDisINV[intKerIndSta[ii][2]:intKerIndEnd[ii][2],
                                                        intKerIndSta[ii][1]:intKerIndEnd[ii][1],
                                                        intKerIndSta[ii][0]:intKerIndEnd[ii][0]]*self.CfdActiveFieldData[ii][0]
                    interpNumY[iZs:iZe,
                               iYs:iYe,
                               iXs:iXe] += interpDisINV[intKerIndSta[ii][2]:intKerIndEnd[ii][2],
                                                        intKerIndSta[ii][1]:intKerIndEnd[ii][1],
                                                        intKerIndSta[ii][0]:intKerIndEnd[ii][0]]*self.CfdActiveFieldData[ii][1]
                    interpNumZ[iZs:iZe,
                               iYs:iYe,
                               iXs:iXe] += interpDisINV[intKerIndSta[ii][2]:intKerIndEnd[ii][2],
                                                        intKerIndSta[ii][1]:intKerIndEnd[ii][1],
                                                        intKerIndSta[ii][0]:intKerIndEnd[ii][0]]*self.CfdActiveFieldData[ii][2]
                # DENOMINATOR
                interpDen[iZs:iZe,
                          iYs:iYe,
                          iXs:iXe] += interpDisINV[intKerIndSta[ii][2]:intKerIndEnd[ii][2],
                                                   intKerIndSta[ii][1]:intKerIndEnd[ii][1],
                                                   intKerIndSta[ii][0]:intKerIndEnd[ii][0]]
        # AFTER ALL BLOCKS:
        self.InterpolationIndices = interpDen > 0
        # Calculate final interpolated values
        if calcScalar:
            self.InterpolationMatrixS[self.InterpolationIndices] = interpNumS[self.InterpolationIndices] / interpDen[self.InterpolationIndices]
        if calcVector:
            self.InterpolationMatrixX[self.InterpolationIndices] = interpNumX[self.InterpolationIndices] / interpDen[self.InterpolationIndices]
            self.InterpolationMatrixY[self.InterpolationIndices] = interpNumY[self.InterpolationIndices] / interpDen[self.InterpolationIndices]
            self.InterpolationMatrixZ[self.InterpolationIndices] = interpNumZ[self.InterpolationIndices] / interpDen[self.InterpolationIndices]

# =============================================================================
# END
# =============================================================================