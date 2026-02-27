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
# import os
# from datetime import date
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
from .exceptions import *
from .DicomDataObject import DicomDataObject
from .CfdDataReader import CfdDataReader

# =============================================================================
# MAIN CLASS
# =============================================================================
class DicomCfdInterpolator(DicomDataObject, CfdDataReader):
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# INITIALISE!!
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    def __init__(self,
                 PatientId=None,
                 PathDicom=None,
                 PathCFD=None,
                 PathOUT=None,
                 DicomDataType="DICOM",
                 DicomHeartRate=None,
                 DicomNumberOfDimensions=1,
                 Dicom4dMrWithContrast=False,
                 DicomDownsamplingFactorXY=1,
                 DicomDownsamplingFactorZZ=1,
                 DicomCorrectLevels=False,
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
                 InterpKerSize=5,
                 InterpDataRescaleMin=1e3,
                 InterpDataRescaleMax=3e3,
                 InterpDataBoundsMin=0,
                 InterpDataBoundsMax=6e3,
                 ExportToSingleFolder=True,
                 ExportToSortedFolder=False,
                 ExportToMhd=False,
                 Verbose=False):
        DicomDataObject.setVerbose(self, Verbose=Verbose)
        # This in kinda useless, but I have it here for debugging
        if self.getVerbose():
            print("\n* Initialising `DicomCfdInterpolator` class.")
        # Run the __init__ in DicomDataObject
        DicomDataObject.__init__(self,
                                 PatientId=PatientId,
                                 PathDicom=PathDicom,
                                 PathOUT=PathOUT,
                                 DicomDataType=DicomDataType,
                                 DicomHeartRate=DicomHeartRate,
                                 DicomNumberOfDimensions=DicomNumberOfDimensions,
                                 Dicom4dMrWithContrast=Dicom4dMrWithContrast,
                                 DicomDownsamplingFactorXY=DicomDownsamplingFactorXY,
                                 DicomDownsamplingFactorZZ=DicomDownsamplingFactorZZ,
                                 DicomCorrectLevels=DicomCorrectLevels,
                                 ExportToSingleFolder=ExportToSingleFolder,
                                 ExportToSortedFolder=ExportToSortedFolder,
                                 ExportToMhd=ExportToMhd,)
        # Run the __init__ in CfdDataReader
        CfdDataReader.__init__(self,
                               PathCFD=PathCFD,
                               CfdSoftware=CfdSoftware,
                               CfdUnits=CfdUnits,
                               CfdNumOfBlocks=CfdNumOfBlocks,
                               CfdCellData=CfdCellData,
                               CfdFieldType=CfdFieldType,
                               CfdFieldExportNorm=CfdFieldExportNorm,
                               CfdFieldExportComponents=CfdFieldExportComponents,
                               CfdRotAroundZ=CfdRotAroundZ,
                               CfdApplyModifiers=CfdApplyModifiers,
                               CfdDisp=CfdDisp,
                               InterpKerSize=InterpKerSize,
                               InterpDataRescaleMin=InterpDataRescaleMin,
                               InterpDataRescaleMax=InterpDataRescaleMax,
                               InterpDataBoundsMin=InterpDataBoundsMin,
                               InterpDataBoundsMax=InterpDataBoundsMax)
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# SETTERS AND GETTERS!
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# CLEAN-UP FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# TESTING FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# REPORTING FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# DATA MODIFIERS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# AUXILIARY FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# MAIN FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# =============================================================================
# END
# =============================================================================
