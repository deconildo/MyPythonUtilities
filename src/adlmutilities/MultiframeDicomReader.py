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
import pydicom as pd
import os
from scipy import ndimage
from shutil import rmtree, copyfile
# from .linAlg import normVector, calcNormal, findAnglesFromRotMat, createTransformationMatrix
from . import linAlg
from .misc import printTitle, relative_symlink, normImage
from .dicomUtils import convertDicomDataToFile
from .fileWriters import exportPointsToCsv
from .exceptions import *

# =============================================================================
# MAIN CLASS
# =============================================================================
class MultiframeDicomReader(object):
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# INITIALISE!!
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    def __init__(self, dicomPath, dataName=None, patientId = None) -> None:
        self.filePath = dicomPath
        self.dataName = dataName
        self.patLabel = patientId
        self.dicomData = None
        self._PVangRad = None
        self._posStar = 0
        self._posEnds = None
        self._posStep = 1
        self._dtsStar = 0
        self._dtsStep = 1
        self.clearScaledDicomData()
        self.clearCroppingVariables()
        self.cleanTrackingVariables()

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# SETTERS AND GETTERS!
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    @property
    def dicomPath(self):
        return self.filePath

    @property
    def name(self):
        if self.dataName is None:
            return "NoName"
        return self.dataName

    @name.setter
    def name(self, name):
        self.dataName = str(name)

    @property
    def patientId(self):
        if self.patLabel is None:
            return "NoId"
        return self.patLabel

    @patientId.setter
    def patientId(self, patientId):
        self.patLabel = patientId

    @property
    def posStar(self):
        return self._posStar

    @posStar.setter
    def posStar(self, posStar):
        self._posStar = posStar

    @property
    def posEnds(self):
        return self._posEnds

    @posEnds.setter
    def posEnds(self, posEnds):
        if posEnds>0:
            self._posEnds = posEnds

    @property
    def posStep(self):
        return self._posStep

    @posStep.setter
    def posStep(self, posStep):
        self._posStep = posStep

    @property
    def dtsStar(self):
        return self._dtsStar

    @dtsStar.setter
    def dtsStar(self, dtsStar):
        self._dtsStar = dtsStar

    @property
    def dtsStep(self):
        return self._dtsStep

    @dtsStep.setter
    def dtsStep(self, dtsStep):
        self._dtsStep = dtsStep

    # MV SPECIFIC
    def getRangeApx(self):
        sta, end = self._rangeApx
        end += 1
        return range(sta, end)

    # MV SPECIFIC
    def setRangeApx(self, sta=None, end=None):
        if sta is None:
            sta = 0
        if end is None:
            end = self.posEnds
        self._rangeApx = [sta, end]

    # MV SPECIFIC
    def getRangePap(self):
        sta, end = self._rangePap
        end += 1
        return range(sta, end)

    # MV SPECIFIC
    def setRangePap(self, sta=None, end=None):
        if sta is None:
            sta = 0
        if end is None:
            end = self.posEnds
        self._rangePap = [sta, end]

    @property
    def Position(self):
        return self.sPos[0, :]

    @property
    def Rotation(self):
        return self.tMat[0, :, :]

    @property
    def ParaviewAnglesDeg(self):
        return self.CalcParaviewAngles(degrees=True)

    @property
    def ParaviewAngles(self):
        return self.CalcParaviewAngles()

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# CLEAN-UP FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def clearScaledDicomData(self):
        self.scaledDicomData = None

    def clearCroppingVariables(self):
        self.cropDisplc = None
        self.cropAngRad = None
        self.cropAngDeg = None
        self.clearCroppingRepleceable()
        self.clearCroppepMatrix()

    def clearCroppingRepleceable(self):
        self.cropRotCos = None
        self.cropRotSin = None
        self.cropRevCos = None
        self.cropRevSin = None

    def clearCroppepMatrix(self):
        self.cropDelX_0 = None
        self.cropDelX_1 = None
        self.allRotated = None

    # MV SPECIFIC
    def cleanTrackingVariables(self):
        # Annulus
        self.anPtsTrack = {}
        self.anPtsLocal = {}
        self.anPtsGlobal = {}
        # Anterior Leaflet
        self.alPtsTrack = {}
        self.alPtsLocal = {}
        self.alPtsGlobal = {}
        # Posterior Leaflet
        self.plPtsTrack = {}
        self.plPtsLocal = {}
        self.plPtsGlobal = {}
        # Papillary muscles
        self.pmPtsTrack = {}
        self.pmPtsLocal = {}
        self.pmPtsGlobal = {}
        # Ventricle Apex
        self.vaPtsTrack = {}
        self.vaPtsLocal = {}
        self.vaPtsGlobal = {}
        # Slice skipper
        self.skipSlices = []
        # Start variables GLOBAL in TIME
        self.annulusGlo = {}
        self.allLeafGlo = {}
        self.antLeafGlo = {}
        self.posLeafGlo = {}
        self.ventApxGlo = {}
        self.ventPapGlo = {}
        # Start variables LOCAL in TIME
        self.annulusLoc = {}
        self.allLeafLoc = {}
        self.antLeafLoc = {}
        self.posLeafLoc = {}
        self.ventApxLoc = {}
        self.ventPapLoc = {}

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# CHECKERS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    def hasData(self) -> bool:
        if self.dicomData is None:
            return False
        return True

    def hasCropping(self) -> bool:
        if self.cropDisplc is None:
            return False
        return True

    def hasCroppedMatrix(self) -> bool:
        if self.allRotated is None:
            return False
        return True

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# AUXILIARY FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def readDicomFile(self, dicomPath=None):
        if dicomPath is None:
            dicomPath = self.filePath
        return pd.dcmread(dicomPath)

    def getPosRange(self):
        return range(self.tcN)

    def getDtsRange(self):
        return range(self.dtN)

    def getPosRangeTrack(self):
        return np.arange(self.posStar, self.posEnds+1, self.posStep)

    # TO-DO: Fix these!
    # This adds function compatibility with the CT based class, but should
    # be fixed later
    def getTrackRangeTime(self):
        return self.getDtsRangeTrack()

    def getDtsRangeTrack(self):
        return np.arange(self.dtsStar, self.dtN, self.dtsStep)

    def CalcParaviewAngles(self, degrees=False):
        if self._PVangRad is None:
            tAngles = linAlg.findAnglesFromRotMat(rM=self.Rotation, matSeq="ZXY")
            self._PVangRad = tAngles[[1, 2, 0]]   # Get it in X,Y,Z order
            self._PVangDeg = 180*self._PVangRad/np.pi
        if degrees:
            return self._PVangDeg
        return self._PVangRad

    def GlobalTransfMat(self, sIndex):
        tMax = linAlg.createTransformationMatrix(v1=self.tMat[sIndex, :, 0],
                                                 v2=self.tMat[sIndex, :, 1],
                                                 v3=self.tMat[sIndex, :, 2],
                                                 cP=self.sPos[sIndex, :])
        return tMax

    def createScaledDicomData(self):
        # Pre-allocate variable
        self.scaledDicomData = np.empty(shape=self.dicomData.shape)
        # Calculate scaled values
        for ii in range(self.dicomData.shape[0]):
            self.scaledDicomData[ii, :, :] = (
                self.dicomData[ii, :, :]*self.rSlp[ii] + self.rInt[ii])/(self.rSlp[ii]*self.sSlp[ii])

    def getScaledDicomData(self):
        try:
            if self.scaledDicomData is None:
                self.createScaledDicomData()
        except:
            self.createScaledDicomData()
        return self.scaledDicomData

    def getScaledDicomSlice(self, sIndex):
        if sIndex not in range(self.getScaledDicomData().shape[0]):
            raise InputError("Provided 'sIndex' value is not valid.")
        return self.getScaledDicomData()[sIndex, :, :]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# IMAGE CROPPING
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def setCropAndRot(self, cpPix, rotAngRad):
        self.cropDisplc = cpPix
        # The angle measure does not follow a cartesian convention, so it's
        # reversed here for consistency
        self.cropAngRad = -rotAngRad
        self.cropAngDeg = -rotAngRad*180/np.pi
        # self.cropRotCos = np.cos(rotAngRad)
        # self.cropRotSin = np.sin(rotAngRad)
        # self.cropRevCos = np.cos(-rotAngRad)
        # self.cropRevSin = np.sin(-rotAngRad)

    def printCropData(self) -> None:
        print("     Crop region:", self.cropDisplc)
        print("     Image rotation: %f [deg]" % self.cropAngDeg)

    def getCropCos(self):
        if self.cropRotCos is None:
            self.cropRotCos = np.cos(self.cropAngRad)
        return self.cropRotCos

    def getCropSin(self):
        if self.cropRotSin is None:
            self.cropRotSin = np.sin(self.cropAngRad)
        return self.cropRotSin

    def getCropRevCos(self):
        if self.cropRevCos is None:
            self.cropRevCos = np.cos(-self.cropAngRad)
        return self.cropRevCos

    def getCropRevSin(self):
        if self.cropRevSin is None:
            self.cropRevSin = np.sin(-self.cropAngRad)
        return self.cropRevSin

    def getCropRotatedData(self):
        if not self.hasCropping():
            raise DataError("Cropped matrix cannot be created yet. Missing crop/rotation values.")

        if not self.hasCroppedMatrix():
            self.createCroppedImgs()

        return self.allRotated

    def getCropRotatedSlice(self, sIndex):
        if sIndex not in self.getCropRotatedData().keys():
            raise InputError("Provided 'sIndex' value is not valid.")
        return self.getCropRotatedData()[sIndex]

    def createCroppedImgs(self, imgNormVal=5e3):
        if not self.hasCropping():
            print("Copped images not created. Cropping informatio/angle missing.")
            return 0
        self.allRotated = {}
        firstSlice = True
        for ii in range(self.dicomData.shape[0]):
            img = normImage(
                self.getScaledDicomData()[ii, :, :], minV=0, maxV=imgNormVal)
            # Crop
            cropped_img = np.copy(
                img[self.cropDisplc[2]:self.cropDisplc[3], self.cropDisplc[0]:self.cropDisplc[1]])
            cropped_img[0, :] = 0
            cropped_img[-1, :] = 0
            cropped_img[:, 0] = 0
            cropped_img[:, -1] = 0
            if firstSlice:
                # The image rotation is super messy, and we need a way to
                # trace points back to the uncropped/unrotated image

                # These are coordinated of the four corners of the image
                pts = np.array([[0,                      0],
                                [cropped_img.shape[1]-1, 0],
                                [0,                      cropped_img.shape[0]-1],
                                [cropped_img.shape[1]-1, cropped_img.shape[0]-1]], dtype=np.float64)
                # If we hypothetically displace the image to have its
                # centre at the origin
                self.cropDelX_0 = [0.5*(cropped_img.shape[1]-1),
                                    0.5*(cropped_img.shape[0]-1)]
                # Displace to origin
                pts[:, 0] -= self.cropDelX_0[0]
                pts[:, 1] -= self.cropDelX_0[1]
                # Rotate and find minimum X and Y, which are used to
                # displace the data during rotation
                rotCos = self.getCropCos()
                rotSin = self.getCropSin()
                self.cropDelX_1 = [(pts[:, 0]*(+rotCos) + pts[:, 1]*(-rotSin)).min(),
                                   (pts[:, 0]*(+rotSin) + pts[:, 1]*(+rotCos)).min()]
                firstSlice = False
            # Rotate and store
            cropped_img[np.isnan(cropped_img)] = -1
            rotated = ndimage.rotate(cropped_img, -self.cropAngDeg, cval=np.nan)
            rotated[rotated<-0.5] = np.nan
            rotated[rotated<0] = 0
            rotated[rotated>1] = 1
            self.allRotated[ii] = rotated

    def trackedPointsToLocal(self, points):
        corrPts = np.zeros(shape=points.shape)

        xx = points[:, 0] + self.cropDelX_1[0]
        yy = points[:, 1] + self.cropDelX_1[1]
        rotCosInv = self.getCropRevCos()
        rotSinInv = self.getCropRevSin()
        corrPts[:, 0] = self.cropDisplc[0] + self.cropDelX_0[0] + \
            (xx)*(+rotCosInv) + (yy)*(-rotSinInv)
        corrPts[:, 1] = self.cropDisplc[2] + self.cropDelX_0[1] + \
            (xx)*(+rotSinInv) + (yy)*(+rotCosInv)
        return corrPts

    def localPointsToGlobal(self, points, sIndex):
        # Convert from pixels to length
        xFig = points[:, 0]*self.voxSz[sIndex, 0]
        yFig = points[:, 1]*self.voxSz[sIndex, 1]
        # Convert to global coordinates
        _, _, _, transfPts = linAlg.applyTransformation(xx=xFig,
                                                        yy=yFig,
                                                        tMatrix=self.GlobalTransfMat(sIndex=sIndex))
        return transfPts

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# MAIN FUNCTIONS
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    def readData(self) -> None:
        printTitle("Analysing DICOM data.")
        # Read Dicom multiframe file
        df = self.readDicomFile()

        # Write the dicom tags as text to a variable
        self._DicomTagsText = df.__str__()

        self.dicomData = df.pixel_array
        self.dicomPosi = df.PatientPosition

        numSlices = len(df.PerFrameFunctionalGroupsSequence)
        print("     %d slices found." % numSlices)

        # Preallocate variables
        self.tMat = np.zeros(shape=[numSlices, 3, 3])
        self.sPos = np.zeros(shape=[numSlices, 3])
        self.rInt = np.zeros(shape=[numSlices, 1])
        self.rSlp = np.zeros(shape=[numSlices, 1])
        self.sSlp = np.zeros(shape=[numSlices, 1])
        self.voxSz = np.zeros(shape=[numSlices, 3])
        # Extract slice specific information
        for ii in range(numSlices):
            sliceData = df.PerFrameFunctionalGroupsSequence[ii]
            sliceOrie = sliceData.PlaneOrientationSequence[0].ImageOrientationPatient
            # Transformation vectors (not perfect due to rounding)
            # X axis
            self.tMat[ii, :, 0] = sliceOrie[0:3]
            self.tMat[ii, :, 0] = linAlg.normVector(self.tMat[ii, :, 0])
            # Y axis
            self.tMat[ii, :, 1] = sliceOrie[3:6]
            self.tMat[ii, :, 1] = linAlg.normVector(self.tMat[ii, :, 1])
            # Z axis (force orthogonality with X and Y)
            self.tMat[ii, :, 2] = linAlg.calcNormal(
                V1=self.tMat[ii, :, 0], V2=self.tMat[ii, :, 1])
            # Y axis (force orthogonality with X and Z)
            self.tMat[ii, :, 1] = linAlg.calcNormal(
                V1=self.tMat[ii, :, 2], V2=self.tMat[ii, :, 0])
            # Positioning and voxel sizes
            self.sPos[ii, :] = sliceData.PlanePositionSequence[0].ImagePositionPatient
            self.voxSz[ii, 0:2] = sliceData.PixelMeasuresSequence[0].PixelSpacing
            self.voxSz[ii, 2] = sliceData.PixelMeasuresSequence[0].SliceThickness
            # Get data transformation parameters
            pixTrans = sliceData.PixelValueTransformationSequence[0]
            self.rInt[ii] = float(pixTrans.RescaleIntercept)
            self.rSlp[ii] = float(pixTrans.RescaleSlope)
            self.sSlp[ii] = sliceData[0x2005140f][0][0x2005100e].value
        # Get individual position coordinates
        posCoord = {}
        posNum = 0
        # Determine slices that have the same coordinates

        sPosCopy = self.sPos
        while len(sPosCopy > 0):
            posCoord[posNum] = sPosCopy[0,:]

            findIndices = np.where(
                np.all(self.sPos == posCoord[posNum], axis=1))[0]

            if posNum == 0:
                self.tVsPos = np.zeros(
                    shape=[len(findIndices), int(
                        len(self.sPos)/len(findIndices))],
                    dtype=np.uint16)

            self.tVsPos[:, posNum] = findIndices
            findIndices = np.where(~np.all(sPosCopy == posCoord[posNum], axis=1))[0]
            # findIndices = np.where(
            #     np.all(sPosCopy != posCoord[posNum], axis=1))[0]
            sPosCopy = sPosCopy[findIndices, :]
            posNum += 1

        # Store these variables
        self.tcN = posNum
        self.dtN = int(numSlices/posNum)
        print("     %d time steps." % self.dtN)
        print("     %d slice locations." % self.tcN)

        if self._posEnds is None:
            self.posEnds = self.tcN

    def ConvertToMhd(self, dt=-1,
                     outputDir=None, addTransformation=True,
                     sinlgeSlices=False, useCompression=True):
        if outputDir is None:
            outputDir = self.patientId

        outputDir = os.path.join(outputDir, "MhdFiles")
        # Make sure the output folder exists
        os.makedirs(outputDir, exist_ok=True)

        # Write the DICOM tags to a file
        tagsFilePath = os.path.join(outputDir, self.name + "_dicomTags.txt")
        with open(tagsFilePath, "w") as outText:
            outText.write(self._DicomTagsText)

        if useCompression:
            rawExt = ".zraw"
        else:
            rawExt = ".raw"

        transfInfo = open(os.path.join(outputDir, self.name + "_tInfo.txt"), "w")

        printTitle("Exporting .mhd data.")
        mhdDir = os.path.join(outputDir, self.name + "_MHDfiles")
        lnkDir = os.path.join(outputDir, self.name + "_MHDlinks")

        if os.path.exists(lnkDir):
            rmtree(lnkDir)

        os.makedirs(mhdDir, exist_ok=True)
        os.makedirs(lnkDir, exist_ok=True)

        if dt == -1:
            dtsRange = self.getDtsRange()
        else:
            dtsRange = [dt]
        posRange = self.getPosRange()
        dtsTrack = self.getDtsRangeTrack()

        for tt in dtsRange:
            # if tt<40:
            #     continue
            transfInfo.write("\n\ntt = %d" % tt)
            dataMatrix3D = np.zeros(
                shape=[self.tcN, self.dicomData.shape[1], self.dicomData.shape[2]])

            for pp in posRange:
                sIndex = self.tVsPos[tt,pp]
                dataMatrix3D[pp, :, :] = (
                    self.dicomData[sIndex, :, :]*self.rSlp[sIndex] + self.rInt[sIndex])/(self.rSlp[sIndex]*self.sSlp[sIndex])

            fstSliceInd = self.tVsPos[tt,0]
            filePath = os.path.join(
                mhdDir, self.name + '_DataAsMhd_%02d' % (tt))
            transfInfo.write("\n Rotation (using Paraview YXZ sequence):")
            transfInfo.write("\n    Rot_X = %f [deg]" % self.ParaviewAnglesDeg[0])
            transfInfo.write("\n    Rot_Y = %f [deg]" % self.ParaviewAnglesDeg[1])
            transfInfo.write("\n    Rot_Z = %f [deg]" % self.ParaviewAnglesDeg[2])
            # transfInfo.write(np.array2string(self.ParaviewAnglesDeg))
            transfInfo.write("\n Translation:")
            transfInfo.write("\n    " + np.array2string(self.sPos[fstSliceInd, :]))
            if addTransformation:
                mhdTmat = self.tMat[fstSliceInd, :, :].T.reshape(-1)
                mhdPvec = self.sPos[fstSliceInd, :]
            else:
                mhdTmat = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1])
                mhdPvec = np.zeros(3)

            convertDicomDataToFile(dataMatrix=dataMatrix3D,
                            dataOrigin=mhdPvec,
                            dataTransform=mhdTmat,
                             dataSpacing=self.voxSz[fstSliceInd, :],
                            fileName=filePath,
                            fVerbose=False)
            if tt in dtsTrack:
                linkPath = os.path.join(lnkDir,self.name + '_DataAsMhd_%02d' %(tt))
                try:
                    relative_symlink(target=filePath + ".mhd",
                                    destination=linkPath + ".mhd")
                    relative_symlink(target=filePath + rawExt,
                                    destination=linkPath + rawExt)
                except:
                    copyfile(src=filePath + ".mhd", dst=linkPath + ".mhd")
                    copyfile(src=filePath + rawExt, dst=linkPath + rawExt)
        transfInfo.close()
        print("     Exported %d .mhd files with 3D matrices." % len(dtsRange))

        if sinlgeSlices:
            dataMatrix3D = np.zeros(
                shape=[1, self.dicomData.shape[1], self.dicomData.shape[2]])
            for tt in dtsRange:
                for pp in posRange:
                    sIndex = self.tVsPos[tt, pp]
                    dataMatrix3D[0,:,:] = (self.dicomData[sIndex,:,:]*self.rSlp[sIndex] + self.rInt[sIndex])/(self.rSlp[sIndex]*self.sSlp[sIndex])
                    filePath = os.path.join(mhdDir,self.name + '_DataAsMhd_s%03d_%02d' %(pp,tt))
                    convertDicomDataToFile(dataMatrix=dataMatrix3D,
                                    dataOrigin=self.sPos[sIndex, :],
                                    dataTransform=self.tMat[sIndex,:, :].T.reshape(-1),
                                    dataSpacing=self.voxSz[sIndex, :],
                                    fileName=filePath,
                                    fVerbose=False)
                    if tt in dtsTrack:
                        linkPath = os.path.join(lnkDir,self.name + '_DataAsMhd_s%03d_%02d' %(pp,tt))
                        try:
                            relative_symlink(target=filePath + ".mhd",
                                            destination=linkPath + ".mhd")
                            relative_symlink(target=filePath + rawExt,
                                            destination=linkPath + rawExt)
                        except:
                            copyfile(src=filePath + ".mhd", dst=linkPath + ".mhd")
                            copyfile(src=filePath + rawExt, dst=linkPath + rawExt)

            print("     Exported %d slice .mhd files with 2D matrices for %d time steps." % (
                len(posRange), len(dtsRange)))

    # MV SPECIFIC
    # Annulus
    def takeTrackedPts_Annulus(self, trackedPts, sIndex):
        self.anPtsTrack[sIndex] = trackedPts
        self.anPtsLocal[sIndex] = self.trackedPointsToLocal(trackedPts)
        self.anPtsGlobal[sIndex] = self.localPointsToGlobal(points=self.anPtsLocal[sIndex],
                                                            sIndex=sIndex)

    # MV SPECIFIC
    def remTrackedPts_Annulus(self, sIndex):
        try:
            self.anPtsTrack.pop(sIndex)
            self.anPtsLocal.pop(sIndex)
            self.anPtsGlobal.pop(sIndex)
        except:
            pass

    # MV SPECIFIC
    def checkTrackedPts_Annulus(self, sIndex):
        if sIndex in self.anPtsTrack.keys():
            return True
        return False

    # Anterior Leaflet
    # MV SPECIFIC
    def takeTrackedPts_AntLeaf(self, trackedPts, sIndex):
        self.alPtsTrack[sIndex] = trackedPts
        self.alPtsLocal[sIndex] = self.trackedPointsToLocal(trackedPts)
        self.alPtsGlobal[sIndex] = self.localPointsToGlobal(points=self.alPtsLocal[sIndex],
                                                            sIndex=sIndex)

    # MV SPECIFIC
    def remTrackedPts_AntLeaf(self, sIndex):
        try:
            self.alPtsTrack.pop(sIndex)
            self.alPtsLocal.pop(sIndex)
            self.alPtsGlobal.pop(sIndex)
        except:
            pass

    # MV SPECIFIC
    def checkTrackedPts_AntLeaf(self, sIndex):
        if sIndex in self.alPtsTrack.keys():
            return True
        return False

    # Posterior Leaflet
    # MV SPECIFIC
    def takeTrackedPts_PosLeaf(self, trackedPts, sIndex):
        self.plPtsTrack[sIndex] = trackedPts
        self.plPtsLocal[sIndex] = self.trackedPointsToLocal(trackedPts)
        self.plPtsGlobal[sIndex] = self.localPointsToGlobal(points=self.plPtsLocal[sIndex],
                                                            sIndex=sIndex)

    # MV SPECIFIC
    def remTrackedPts_PosLeaf(self, sIndex):
        try:
            self.plPtsTrack.pop(sIndex)
            self.plPtsLocal.pop(sIndex)
            self.plPtsGlobal.pop(sIndex)
        except:
            pass

    # MV SPECIFIC
    def checkTrackedPts_PosLeaf(self, sIndex):
        if sIndex in self.plPtsTrack.keys():
            return True
        return False

    # Ventricle Apex
    # MV SPECIFIC
    def takeTrackedPts_Apex(self, trackedPts, sIndex):
        self.vaPtsTrack[sIndex] = trackedPts
        self.vaPtsLocal[sIndex] = self.trackedPointsToLocal(trackedPts)
        self.vaPtsGlobal[sIndex] = self.localPointsToGlobal(points=self.vaPtsLocal[sIndex],
                                                            sIndex=sIndex)

    # MV SPECIFIC
    def remTrackedPts_Apex(self, sIndex):
        try:
            self.vaPtsTrack.pop(sIndex)
            self.vaPtsLocal.pop(sIndex)
            self.vaPtsGlobal.pop(sIndex)
        except:
            pass

    # MV SPECIFIC
    def checkTrackedPts_Apex(self, sIndex):
        if sIndex in self.vaPtsTrack.keys():
            return True
        return False

    # Papillary Muscles
    # MV SPECIFIC
    def takeTrackedPts_PapMusc(self, trackedPts, sIndex):
        self.pmPtsTrack[sIndex] = trackedPts
        self.pmPtsLocal[sIndex] = self.trackedPointsToLocal(trackedPts)
        self.pmPtsGlobal[sIndex] = self.localPointsToGlobal(points=self.pmPtsLocal[sIndex],
                                                            sIndex=sIndex)

    # MV SPECIFIC
    def remTrackedPts_PapMusc(self, sIndex):
        try:
            self.pmPtsTrack.pop(sIndex)
            self.pmPtsLocal.pop(sIndex)
            self.pmPtsGlobal.pop(sIndex)
        except:
            pass

    # MV SPECIFIC
    def checkTrackedPts_PapMusc(self, sIndex):
        if sIndex in self.pmPtsTrack.keys():
            return True
        return False

    # MV SPECIFIC
    def organisePointsInTime(self):
        tMatInv = np.linalg.inv(self.GlobalTransfMat(0))
        # Start variables GLOBAL
        self.annulusGlo = {}
        self.allLeafGlo = {}
        self.antLeafGlo = {}
        self.posLeafGlo = {}
        self.ventApxGlo = {}
        self.ventPapGlo = {}
        # Start variables LOCAL
        self.annulusLoc = {}
        self.allLeafLoc = {}
        self.antLeafLoc = {}
        self.posLeafLoc = {}
        self.ventApxLoc = {}
        self.ventPapLoc = {}
        thePosRange = self.getPosRange()
        for tt in self.getDtsRangeTrack():
            # Start variables GLOBAL
            self.annulusGlo[tt] = None
            self.allLeafGlo[tt] = None
            self.antLeafGlo[tt] = None
            self.posLeafGlo[tt] = None
            self.ventApxGlo[tt] = None
            self.ventPapGlo[tt] = None
            # Start variables LOCAL
            self.annulusLoc[tt] = None
            self.allLeafLoc[tt] = None
            self.antLeafLoc[tt] = None
            self.posLeafLoc[tt] = None
            self.ventApxLoc[tt] = None
            self.ventPapLoc[tt] = None
            for pp in thePosRange:
                sIndex = self.tVsPos[tt, pp]

                # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
                # Annulus
                try:
                    # Prepare matrix for exporting ANNULUS
                    ptOut = np.empty(
                        shape=[self.anPtsGlobal[sIndex].shape[0], 5])
                    ptOut[:, 0:3] = self.anPtsGlobal[sIndex]
                    ptOut[:, 3] = pp
                    ptOut[:, 4] = 0
                    # Global coordinates points
                    if self.annulusGlo[tt] is None:
                        self.annulusGlo[tt] = ptOut
                    else:
                        self.annulusGlo[tt] = np.append(self.annulusGlo[tt], ptOut, axis=0)
                except:
                    pass

                if pp == thePosRange[-1]:
                    try:
                        self.annulusLoc[tt] = np.empty(shape=self.annulusGlo[tt].shape)
                        _, _, _, transfPts = linAlg.applyTransformation(xx=self.annulusGlo[tt][:,0],
                                                                        yy=self.annulusGlo[tt][:,1],
                                                                        zz=self.annulusGlo[tt][:,2],
                                                                        tMatrix=tMatInv)
                        self.annulusLoc[tt][:, 0:3] = transfPts
                        self.annulusLoc[tt][:, 3] = self.annulusGlo[tt][:,3]
                        self.annulusLoc[tt][:, 4] = self.annulusGlo[tt][:, 4]
                    except:
                        pass

                # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
                # Leaflets

                # Anterior
                try:
                    # Prepare matrix for exporting ANTERIOR LEAFLET
                    ptOut = np.empty(shape=[self.alPtsGlobal[sIndex].shape[0], 5])
                    ptOut[:, 0:3] = self.alPtsGlobal[sIndex]
                    ptOut[:, 3] = pp
                    ptOut[:, 4] = 1
                    # Global coordinates points
                    if self.antLeafGlo[tt] is None:
                        self.antLeafGlo[tt] = ptOut
                    else:
                        self.antLeafGlo[tt] = np.append(self.antLeafGlo[tt], ptOut, axis=0)

                    # Anterior -> All
                    ptOutAll = np.empty(shape=[ptOut.shape[0], 6])
                    ptOutAll[:, -1] = np.arange(ptOut.shape[0])
                    ptOutAll[:, 0:-1] = ptOut
                    ptOutAll[:, 4] = pp #self.posEnds + pp
                    if self.allLeafGlo[tt] is None:
                        self.allLeafGlo[tt] = ptOutAll
                    else:
                        self.allLeafGlo[tt] = np.append(self.allLeafGlo[tt], ptOutAll, axis=0)
                except:
                    pass

                # At the last pass, adjust the variable with local coordinates - ANTERIOR
                if pp == thePosRange[-1]:
                    try:
                        self.antLeafLoc[tt] = np.empty(shape=self.antLeafGlo[tt].shape)
                        _, _, _, transfPts = linAlg.applyTransformation(xx=self.antLeafGlo[tt][:,0],
                                                                        yy=self.antLeafGlo[tt][:,1],
                                                                        zz=self.antLeafGlo[tt][:,2],
                                                                        tMatrix=tMatInv)
                        self.antLeafLoc[tt][:, 0:3] = transfPts
                        self.antLeafLoc[tt][:, 3] = self.antLeafGlo[tt][:,3]
                        self.antLeafLoc[tt][:, 4] = self.antLeafGlo[tt][:,4]
                    except:
                        pass

                # Posterior
                try:
                    # Prepare matrix for exporting POSTERIOR LEAFLET
                    ptOut = np.empty(
                        shape=[self.plPtsGlobal[sIndex].shape[0], 5])
                    ptOut[:, 0:3] = self.plPtsGlobal[sIndex]
                    ptOut[:, 3] = pp
                    ptOut[:, 4] = 2
                    # Global coordinates points
                    if self.posLeafGlo[tt] is None:
                        self.posLeafGlo[tt] = ptOut
                    else:
                        self.posLeafGlo[tt] = np.append(self.posLeafGlo[tt], ptOut, axis=0)

                    # Posterior -> All
                    ptOutAll = np.empty(shape=[ptOut.shape[0], 6])
                    ptOutAll[:, -1] = np.arange(ptOut.shape[0])
                    ptOutAll[:, 0:-1] = ptOut
                    ptOutAll[:, 4] = -pp #2*(self.posEnds) - pp
                    if self.allLeafGlo[tt] is None:
                        self.allLeafGlo[tt] = ptOutAll
                    else:
                        self.allLeafGlo[tt] = np.append(self.allLeafGlo[tt], ptOutAll, axis=0)
                except:
                    pass

                # At the last pass, adjust the variable with local coordinates - POSTERIOR
                if pp == thePosRange[-1]:
                    try:
                        self.posLeafLoc[tt] = np.empty(shape=self.posLeafGlo[tt].shape)
                        _, _, _, transfPts = linAlg.applyTransformation(xx=self.posLeafGlo[tt][:,0],
                                                                        yy=self.posLeafGlo[tt][:,1],
                                                                        zz=self.posLeafGlo[tt][:,2],
                                                                        tMatrix=tMatInv)
                        self.posLeafLoc[tt][:, 0:3] = transfPts
                        self.posLeafLoc[tt][:, 3] = self.posLeafGlo[tt][:,3]
                        self.posLeafLoc[tt][:, 4] = self.posLeafGlo[tt][:,4]
                    except:
                        pass

                # At the last pass, adjust the variable with local coordinates - ALL
                if pp == thePosRange[-1]:
                    try:
                        self.allLeafLoc[tt] = np.empty(shape=self.allLeafGlo[tt].shape)
                        _, _, _, transfPts = linAlg.applyTransformation(xx=self.allLeafGlo[tt][:,0],
                                                                        yy=self.allLeafGlo[tt][:,1],
                                                                        zz=self.allLeafGlo[tt][:,2],
                                                                        tMatrix=tMatInv)
                        self.allLeafLoc[tt][:, 0:3] = transfPts
                        self.allLeafLoc[tt][:, 3] = self.allLeafGlo[tt][:,3]
                        self.allLeafLoc[tt][:, 4] = self.allLeafGlo[tt][:,4]
                    except:
                        pass
                # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

                # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
                # Ventricle apex
                try:
                    # Prepare matrix for exporting
                    ptOut = np.empty(
                        shape=[self.vaPtsGlobal[sIndex].shape[0], 5])
                    ptOut[:, 0:3] = self.vaPtsGlobal[sIndex]
                    ptOut[:, 3] = pp
                    ptOut[:, 4] = 3
                    # Global coordinates points
                    if self.ventApxGlo[tt] is None:
                        self.ventApxGlo[tt] = ptOut
                    else:
                        self.ventApxGlo[tt] = np.append(self.ventApxGlo[tt], ptOut, axis=0)
                except:
                    pass

                if pp == thePosRange[-1]:
                    try:
                        self.ventApxLoc[tt] = np.empty(shape=self.ventApxGlo[tt].shape)
                        _, _, _, transfPts = linAlg.applyTransformation(xx=self.ventApxGlo[tt][:,0],
                                                                        yy=self.ventApxGlo[tt][:,1],
                                                                        zz=self.ventApxGlo[tt][:,2],
                                                                        tMatrix=tMatInv)
                        self.ventApxLoc[tt][:, 0:3] = transfPts
                        self.ventApxLoc[tt][:, 3] = self.ventApxGlo[tt][:,3]
                        self.ventApxLoc[tt][:, 4] = self.ventApxGlo[tt][:,4]
                    except:
                        pass
                # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

                # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
                # Papillary muscles
                try:
                    # Prepare matrix for exporting
                    ptOut = np.empty(shape=[self.pmPtsGlobal[sIndex].shape[0], 5])
                    ptOut[:, 0:3] = self.pmPtsGlobal[sIndex]
                    ptOut[:, 3] = pp
                    ptOut[:, 4] = 4
                    # Global coordinates points
                    if self.ventPapGlo[tt] is None:
                        self.ventPapGlo[tt] = ptOut
                    else:
                        self.ventPapGlo[tt] = np.append(self.ventPapGlo[tt], ptOut, axis=0)
                except:
                    pass

                if pp == thePosRange[-1]:
                    try:
                        self.ventPapLoc[tt] = np.empty(shape=self.ventPapGlo[tt].shape)
                        _, _, _, transfPts = linAlg.applyTransformation(xx=self.ventPapGlo[tt][:,0],
                                                                        yy=self.ventPapGlo[tt][:,1],
                                                                        zz=self.ventPapGlo[tt][:,2],
                                                                        tMatrix=tMatInv)
                        self.ventPapLoc[tt][:, 0:3] = transfPts
                        self.ventPapLoc[tt][:, 3] = self.ventPapGlo[tt][:,3]
                        self.ventPapLoc[tt][:, 4] = self.ventPapGlo[tt][:,4]
                    except:
                        pass

            # Sort the variables containing all leaflet points by index
            self.allLeafGlo[tt] = self.allLeafGlo[tt][
                np.lexsort(
                    (
                        self.allLeafGlo[tt][:, -1],
                        self.allLeafGlo[tt][:, 4]
                    )
                ), :]
            self.allLeafLoc[tt] = self.allLeafLoc[tt][
                np.lexsort(
                    (
                        self.allLeafLoc[tt][:, -1],
                        self.allLeafLoc[tt][:, 4]
                    )
                ), :]
            # Get rid of the last column
            self.allLeafGlo[tt] = self.allLeafGlo[tt][:, :-1]
            self.allLeafLoc[tt] = self.allLeafLoc[tt][:, :-1]

            # Get rid of any unlikely duplicated rows (it has happened, I don know why)
            # GLOBAL
            if self.annulusGlo[tt] is not None:
                self.annulusGlo[tt] = self.annulusGlo[tt][~np.any(np.isnan(self.annulusGlo[tt]), axis=1), :]
                _, idx = np.unique(
                    self.annulusGlo[tt], axis=0, return_index=True)
                self.annulusGlo[tt] = self.annulusGlo[tt][np.sort(idx), :]
            if self.allLeafGlo[tt] is not None:
                self.allLeafGlo[tt] = self.allLeafGlo[tt][~np.any(np.isnan(self.allLeafGlo[tt]), axis=1), :]
                _, idx = np.unique(
                    self.allLeafGlo[tt], axis=0, return_index=True)
                self.allLeafGlo[tt] = self.allLeafGlo[tt][np.sort(idx), :]
            if self.antLeafGlo[tt] is not None:
                self.antLeafGlo[tt] = self.antLeafGlo[tt][~np.any(np.isnan(self.antLeafGlo[tt]), axis=1), :]
                _, idx = np.unique(
                    self.antLeafGlo[tt], axis=0, return_index=True)
                self.antLeafGlo[tt] = self.antLeafGlo[tt][np.sort(idx), :]
            if self.posLeafGlo[tt] is not None:
                self.posLeafGlo[tt] = self.posLeafGlo[tt][~np.any(np.isnan(self.posLeafGlo[tt]), axis=1), :]
                _, idx = np.unique(
                    self.posLeafGlo[tt], axis=0, return_index=True)
                self.posLeafGlo[tt] = self.posLeafGlo[tt][np.sort(idx), :]
            if self.ventApxGlo[tt] is not None:
                self.ventApxGlo[tt] = self.ventApxGlo[tt][~np.any(np.isnan(self.ventApxGlo[tt]), axis=1), :]
                _, idx = np.unique(
                    self.ventApxGlo[tt], axis=0, return_index=True)
                self.ventApxGlo[tt] = self.ventApxGlo[tt][np.sort(idx), :]
            if self.ventPapGlo[tt] is not None:
                self.ventPapGlo[tt] = self.ventPapGlo[tt][~np.any(np.isnan(self.ventPapGlo[tt]), axis=1), :]
                _, idx = np.unique(
                    self.ventPapGlo[tt], axis=0, return_index=True)
                self.ventPapGlo[tt] = self.ventPapGlo[tt][np.sort(idx), :]
            # LOCAL
            if self.annulusLoc[tt] is not None:
                self.annulusLoc[tt] = self.annulusLoc[tt][~np.any(np.isnan(self.annulusLoc[tt]), axis=1), :]
                _, idx = np.unique(
                    self.annulusLoc[tt], axis=0, return_index=True)
                self.annulusLoc[tt] = self.annulusLoc[tt][np.sort(idx), :]
            if self.allLeafLoc[tt] is not None:
                self.allLeafLoc[tt] = self.allLeafLoc[tt][~np.any(np.isnan(self.allLeafLoc[tt]), axis=1), :]
                _, idx = np.unique(
                    self.allLeafLoc[tt], axis=0, return_index=True)
                self.allLeafLoc[tt] = self.allLeafLoc[tt][np.sort(idx), :]
            if self.antLeafLoc[tt] is not None:
                self.antLeafLoc[tt] = self.antLeafLoc[tt][~np.any(np.isnan(self.antLeafLoc[tt]), axis=1), :]
                _, idx = np.unique(
                    self.antLeafLoc[tt], axis=0, return_index=True)
                self.antLeafLoc[tt] = self.antLeafLoc[tt][np.sort(idx), :]
            if self.posLeafLoc[tt] is not None:
                self.posLeafLoc[tt] = self.posLeafLoc[tt][~np.any(np.isnan(self.posLeafLoc[tt]), axis=1), :]
                _, idx = np.unique(
                    self.posLeafLoc[tt], axis=0, return_index=True)
                self.posLeafLoc[tt] = self.posLeafLoc[tt][np.sort(idx), :]
            if self.ventApxLoc[tt] is not None:
                self.ventApxLoc[tt] = self.ventApxLoc[tt][~np.any(np.isnan(self.ventApxLoc[tt]), axis=1), :]
                _, idx = np.unique(
                    self.ventApxLoc[tt], axis=0, return_index=True)
                self.ventApxLoc[tt] = self.ventApxLoc[tt][np.sort(idx), :]
            if self.ventPapLoc[tt] is not None:
                self.ventPapLoc[tt] = self.ventPapLoc[tt][~np.any(np.isnan(self.ventPapLoc[tt]), axis=1), :]
                _, idx = np.unique(
                    self.ventPapLoc[tt], axis=0, return_index=True)
                self.ventPapLoc[tt] = self.ventPapLoc[tt][np.sort(idx), :]

            # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #


    # MV SPECIFIC
    def exportTrackedPoints(self, outputDir=None, exportNonTransformed=False):
        # Create output folders
        if outputDir is None:
            outputDir = self.patientId
        outputDir = os.path.join(outputDir, "TrackedPoints")
        os.makedirs(outputDir, exist_ok=True)
        if exportNonTransformed:
            outputDirLoc = outputDir + "_NotTransformed"
            os.makedirs(outputDirLoc, exist_ok=True)
        # Sorte data
        self.organisePointsInTime()

        # Export files
        extraLabels = "sN,id"
        for tt in self.getDtsRangeTrack():
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
            # Annulus
            if self.annulusGlo[tt] is not None:
                # Get rid of any NaNs
                self.annulusGlo[tt] = self.annulusGlo[tt][~np.any(np.isnan(self.annulusGlo[tt]), axis=1), :]
                # Annulus
                fileName = os.path.join(
                    outputDir, 'MV_Points_Annulus_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.annulusGlo[tt],
                                  fileName=fileName, extraLabels=extraLabels)
            if exportNonTransformed and self.annulusLoc[tt] is not None:
                # Get rid of any NaNs
                self.annulusLoc[tt] = self.annulusLoc[tt][~np.any(np.isnan(self.annulusLoc[tt]), axis=1), :]
                # Annulus
                fileName = os.path.join(
                    outputDirLoc, 'LOC_MV_Points_Annulus_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.annulusLoc[tt],
                                  fileName=fileName, extraLabels=extraLabels)
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
            # Continuous Leaflet
            if self.allLeafGlo[tt] is not None:
                # Get rid of any NaNs
                self.allLeafGlo[tt] = self.allLeafGlo[tt][~np.any(np.isnan(self.allLeafGlo[tt]), axis=1)]
                # Anterior leaflet
                fileName = os.path.join(
                    outputDir, 'MV_Points_FULL_Leaf_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.allLeafGlo[tt],
                                fileName=fileName, extraLabels=extraLabels)
            if exportNonTransformed and self.allLeafLoc[tt] is not None:
                # Get rid of any NaNs
                self.allLeafLoc[tt] = self.allLeafLoc[tt][~np.any(np.isnan(self.allLeafLoc[tt]), axis=1), :]
                # Annulus
                fileName = os.path.join(
                    outputDirLoc, 'LOC_Points_FULL_Leaf_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.allLeafLoc[tt],
                                  fileName=fileName, extraLabels=extraLabels)
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
            # Anterior Leaflet
            if self.antLeafGlo[tt] is not None:
                # Get rid of any NaNs
                self.antLeafGlo[tt] = self.antLeafGlo[tt][~np.any(np.isnan(self.antLeafGlo[tt]), axis=1)]
                # Anterior leaflet
                fileName = os.path.join(
                    outputDir, 'MV_Points_AntLeaf_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.antLeafGlo[tt],
                                fileName=fileName, extraLabels=extraLabels)
            if exportNonTransformed and self.antLeafLoc[tt] is not None:
                # Get rid of any NaNs
                self.antLeafLoc[tt] = self.antLeafLoc[tt][~np.any(np.isnan(self.antLeafLoc[tt]), axis=1), :]
                # Annulus
                fileName = os.path.join(
                    outputDirLoc, 'LOC_MV_Points_AntLeaf_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.antLeafLoc[tt],
                                  fileName=fileName, extraLabels=extraLabels)
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
            # Posterior Leaflet
            if self.posLeafGlo[tt] is not None:
                # Get rid of any NaNs
                self.posLeafGlo[tt] = self.posLeafGlo[tt][~np.any(np.isnan(self.posLeafGlo[tt]), axis=1)]
                # Posterior leaflet
                fileName = os.path.join(
                    outputDir, 'MV_Points_PosLeaf_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.posLeafGlo[tt],
                                fileName=fileName, extraLabels=extraLabels)
            if exportNonTransformed and self.posLeafLoc[tt] is not None:
                # Get rid of any NaNs
                self.posLeafLoc[tt] = self.posLeafLoc[tt][~np.any(np.isnan(self.posLeafLoc[tt]), axis=1), :]
                # Annulus
                fileName = os.path.join(
                    outputDirLoc, 'LOC_MV_Points_PosLeaf_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.posLeafLoc[tt],
                                  fileName=fileName, extraLabels=extraLabels)
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
            # Ventricle apex
            if self.ventApxGlo[tt] is not None:
                # Get rid of any NaNs
                self.ventApxGlo[tt] = self.ventApxGlo[tt][~np.any(np.isnan(self.ventApxGlo[tt]), axis=1)]
                fileName = os.path.join(
                    outputDir, 'MV_Points_VApex_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.ventApxGlo[tt],
                                fileName=fileName, extraLabels=extraLabels)
            if exportNonTransformed and self.ventApxLoc[tt] is not None:
                # Get rid of any NaNs
                self.ventApxLoc[tt] = self.ventApxLoc[tt][~np.any(np.isnan(self.ventApxLoc[tt]), axis=1), :]
                # Annulus
                fileName = os.path.join(
                    outputDirLoc, 'LOC_MV_Points_VApex_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.ventApxLoc[tt],
                                  fileName=fileName, extraLabels=extraLabels)
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
            # Papillary muscles
            if self.ventPapGlo[tt] is not None:
                # Get rid of any NaNs
                self.ventPapGlo[tt] = self.ventPapGlo[tt][~np.any(np.isnan(self.ventPapGlo[tt]), axis=1)]
                fileName = os.path.join(
                    outputDir, 'MV_Points_PapMu_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.ventPapGlo[tt],
                                fileName=fileName, extraLabels=extraLabels)
            if exportNonTransformed and self.ventPapLoc[tt] is not None:
                # Get rid of any NaNs
                self.ventPapLoc[tt] = self.ventPapLoc[tt][~np.any(np.isnan(self.ventPapLoc[tt]), axis=1), :]
                # Annulus
                fileName = os.path.join(
                    outputDirLoc, 'LOC_MV_Points_PapMu_%02d' % (tt))
                exportPointsToCsv(pointCoords=self.ventPapLoc[tt],
                                  fileName=fileName, extraLabels=extraLabels)
            # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

# =============================================================================
# END
# =============================================================================
