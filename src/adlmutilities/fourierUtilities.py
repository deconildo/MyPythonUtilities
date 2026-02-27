
"""
# These are function developed by me to perform several day to day tasks.
# They are part of the repository adlmutilities, available at the repository
# link below.
#   Author: André Da Luz Moreira
#   Date: 2025.02
#   Repository: https://github.com/deconildo/MyPythonUtilities.git
#   License: Affero-GPL-3.0-or-later
"""

import numpy as np
import scipy.fft as fft
from .misc import myCheckNumpyVar, checkPointList

def dftOnVerts(verts: np.ndarray, nCoeff=None,
               inputRect={"x":0, "y":0, "w":0, "h": 0 },
               useDistance=False, numIntPts=None, checkLoop=True,
               debug=False):
    checkPointList(verts, threeD=False)


    appendFirst = False
    if checkLoop:
        dist0toLast = np.sqrt( (verts[-1,0]-verts[0,0])**2 +
                                (verts[-1,1]-verts[0,1])**2 )
        if dist0toLast > 1e-8:
            if debug:
                print("Warning: When using distance-based parameterization, the input path should be closed (first and last points identical).")
                print("Distance between first and last point: %.6f" % dist0toLast)
            appendFirst = True

    if appendFirst:
        tempVerts = np.empty(shape=[verts.shape[0]+1, 2])
        tempVerts[:-1, :] = verts
        tempVerts[-1, :] = verts[0, :]
    else:
        tempVerts = np.copy(verts)
    tempVerts[:, 0] -= inputRect["x"]
    tempVerts[:, 1] -= inputRect["y"]

    mult_factor = None
    if useDistance:
        if numIntPts is None:
            numIntPts = tempVerts.shape[0]
        # New lengths array
        lengths = np.linspace(0, 1, tempVerts.shape[0], endpoint=True)
        # Calculate distances along the path
        segLengths = np.sqrt( (tempVerts[1:,0]-tempVerts[:-1,0])**2 +
                              (tempVerts[1:,1]-tempVerts[:-1,1])**2 )
        totalLength = segLengths.sum()
        cumLengths = np.zeros(shape=(tempVerts.shape[0],2))
        cumLengths[:,0] = lengths
        cumLengths[1:,1] = np.cumsum(segLengths)
        cumLengths[:,1] *= 1/totalLength

        # if numIntPts is None:
        #     numIntPts = tempVerts.shape[0]

        tempVerts[:, 0] = np.interp(lengths,
                                    cumLengths[:,1],
                                    tempVerts[:, 0])
        tempVerts[:, 1] = np.interp(lengths,
                                    cumLengths[:,1],
                                    tempVerts[:, 1])

        if appendFirst:
            orig_t = cumLengths[:-1,1]
        else:
            orig_t = cumLengths[:,1]
    else:
        lengths = np.arange(tempVerts.shape[0])
        if appendFirst:
            orig_t = lengths[:-1]
            mult_factor = (verts.shape[0])/(verts.shape[0]+1)
            # cumLengths = np.empty(shape=(verts.shape[0],2))
            # cumLengths[:,0] = np.linspace(0, verts.shape[0], verts.shape[0], endpoint=True)
            # cumLengths[:,1] = np.linspace(0 , tempVerts.shape[0], verts.shape[0], endpoint=True)
            # useDistance = True
        else:
            orig_t = lengths

    if nCoeff is None:
        nCoeff = verts.shape[0]//2


    coeffX = calcFourierCoeff(t=lengths, x=tempVerts[:, 0], N=nCoeff, debug=debug)
    coeffY = calcFourierCoeff(t=lengths, x=tempVerts[:, 1], N=nCoeff, debug=debug)

    return {"x": coeffX,
            "y": coeffY,
            "nCoeff": nCoeff,
            "distBased": useDistance,
            "lengths": lengths,
            "mult_factor": mult_factor,
            "orig_t": orig_t,
            "cumLengths": cumLengths if useDistance else None}

def calcFourierCoeff(t: np.ndarray, x: np.ndarray, N: int, debug=False):
    myCheckNumpyVar(t)
    myCheckNumpyVar(x, shape=t.shape)

    dt = t[1:] - t[:-1]
    totalT = t[-1] - t[0]
    invTotalT = 1/totalT
    groundFreq = 2*np.pi*invTotalT

    average = invTotalT*(x[:-1] * dt).sum()
    if debug:
        print("Total T:", totalT)
        print("Ground freq = %.6f [rad/s]" % groundFreq)
        print("Average value = %.6f" % average)
        print("Calculating %d harmonics..." % N)
        # print("Delta t array:", dt)

    coeffArr = [None for _ in range(N)]
    for nn in range(N):
        cosCoeff = 0
        sinCoeff = 0
        for ii in range(x.size-1):
            cosCoeff += x[ii] * dt[ii] * np.cos(nn*groundFreq*t[ii])
            sinCoeff += x[ii] * dt[ii] * np.sin(nn*groundFreq*t[ii])
        cosCoeff *= 2*invTotalT
        sinCoeff *= 2*invTotalT

        coeffArr[nn] = {"cos": cosCoeff,
                        "sin": sinCoeff,
                        "freq": nn*groundFreq}

    return {"groundFreq": groundFreq,
            "average": average,
            "coeff": coeffArr}



def coeffToCircleParams(coeff, debug=False):
    x = [None for _ in range(2*len(coeff["x"]["coeff"]))]
    y = [None for _ in range(2*len(coeff["x"]["coeff"]))]
    # xDebug = [None for _ in range(2*len(coeff["x"]["coeff"]))]
    # yDebug = [None for _ in range(2*len(coeff["x"]["coeff"]))]

    for nn in range(len(coeff["x"]["coeff"])):
        for coord, data, delPhi in zip(["x", "y"], [x, y], [0.0, 0.5*np.pi]):
            radCos = coeff[coord]["coeff"][nn]["cos"]
            radSin = coeff[coord]["coeff"][nn]["sin"]
            angSpdCos = -coeff[coord]["coeff"][nn]["freq"]
            angSpdSin = angSpdCos
            phaseCos = 0
            phaseSin = 0
            if radCos < 0:
                radCos *= -1
                phaseCos = np.pi
            if radSin < 0:
                radSin *= -1
                phaseSin = np.pi
            data[nn*2] =   {"radius": radCos,
                            "angleSpeed": angSpdCos,
                            "phase": phaseCos + delPhi}
            data[nn*2+1] = {"radius": radSin,
                            "angleSpeed": angSpdSin,
                            "phase": phaseSin + 0.5*np.pi + delPhi}

    return {"x": x, "y": y}


def calculatePoints(coeff, circlesParams, time, inputRect={"x":0, "y":0, "w":0, "h": 0 }, numCoeff=None, debug=False):
    if numCoeff is None:
        numCoeff = len(coeff["x"]["coeff"])

    if coeff["mult_factor"] is not None:
        time *= coeff["mult_factor"]
    if False and coeff["distBased"]:
        timeN = np.interp(time,
                         coeff["cumLengths"][:,0],
                         coeff["cumLengths"][:,1])
        if debug:
            print("Using distance-based time interpolation. time=%.12f / timeN=%.12f" % (time, timeN))
        time = timeN

    startPosX = {"x": coeff["x"]["average"],
                 "y": inputRect["y"]-0.5*inputRect["h"]}
    startPosY = {"x": inputRect["x"]-0.5*inputRect["w"],
                 "y": coeff["y"]["average"]}

    circlesX, linesX = circlesUpdate(ti=time,
                                     startPos=startPosX,
                                     circlesParams=circlesParams["x"],
                                     numCoeff=numCoeff)
    circlesY, linesY = circlesUpdate(ti=time,
                                     startPos=startPosY,
                                     circlesParams=circlesParams["y"],
                                     numCoeff=numCoeff)

    tipIndex = (numCoeff - 1)*2

    tipPosX = linesX[-1, :]
    tipPosY = linesY[-1, :]
    outputVerts = None

    return tipPosX[0], tipPosY[1]

def circlesUpdate(ti, startPos, circlesParams, numCoeff=None):
    if numCoeff is None:
        numCoeff = len(circlesParams)

    lines = np.empty(shape=[numCoeff+1, 2])
    lines[0, :] = [startPos["x"], startPos["y"]]
    circles = [None for _ in circlesParams]

    for cI, cP in enumerate(circlesParams):
        if cI >= numCoeff:
            break
        r = cP["radius"]
        circles[cI] = {"x": startPos["x"],
                       "y": startPos["y"],
                       "r": r}
        startPos["x"] += r*np.cos(cP["angleSpeed"]*ti + cP["phase"])
        startPos["y"] += r*np.sin(cP["angleSpeed"]*ti + cP["phase"])
        lines[cI+1, :] = [startPos["x"], startPos["y"]]

    return circles, lines


def dftComplexOnVerts(verts: np.ndarray, inputRect):
    vertsComplex = np.empty(shape=verts.shape[0], dtype=np.complex_)
    vertsComplex.real = verts[:,0] - inputRect["x"]
    vertsComplex.imag = verts[:,1] - inputRect["y"]

    sp = fft.fftshift(fft.fft(vertsComplex))
    freq = (2*np.pi/verts.shape[0])*fft.fftshift(fft.fftfreq(verts.shape[0]))

    return sp, freq

def coeffToCircleParamsComplex(coeff, freq, sortMag=True):
    param = np.empty(shape=[coeff.size, 3])
    # Magnitude [len]
    param[:, 0] = np.absolute(coeff)
    # Phase [rad]
    # param[:, 1] = np.arctan2(coeff.imag, coeff.real)
    param[:, 1] = np.angle(coeff)
    # Freq [rad/s]
    param[:, 2] = freq

    # Sort by magnitude?
    if sortMag:
        param = param[param[:, 0].argsort()]

    circlesParams = [None for _ in coeff]
    invLen = 1/coeff.size
    for ii, par in enumerate(param):
        circlesParams[ii] = {
            "radius":       invLen * par[0],
            "angleSpeed":   par[2],
            "phase":        par[1]
        }

    return circlesParams
