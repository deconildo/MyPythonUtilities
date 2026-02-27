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
from scipy.special import comb
import numpy as np
import os
import sys
import subprocess
import inspect
from platform import system
from pathlib import Path    # Used in relative_symlink
from typing import Union    # Used in relative_symlink
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Get information on available monitors
# (https://pypi.org/project/screeninfo/)
from screeninfo import get_monitors                 # pip install screeninfo
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
from .exceptions import *

# =============================================================================
# PATH TO PYTHON
# =============================================================================
def pythonPath():
    return os.path.abspath(sys.executable)

# =============================================================================
# INSTALL PACKAGE USING PIP
# =============================================================================
def pipInstall(pipArgs):
    theCommand = [pythonPath(),  "-m", "pip"]
    if not isinstance(pipArgs, (list, tuple)):
        pipArgs = (pipArgs)

    for pipA in pipArgs:
        theCommand.append(pipA)

    subprocess.call(theCommand)

# =============================================================================
# ROUTINE CHECKS OF NUMPY ARRAYS
# =============================================================================
class NpVarError(Exception):
    pass


def myCheckNumpyVar(V : np.ndarray,
                    shape : Union[tuple,list]=None,
                    size : int=None,
                    ndim : int=None,
                    square : bool =False,
                    raiseError : bool =True):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    if not isinstance(V, np.ndarray):
        if not raiseError:
            return False
        raise NpVarError("Not a numpy array.")
    if shape is not None and V.shape != shape:
        if not raiseError:
            return False
        raise NpVarError("Wrong numpy array shape.")
    if size is not None and V.size != size:
        if not raiseError:
            return False
        raise NpVarError("Wrong numpy array size.")
    if ndim is not None and V.ndim != ndim:
        if not raiseError:
            return False
        raise NpVarError("Wrong numpy array ndim.")
    if square and V.ndim > 1 and np.any(np.array(V.shape) != V.shape[0]):
        if not raiseError:
            return False
        raise NpVarError(
            "V is not square (.shape does not have all elements equal).")
    return True


def checkPointList(points: np.ndarray, threeD=True):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    myCheckNumpyVar(V=points, ndim=2)
    if threeD:
        nCol = 3
    else:
        nCol = 2
    if points.shape[1] != nCol:
        raise NpVarError(
            "points must be a Nx%d matrix containing point coordinates." % nCol)

# =============================================================================
# GIVEN X, Y, Z COORDINATES, CREATE A 2D MATRIX CONTAINING THE DATA
# =============================================================================
def makeCoordinates(xx : np.ndarray, yy : np.ndarray, zz : np.ndarray=None,
                    fourthColumn : bool=False, transpose : bool=True):
    '''
    Creates a matrix containing the point coordinates given as inputs.

    INPUTS:
        xx, yy, zz      : numpy arrays with identical dimensions
            X,Y,Z coordinates. z is optional.
        fourthColumn    : boolean [OPTIONAL]
            Boolean to define whether a 4th column filled with ones is added,
            used for transforming points with a 4x4 transformation matrix.
        transpose       : boolean [OPTIONAL]
            If False, the output is a matrix of dimensions 3xN or 4xN. If True,
            the output is Nx3 or Nx4.
    OUTPUTS:
        coordinates
            A matrix containing the point coordinates, according to inputs.
    '''
    # Verify xx and yy
    myCheckNumpyVar(V=xx)
    myCheckNumpyVar(V=yy, shape=xx.shape, size=xx.size, ndim=xx.ndim)
    if zz is None:
        coordinates = np.array([xx.flatten(), yy.flatten()])
    else:
        # Verify zz
        myCheckNumpyVar(V=zz, shape=xx.shape, size=xx.size, ndim=xx.ndim)
        # Create the 3xN array
        coordinates = np.array([xx.flatten(), yy.flatten(), zz.flatten()])
        # Make it 4xN if needed
        if fourthColumn:
            coordinates = np.append(coordinates, np.ones_like(xx).reshape(1,-1),axis=0)
    # Finalise and transpose if needed
    if transpose:
        return coordinates.T
    else:
        return coordinates

# =============================================================================
# DETERMINE THE VALUES WITHIN A SORTED ARRAY THAT LIE BETWEEN TWO VALUES
# =============================================================================
def findIndicesRange(inputVector, minV, maxV):
    '''
    Given a 1D vector, find the indices of entries within two given values.

    INPUTS:
        inputVector
            A 1D vector containing values.
        minV, maxV
            Minimum and maximum values to be found in inputVector.
    OUTPUTS:
        Indices
            The indices in inputVector containing values in desired range.
    '''
    return np.where(np.logical_and(inputVector>=minV, inputVector<=maxV))
# =============================================================================
# DETERMINE THE VALUES WITHIN A SORTED ARRAY THAT LIE BETWEEN TWO VALUES (0-2pi)
# =============================================================================
def findIndicesRangeCyl(inputVector, minV, maxV,debugF=False):
    '''
    Given a 1D vector, find the indices of entries within two given values,
    considering cylindrical coordinates (values in vector from 0 to 2pi).

    INPUTS:
        inputVector
            A 1D vector containing values between 0 and 2pi.
        minV, maxV
            Minimum and maximum values to be found in inputVector.
    OUTPUTS:
        Indices
            The indices in inputVector containing values in desired range.
    '''
    if inputVector.min()<0 or inputVector.max()>2*np.pi:
        print("     ERROR! inputVector must contain values between 0 and 2pi!")
        return "ERROR!"
    # Set the second value range in case minV or maxV are outside 0-2pi values
    if minV<0:                  # Case B
        minV_B = minV+2*np.pi
        maxV_B = 2*np.pi
        deltaV = -2*np.pi
    elif maxV>2*np.pi:          # Case C
        minV_B = 0
        maxV_B = maxV-2*np.pi
        deltaV = +2*np.pi
    else:                       # Case A
        minV_B = 2*np.pi
        maxV_B = 0
        deltaV = 0
    # minV_B = minV+2*np.pi if minV<0 else 2*np.pi
    # maxV_B = maxV-2*np.pi if maxV>2*np.pi else 0
    if maxV-minV>=2*np.pi:
        print("     ERROR! Problematic minV, maxV inputs!")
        print("     minV   = ",minV)
        print("     maxV   = ",maxV)
        print("     minV_B = ",minV_B)
        print("     maxV_B = ",maxV_B)
        print("          The ranges minV to maxV and minV_B to maxV_B cannot overlap!")
        return "ERROR!"

    rangeA = np.logical_and(inputVector>=minV, inputVector<=maxV)
    rangeB = np.logical_and(inputVector>=minV_B, inputVector<=maxV_B)
    rangeC = np.logical_or(rangeA, rangeB)

    correctedVector = rangeC*(rangeA*inputVector + rangeB*(inputVector+deltaV))
    if debugF:
        print("     minV   = ",minV)
        print("     maxV   = ",maxV)
        print("     minV_B = ",minV_B)
        print("     maxV_B = ",maxV_B)
        print("     rangeA = ",rangeA*inputVector)
        print("     rangeB = ",rangeB*(inputVector+deltaV))
        print("     rangeC = ",1*rangeC)
    return np.where(rangeC), correctedVector

# =============================================================================
# GET INFORMATION ON AVAILABLE MONITORS
# =============================================================================
def availableMonitors(doFigure=True):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    printTitle("THESE ARE THE AVAILABLE MONITORS:")
    for m in get_monitors():
        print(str(m))

# =============================================================================
# GET INFORMATION ON SELECTED MONITOR
# =============================================================================
def getMonitorInfo(monNum : int=0, verbose : bool=False):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    selectedMon = get_monitors()[monNum]
    if verbose:
        printTitle("SELECTED MONITOR:")
        print(str(selectedMon))
    monX = selectedMon.x
    if system() == "Darwin":
        monY = selectedMon.y-selectedMon.height
    else:
        monY = selectedMon.y
    monH = selectedMon.height
    monW = selectedMon.width
    return [monX, monY, monW, monH]

# =============================================================================
# NORMALISE A 2D IMAGE
# =============================================================================
def normImage(im : np.ndarray, minV : float=None, maxV : float=None):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    if minV is None:
        minV = im.min()
    if maxV is None:
        maxV = im.max()
    iN = (im-minV)/(maxV-minV)
    iN[iN<0] = 0
    iN[iN>1] = 1
    return iN


# =============================================================================
# SMOOTH STEP FUNCTION
# =============================================================================
def smoothstep(x : np.ndarray, x_min : float=0, x_max : float=1, N=1):
    """
    I AM NOT THE AUTHOR OF THIS FUNCTION. ALL I HAVE PROVIDED IS THE HEADER
    AND MINOR CHANGES AND COMMENTS.
    The code below was copied AS IS from
        https://stackoverflow.com/questions/45165452/how-to-implement-a-smooth-clamp-function-in-python

    This produces as smooth step function, with results in the range 0 to 1.

    S_n(x) =
    | 0                                                         , for x <= 0
    | x**(N+1)*sum_{k=0}^N[comb(N+k,k)*comb(2*N+1,N-k)*(-x)**k] , for 0 < x < 1
    | 1                                                         , for 1 <= 1

    Values between x_min and x_max will follow a smooth step curve which will
    depend on the value of N. For details refer to the Wikipedia article
        https://en.wikipedia.org/wiki/Smoothstep

    INPUTS:
        x               : numpy array
            Input array used for calculating the smooth step.
        x_min           : float
            Lower clipping threshold.
        x_max           : float
            Upper clipping threshold.
        N               : int
            Smooth step order.
    OUTPUTS:
        result          : numpy array, same dimensions as array n x
    """
    x = np.clip((x - x_min) / (x_max - x_min), 0, 1)

    result = 0
    for k in range(0, N + 1):
        result += comb(N + k, k) * comb(2 * N + 1, N - k) * (-x) ** k

    result *= x ** (N + 1)

    return result

# =============================================================================
# CREATE RELATIVE SYMBOLIC LINKS
# =============================================================================
def relative_symlink(target: Union[Path, str],
                     destination: Union[Path, str],
                     deleteFirst=False, fVerbose=False):
    """Create a symlink pointing to ``target`` from ``destination``.
    Args:
        target: The target of the symlink (the file/directory that is pointed to)
        destination: The location of the symlink itself.

    ADLM:
        I copied this function AS IS from https://gist.github.com/willprice/311faace6fb4f514376fa405d2220615#file-relative_symlink-py
        I only fixed a typo in the desctiption and added the verbose option.
    """
    target = Path(target)
    destination = Path(destination)
    target_dir = destination.parent
    target_dir.mkdir(exist_ok=True, parents=True)
    relative_source = os.path.relpath(target, target_dir)
    dir_fd = os.open(str(target_dir.absolute()), os.O_RDONLY)
    if deleteFirst and os.path.exists(destination):
        os.remove(destination)
    if fVerbose:
        print(f"{relative_source} -> {destination.name} in {target_dir}")
    try:
        os.symlink(relative_source, destination.name, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)

# =============================================================================
# Don't do anything
# =============================================================================
def doNothin(X=None):
    return X

# =============================================================================
# Apply a string specified function
# =============================================================================
# THESE LINES SHOULD BE DELETED. I COMMENTED THEM BECAUSE I'M NOT SURE IF
# THEY'RE USED SOMEWHERE.
# numpyFuncs = {
#     r"\sin":        "sin",
#     r"\cos":        "cos",
#     r"\tan":        "tan",
#     r"\arcsin":     "arcsin",
#     r"\arccos":     "arccos",
#     r"\arctan":     "arctan",
#     r"\sinh":        "sinh",
#     r"\cosh":        "cosh",
#     r"\tanh":        "tanh",
#     r"\arcsinh":     "arcsinh",
#     r"\arccosh":     "arccosh",
#     r"\arctanh":     "arctanh",
#     r"\pi":         "pi",
# }
numpyFuncLst = None

def customFunc(func, X=0, evalInd=None, evalFunc=True, inputVar='X'):
    """
    Used to perform a series of operations on an array X. The input can be
    either basic operations or a numpy function specified by name.

    Accepted inputs:

        func = "A+" or "+A" -> X+A
        func = "A-" or "-A" -> A-X or X-A
        func = "A*" or "*A" -> X*A
        func = "/A"         -> X/A
        func = "cos", X = 0 -> np.cos(0)

    Provided numpy functions must be able to accept only one input.

    If function is not found, return X.

    """
    # func = copy(func)
    if not isinstance(func, list):
        func = [func]
    # Start the index used for recursive calls
    if evalInd is None:
        evalInd = len(func)-1
    try:
        # Define the variable string
        # (can be from recursive call)
        if evalInd == 0:
            varStr = inputVar
        else:
            varStr = customFunc(func, X, evalInd=(evalInd-1), evalFunc=evalFunc, inputVar=inputVar)
        # The evaluated function
        f = func[evalInd]

        # If a funcation or constant from numpy are included, fix it
        f = f.replace('\\', 'np.')
        # Get the list with numpy math objects
        global numpyFuncLst
        if numpyFuncLst is None:
            numpyFuncLst = dir(np.math)
        # Check if any is used
        for npF in numpyFuncLst:
            npF = "np." + npF
            if npF in f:
                if isinstance(eval(npF), float):
                    pass
                elif varStr[0]=="(" and varStr[-1]==")":
                    f = f.replace(npF, npF+varStr)
                else:
                    f = f.replace(npF, npF+'('+varStr+')')

        # Check for basic operations first
        if f[:2]=="**":
            f = varStr+f
        elif f[-1]=="+" or f[-1]=="-":
            f = '(' + f + varStr + ')'
        elif f[0]=="+" or f[0]=="-":
            f = '(' + varStr + f + ')'
        elif f[-1]=="*" or f[-1]=="/":
            f += varStr
        elif f[0]=="*" or f[0]=="/":
            f = varStr+f

        if evalFunc and evalInd == len(func)-1:
            return eval(f)
        if not evalFunc:
            f = f.replace('np.', '\\')
        return f
    except:
        pass
    if evalFunc:
        return X
    return inputVar

# =============================================================================
# PRINT SPACER
# =============================================================================
def makeSpacer(leadBreak=False):
    spacerStr = " - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
    if leadBreak:
        spacerStr = "\n" + spacerStr
    return spacerStr + "\n"

def printSpacer(leadBreak=False):
    spacerStr = makeSpacer(leadBreak=leadBreak)
    print(spacerStr, end="")
    return spacerStr

# =============================================================================
# PRINT TITLE
# =============================================================================
def makeTitle(text, pad=" + + ", leadBreak=True):
    titleStr = makeSpacer(leadBreak=leadBreak)
    titleStr+= (pad + text.upper() + pad).center(66) + "\n"
    titleStr+= makeSpacer()
    return titleStr

def printTitle(text, pad=" + + ", leadBreak=True):
    titleStr = makeTitle(text=text, pad=pad, leadBreak=leadBreak)
    print(titleStr, end="")
    return titleStr

# =============================================================================
# PRINT SUB-TITLE
# =============================================================================
def makeSubTitle(text, leadBreak=True):
    subT = "    + " + text + "\n"
    if leadBreak:
        subT = "\n" + subT
    subT+= makeSpacer()
    return subT

def printSubTitle(text, leadBreak=True):
    subT = makeSubTitle(text=text, leadBreak=leadBreak)
    print(subT, end="")
    return subT

# =============================================================================
# PRINT MESSAGE
# =============================================================================
def makeMessage(text, leadBreak=True):
    msgStr = makeSpacer(leadBreak=leadBreak)
    msgStr+= "     " + text.lstrip() + "\n"
    msgStr+= makeSpacer()
    return msgStr

def printMessage(text, leadBreak=True):
    msgStr = makeMessage(text=text, leadBreak=leadBreak)
    print(msgStr, end="")
    return msgStr

# =============================================================================
# Get function and caller
# =============================================================================
def makeFuncAndCaller():
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    strOut = makeSpacer(leadBreak=True)
    # Get the stack variable
    stack = inspect.stack()
    # Determine the hyerarchy (for indentation)
    for si, ss in enumerate(stack):
        if ss[3] == "<module>":
            break
    spc = ("Fun. Lvl. %d" % (si-3)).center((si-2)*7, "_")
    # (si-3)*"+ + + "
    # Add information
    strOut+= "\n", spc, "     Running function: ", stack[1][3]
    strOut+= "\n", spc, "         Source: ", stack[1][1]
    strOut+= "\n", spc, "     Called from: ", stack[2][3]
    strOut+= " (line # ", stack[2][2]
    strOut+= "\n", spc, "         Source: ", stack[2][1]
    strOut+= ")\n\n"
    return strOut

def printFuncAndCaller():
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    print("\n")
    printSpacer()
    # Get the stack variable
    stack = inspect.stack()
    # Determine the hyerarchy (for indentation)
    for si, ss in enumerate(stack):
        if ss[3] == "<module>":
            break
    spc = ("Fun. Lvl. %d" % (si-3)).center((si-2)*7, "_")
    # (si-3)*"+ + + "
    # Print information
    print("\n", spc, "     Running function: ", stack[1][3],
          "\n", spc, "         Source: ", stack[1][1],
          "\n", spc, "     Called from: ", stack[2][3],
          " (line # ", stack[2][2],
          "\n", spc, "         Source: ", stack[2][1],
          ")\n")

# =============================================================================
# Print a warning
# =============================================================================
def makeWarning(warning: str):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    strOut = makeSpacer(leadBreak=True)
    strOut+= 5*" " + "WARNING: ", warning.lstrip() + "\n"
    strOut+= makeSpacer()
    return strOut

def printWarning(warning: str):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    strOut = makeWarning(warning=warning)
    print(strOut, end="")
    return strOut

# =============================================================================
# Get a list of class inheritances
# =============================================================================
def classLookup(cls, includeBase=True, deep=True):
    """
    TODO: Add documentation.
    Base code copied from https://stackoverflow.com/a/1401708 on 2023.10.31

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    if includeBase:
        c = [cls]
    else:
        c = []
    c.extend(list(cls.__bases__))

    if deep:
        for base in c:
            c.extend(classLookup(base, includeBase=False, deep=deep))
    # Get rid of any repeated entries
    outC = []
    for it in c:
        if it not in outC:
            outC.append(it)
    return outC


# =============================================================================
# Interpolate from grid to grid
# =============================================================================
def interpolateGridToGrid(tMat0, spc0, dat0,
                          tMat1, spc1):
    pass

# =============================================================================
# Given a standardised inputs dictionary, get values
# =============================================================================
def processScriptInputs(scriptArgs, inputVals):
    """"
    Inputs:
        scriptArgs [list]
            This is sys.argv from the script calling this function
        inputVals [dict]
            A dictionary with the following format:

            inputVals =
            {
                "varName" :
                {
                    "inpts": ["-s", "--long"],  -> The input identifiers
                    "value": -1,                -> Variable default value
                    "bool":  False,             -> Is it boolean
                }
            }

    Outputs:
        0 if succesful, 1 if failed.
    """

    for vI, vName in enumerate(inputVals):
        foundVar = False
        # Is it mandatory?
        if "mandatory" in inputVals[vName] and inputVals[vName]["mandatory"]:
            mandatory = True
        else:
            mandatory = False
        for ref in inputVals[vName]["inpts"]:
            if ref in scriptArgs:
                ind = np.where(np.array(scriptArgs)==ref)[0][0]
                if inputVals[vName]["bool"]:
                    inputVals[vName]["value"] = True
                else:
                    inputVals[vName]["value"] = scriptArgs[ind+1]
                foundVar = True
        if not foundVar and mandatory:
            raise InputError("No input provided for variable '%s'." % vName)

# =============================================================================
# END OF FILE
# =============================================================================
