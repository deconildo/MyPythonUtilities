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
from .linAlg import linearFit
from .misc import findIndicesRange

# =============================================================================
# MAKE PYTHON (MATPLOTLIB) COLORMAP FROM PARAVIEW .JSON OUTPUT
# =============================================================================
def makeColormapFromParaview(jsonFilePath, cmapRes=256):
    # Import
    import json
    from matplotlib.colors import ListedColormap
    # Read .json
    rgba = np.ones(shape=[cmapRes, 4])
    jsonData = json.load(open(jsonFilePath))[0]
    colorData = jsonData["RGBPoints"]
    srcLen = int(len(colorData)/4)
    colorData = np.array(colorData).reshape([srcLen, 4])
    # Separate in x values and color data
    xSrc = colorData[:, 0]
    cSrc = colorData[:, 1:4]
    if srcLen != cmapRes:
        xVals = np.linspace(0, 1, cmapRes)
        for ii in range(srcLen-1):
            minX = xSrc[ii]
            maxX = xSrc[ii+1]
            minC = cSrc[ii, :]
            maxC = cSrc[ii+1, :]
            xInd = findIndicesRange(xVals, minX, maxX)
            if len(xVals[xInd]) > 0:
                rgba[xInd, 0] = linearFit(
                    minX, maxX, minC[0], maxC[0], xVals[xInd]).flatten()
                rgba[xInd, 1] = linearFit(
                    minX, maxX, minC[1], maxC[1], xVals[xInd]).flatten()
                rgba[xInd, 2] = linearFit(
                    minX, maxX, minC[2], maxC[2], xVals[xInd]).flatten()
    return ListedColormap(rgba)

# =============================================================================
# END OF FILE
# =============================================================================
