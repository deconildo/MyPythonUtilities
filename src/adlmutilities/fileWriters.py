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
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Union
import json
from json import JSONEncoder
from .plottingTools import set_axes_equal
from .exceptions import *

# =============================================================================
# EXPORT THE VECTORS TO A .CSV AS A LOCAL C.S. FOR A 3D SVD RESULT IN SPACE
# =============================================================================
def exportCoordSysToCsv(p,v1,v2,v3,fileName,mult=0):
    '''
    Create an .csv file with the three SVD vectors located at the centre point.
    '''
    p1 = p+mult*v1
    p2 = p+mult*v2
    p3 = p+mult*v3
    dataOut = open(fileName + ".csv", "w+")
    dataOut.write("x,y,z,vx,vy,vz,v\n")
    dataOut.write("%0.8f,%0.8f,%0.8f,%0.8f,%0.8f,%0.8f,%d\n" % (p1[0],p1[1],p1[2],v1[0],v1[1],v1[2],1))
    dataOut.write("%0.8f,%0.8f,%0.8f,%0.8f,%0.8f,%0.8f,%d\n" % (p2[0],p2[1],p2[2],v2[0],v2[1],v2[2],2))
    dataOut.write("%0.8f,%0.8f,%0.8f,%0.8f,%0.8f,%0.8f,%d\n" % (p3[0],p3[1],p3[2],v3[0],v3[1],v3[2],3))
    dataOut.close()

    return 0

# =============================================================================
# EXPORT A SERIES OF POINT COORDINATES TO A .CSV FILE
# =============================================================================
def exportPointsToCsv(pointCoords, fileName: Union[Path, str],
                      precision=8, numType=None, separator=",", ext="csv",
                      addHeader=True, addPtCount=False, addSign=False,
                      headerString = "x,y,z", extraLabels=None, ):
    '''
    Export a matrix of point coordinates to a .csv file.

    INPUTS:
        pointCoords
            An array of dimensions Nx3 containing coordinates for N points.
        fileName
            The name (or path) to the output .csv file.
    OUTPUTS:
        None
    '''
    # Define the formatting for the data output
    if addSign:
        baseFlt = "%+0."
        baseInt = "%+d"
    else:
        baseFlt = "%0."
        baseInt = "%d"
    lineString = baseFlt + str(precision) + "f"
    for ii in range(1,pointCoords.shape[1]):
        if numType is not None and ii > 2:
            if numType[ii-3] == "d":
                lineString += separator + baseInt
            else:
                lineString += separator + baseFlt + str(precision) + numType[ii-3]
            continue
        lineString += separator + baseFlt + str(precision) + "f"
    lineString += "\n"
    # Define the header line text
    headerString = headerString.replace(",", separator)
    if not separator == " ":
        headerString = headerString.replace(" ", "")
    if pointCoords.shape[1] > 3:
        if extraLabels is None:
            for ii in range(3,pointCoords.shape[1]):
                headerString += separator + chr(65+ii-3)
        else:
            headerString += separator + extraLabels
    headerString += "\n"
    # Make sure directory exists
    if len(ext)>0:
        fileName = Path(fileName + "." + ext)
    else:
        fileName = Path(fileName)
    target_dir = fileName.parent
    target_dir.mkdir(exist_ok=True, parents=True)
    # Write file
    with open(fileName, "w+") as dataOut:
        if addHeader:
            dataOut.write(headerString)
        if addPtCount:
            dataOut.write("%d\n" % pointCoords.shape[0])
        dataOut.writelines([lineString % tuple(vv) for vv in pointCoords])

# =============================================================================
# EXPORT DICOM TAGS TO A TEXT FILE
# =============================================================================
def dicomTagsToFile(df, fileName, perTag=False):
    with open(fileName, "w") as dataOut:
        if perTag:
            for elem in df:
                dataOut.write(elem.__str__() + "\n")
        else:
            dataOut.write(df.__str__())

# =============================================================================
# FIX AN AX'S PROPERTIES TO LOOK GOOD
# =============================================================================
def applyAxSettings(ax, axTitle=None, isMainAxis=True,
                    xLabel="X", xLims=None, xTicks=None, logX=False,
                    yLabel="Y", yLims=None, yTicks=None, logY=False,
                    zLabel="Z", zLims=None, zTicks=None, logZ=False,
                    yLabelX=-0.1, zLabelX=-0.1, zLabelRot=90, threeD=False,
                    fontsize=10, bottomLabel=True,
                    majorGrid=True, majorGridAlpha=1,
                    minorGrid=True, minorGridAlpha=0.2,
                    eqAxes=False, adjZ=False, zoom=1,
                    addLeg=False, sortLeg=False, legCol=2, legLoc="best", legAlpha=None, legBb=(0,0,1,1)):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    # Apply settings
    if xLabel is not None:
        ax.set_xlabel(xLabel, loc="right",  fontsize=fontsize-1)
    if yLabel is not None:
        ax.set_ylabel(yLabel, loc="top",    fontsize=fontsize-1)
    if threeD:
        ax.zaxis.set_rotate_label(False)
        # ax.zaxis.set_label_coords(zLabelX, 1)
        ax.zaxis.labelpad = 0.01
        ax.set_zlabel(zLabel,  fontsize=fontsize, rotation=zLabelRot)
    if yLabelX is not None:
        ax.yaxis.set_label_coords(yLabelX, 1)
    if isMainAxis and majorGrid:
        ax.grid(which='major', color='#666666', linestyle='-', alpha=majorGridAlpha)
    if isMainAxis and minorGrid:
        ax.minorticks_on()
        ax.grid(which='minor', color='#999999', linestyle='-', alpha=minorGridAlpha)
    if isMainAxis and eqAxes and not threeD:
        ax.axis("equal")
    if isMainAxis and xLims is not None:
        ax.set_xlim(xLims)
    if isMainAxis and logX:
        ax.set_xscale('log')
        if xLims is not None:
            if xLims[1]<=0:
                xLims = None
            elif xLims[0]<=0:
                xLims = (1e-16, xLims[1])
    if logY:
        ax.set_yscale('log')
        if yLims is not None:
            if yLims[1]<=0:
                yLims = None
            elif yLims[0]<=0:
                yLims = (1e-16, yLims[1])
    if yLims is not None:
        ax.set_ylim(yLims)
    if isMainAxis and threeD and zLims is not None:
        ax.set_zlim(zLims)
    # if eqAxes:
    #     if threeD:
    #         set_axes_equal(ax, adjZ)
    #     else:
    #         ax.axis("equal")
    if isMainAxis and axTitle is not None:
        ax.set_title(axTitle, fontsize=fontsize)
    ax.tick_params(axis='both', which='major', labelsize=fontsize-1, labelbottom=bottomLabel)
    if isMainAxis and xTicks is not None:
        ax.set_xticks(xTicks)
    if yTicks is not None:
        ax.set_yticks(yTicks)
    if zTicks is not None:
        ax.set_zticks(zTicks)
    if isMainAxis and eqAxes and threeD:
        set_axes_equal(ax=ax, adjZ=adjZ, zoom=zoom)
    if addLeg:
        legObj = ax.legend(loc=legLoc, ncol=legCol, fontsize=fontsize-1, bbox_to_anchor=legBb, columnspacing=0.8)
        if sortLeg:
            handles, labels = ax.get_legend_handles_labels()
            idx = range(len(labels))
            idx = sorted( idx, key=lambda x : labels[x] )
            handles = [handles[ii] for ii in idx]
            labels = [labels[ii] for ii in idx]
            legObj = ax.legend(
                handles=handles, labels=labels,
                loc=legLoc, ncol=legCol, fontsize=fontsize-1, bbox_to_anchor=legBb, columnspacing=0.8
            )
        legObj.set_zorder(1000)
        if legAlpha is not None:
            legObj.get_frame().set_alpha(legAlpha)


# =============================================================================
# SAVE A FIGURE'S LEGEND, STANDARDISED
# =============================================================================
def figExportLegend(ax=None, fig=None,
                    figPath: Union[Path, str]="legend",
                    svPng=True, svPdf=True, svSvg=True, pad_inches=0.1,
                    transpBkg=False,
                    dpi=300, expand=[-5,-5,5,5]):
    if ax is None and fig is None:
        raise InputError("A figure or axis object must be provided.")
    elif ax is None:
        # Find the FIRST ax containing a legend
        for aa in fig.axes:
            if aa.get_legend() is not None:
                ax = aa
                break
        if ax is None:
            raise DataError("No legend was found in the axis objects.")
    else:
        # Get figure
        fig = ax.get_figure()
    # Get legend
    legObj = ax.get_legend()
    # Get old alpha
    oldAlpha = legObj.get_frame().get_alpha()
    # Set alpha to 1
    if transpBkg:
        legObj.get_frame().set_alpha(0)
    else:
        legObj.get_frame().set_alpha(1)
    # Get bbox
    bbox  = legObj.get_window_extent()
    bbox = bbox.from_extents(*(bbox.extents + np.array(expand)))
    bbox = bbox.transformed(fig.dpi_scale_trans.inverted())

    # Make sure targer directory exists
    figPath = Path(figPath + ".gen")
    figPath.parent.mkdir(exist_ok=True, parents=True)
    # Save
    if svPng:
        fig.savefig(figPath.with_suffix(".png"), format='png',
            bbox_inches=bbox, pad_inches=pad_inches, dpi=dpi)
    if svSvg:
        fig.savefig(figPath.with_suffix(".svg"), format='svg',
            bbox_inches=bbox, pad_inches=pad_inches)
    if svPdf:
        fig.savefig(figPath.with_suffix(".pdf"), format='pdf',
            bbox_inches=bbox, pad_inches=pad_inches)

    # Set alpha to original
    legObj.get_frame().set_alpha(oldAlpha)


# =============================================================================
# SAVE A FIGURE, STANDARDISED
# =============================================================================
def figAdjustAndSave(fig,
                     hSize=15, vSize=7.5, subPltAdj=True,
                     left=0.1, bottom=0.1, right=0.9, top=0.9, wspace=0.3, hspace=0.2,
                     pad_inches=0.1,
                     figPath: Union[Path, str]="figure",
                     svPng=True, svPdf=True, dpi=300, svSvg=True, svJpg=False,
                     saveMainFigure=True, saveSubplots=False, hideLegend=False,
                     transpBkg=False,
                     delXbox=(0,0), delYbox=(0,0), cropAxIndex=None,
                     close=True):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    # Adjust
    fig.set_size_inches(hSize, vSize)
    if subPltAdj:
        fig.subplots_adjust(left=left,
                            bottom=bottom,
                            right=right,
                            top=top,
                            wspace=wspace,
                            hspace=hspace)
    # Make sure targer directory exists
    figPath = Path(figPath + ".gen")
    figPath.parent.mkdir(exist_ok=True, parents=True)
    # Save
    if saveMainFigure:
        if svPng:
            fig.savefig(figPath.with_suffix(".png"), format='png', bbox_inches='tight', dpi=dpi, pad_inches=pad_inches, transparent=transpBkg)
        if svJpg:
            fig.savefig(figPath.with_suffix(".jpg"), format='jpg', bbox_inches='tight', dpi=dpi, pad_inches=pad_inches, transparent=transpBkg)
        if svSvg:
            fig.savefig(figPath.with_suffix(".svg"), format='svg', bbox_inches='tight', pad_inches=pad_inches, transparent=transpBkg)
        if svPdf:
            fig.savefig(figPath.with_suffix(".pdf"), format='pdf', bbox_inches='tight', pad_inches=pad_inches, transparent=transpBkg)
    # Save subplots
    if saveSubplots:
        for axI, ax in enumerate(fig.get_axes()):
            if cropAxIndex is not None and axI != cropAxIndex:
                continue
            if hideLegend and ax.get_legend() is not None:
                ax.get_legend().set_visible(False)
            axBbox = ax.get_tightbbox().transformed(fig.dpi_scale_trans.inverted())
            axBbox.x0 += delXbox[0]
            axBbox.x1 += delXbox[1]
            axBbox.y0 += delYbox[0]
            axBbox.y1 += delYbox[1]
            if len(fig.get_axes())==1 or cropAxIndex is not None:
                baseSuf = ""
            else:
                baseSuf = ".%02d" % axI
            if svPng:
                fig.savefig(figPath.with_suffix(baseSuf+".png"),
                            format='png', bbox_inches=axBbox, dpi=dpi,
                            pad_inches=pad_inches, transparent=transpBkg)
            if svSvg:
                fig.savefig(figPath.with_suffix(baseSuf+".svg"),
                            format='svg', bbox_inches=axBbox,
                            pad_inches=pad_inches, transparent=transpBkg)
            if svPdf:
                fig.savefig(figPath.with_suffix(baseSuf+".pdf"),
                            format='pdf', bbox_inches=axBbox,
                            pad_inches=pad_inches, transparent=transpBkg)
    # Close
    if close:
        plt.close(fig)

# =============================================================================
# USED FOR EXPORTING NUMPY ARRAYS TO .json FILES
# =============================================================================
class NumpyArrayEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return JSONEncoder.default(self, obj)

# =============================================================================
# DUMP DICTIONARIES TO .json
# =============================================================================
def myJsonDumper(data, fOut):
    with open(fOut,'w') as file:
        json.dump(data,file, cls=NumpyArrayEncoder, sort_keys=True, indent=4)

# =============================================================================
# END OF FILE
# =============================================================================
