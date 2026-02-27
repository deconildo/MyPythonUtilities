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
from pathlib import Path
from copy import deepcopy
# pyvista for PolyData utilities
import pyvista as pv
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Python package for importing and dealing with .stl files
# (https://numpy-stl.readthedocs.io/en/latest/)
import stl                                          # pip install numpy-stl
import pymeshlab
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
from .linAlg import calcNormal, applyTransformation
from .exceptions import *
from .misc import makeCoordinates

# =============================================================================
# GENERATE THE TEXT USED TO DEFINE A TRIANGLE IN AN STL
# =============================================================================
def getStlTriangleText(P1,P2,P3,N=None):
    '''
    This function outputs a triangle's definition in an asci .stl file.

    Inputs:
        P1,P2,P3
            Three point coordinate vectors of dimensions 3x1.
        N [OPTIONAL]
            A vector normal to the triangular surface.
    Outputs:
        tText
            A string describing the triangle to be used in an asci .stl file.
    '''
    if N is None:
        N = getNormalFromTrianglePoints(P1,P2,P3)
    tText = "   facet normal %0.8f %0.8f %0.8f\n" % tuple(N)
    tText += "      outer loop\n"
    tText += "         vertex %0.8f %0.8f %0.8f\n" % tuple(P1)
    tText += "         vertex %0.8f %0.8f %0.8f\n" % tuple(P2)
    tText += "         vertex %0.8f %0.8f %0.8f\n" % tuple(P3)
    tText += "      endloop\n"
    tText += "   endfacet\n"
    return tText

# =============================================================================
# FROM THREE POINT COORDINATES DEFINING A TRIANGLE, CALCULATE A NORMAL VECTOR
# =============================================================================
def getNormalFromTrianglePoints(P1,P2,P3):
    '''
    Given three point coordinates defining a triangle's edges, calculate the
    normal vector to the triangle surface.

    Inputs:
        P1,P2,P3
            Three point coordinate vectors of dimensions 3x1.
    Outputs:
        N
            A vector normal to the triangular surface.
    '''
    V1 = P2-P1
    V2 = P3-P1
    return calcNormal(V1,V2)

# =============================================================================
# EXPORT A SET OF POINTS FROM 3 2D ARRAYS AS AN .STL SURFACE
# =============================================================================
def exportStlSurf(xMat, yMat, zMat,
                  connectTP=False, connectLR=False,
                  ouputFile="output", surfaceName="SURF"):
    # Check if the connection inputs make sense
    # (only possible to close on columns OR rows, not both)
    if connectTP and connectLR:
        errStr = "The surface may only be closed on the top-bottom coordinates\n"
        errStr+= "OR the left-right coordinates of the matrices."
        raise InputError(errStr)

    # Start solid
    stlStr = ["solid \"%s\"\n" % surfaceName]

    # Add triangles
    for ii in range(xMat.shape[0]):
        for jj in range(xMat.shape[1]):
            # Close the surface in the "horizontal" direction of the matrix
            # (last and first ROWS)
            if connectTP and ii==xMat.shape[0]-1:
                # TA
                iA1 = ii
                jA1 = jj
                iA2 = 0
                jA2 = jj
                iA3 = ii
                jA3 = jj+1
                # TB
                iB1 = 0
                jB1 = jj+1
                iB2 = ii
                jB2 = jj+1
                iB3 = 0
                jB3 = jj
            # Close the surface in the "vertical" direction of the matrix
            # (last and first COLUMNS)
            elif connectLR and jj==xMat.shape[1]-1:
                # TA
                iA1 = ii
                jA1 = jj
                iA2 = ii+1
                jA2 = jj
                iA3 = ii
                jA3 = 0
                # TB
                iB1 = ii+1
                jB1 = 0
                iB2 = ii
                jB2 = 0
                iB3 = ii+1
                jB3 = jj
            # Open surface
            elif ii==xMat.shape[0]-1 or jj==xMat.shape[1]-1:
                continue
            # Regular internal triangles
            else:
                # TA
                iA1 = ii
                jA1 = jj
                iA2 = ii+1
                jA2 = jj
                iA3 = ii
                jA3 = jj+1
                # TB
                iB1 = ii+1
                jB1 = jj+1
                iB2 = ii
                jB2 = jj+1
                iB3 = ii+1
                jB3 = jj

            # Write the .stl using the coordinates from input matrices
            # TA
            stlStr.append(getStlTriangleText(
                np.array([
                    xMat[iA1,jA1], yMat[iA1,jA1], zMat[iA1,jA1]
                ]),
                np.array([
                    xMat[iA2,jA2], yMat[iA2,jA2], zMat[iA2,jA2]
                ]),
                np.array([
                    xMat[iA3,jA3], yMat[iA3,jA3], zMat[iA3,jA3]
                ]),
            ))
            # TB
            stlStr.append(getStlTriangleText(
                np.array([
                    xMat[iB1,jB1], yMat[iB1,jB1], zMat[iB1,jB1]
                ]),
                np.array([
                    xMat[iB2,jB2], yMat[iB2,jB2], zMat[iB2,jB2]
                ]),
                np.array([
                    xMat[iB3,jB3], yMat[iB3,jB3], zMat[iB3,jB3]
                ]),
            ))
    # Close solid
    stlStr.append("endsolid\n\n")

    # Make sure directory exists
    ouputFile = Path(ouputFile + ".stl")
    target_dir = ouputFile.parent
    target_dir.mkdir(exist_ok=True, parents=True)
    # Write file
    with open(ouputFile, "w") as dataOut:
        dataOut.writelines(stlStr)

# =============================================================================
# CREATE AN STL FILE FROM MANUALLY CREATED TRIANGLE COORDINATES
# =============================================================================
# WRITE THIS FUNCTION USING getStlTriangleText AND getNormalFromTrianglePoints

def oganise_stl(mesh, tolVal=1e-6):

    ### PART 1: POINTS AND THEIR CONNECTIVITY
    # Get all point coordinates
    allPoints = np.concatenate((mesh.v0,mesh.v1,mesh.v2),axis=0)
    # Initialise output variables
    stl_points = None
    points_con = np.empty(shape=mesh.normals.shape,dtype=np.uint)
    # Create temporary variables
    allPointIndices = np.arange(allPoints.shape[0])
    newPointIndex = -1
    # Iterate through all points and find overlapping
    for ii in range(allPoints.shape[0]):
        # Skip already processed points
        if allPointIndices[ii] < 0:
            continue
        # Store current point as NEW
        newPointIndex += 1
        if stl_points is None:
            stl_points = np.copy(allPoints[ii,:].reshape(1,3))
        else:
            stl_points = np.append(stl_points,allPoints[ii,:].reshape(1,3),axis=0)
        # Get indices of all existing points equal to current
        getIndices = np.where(np.all(np.abs(allPoints - allPoints[ii,:]) < tolVal,axis=1))[0]
        # Replace point values in variable as NaN
        allPoints[getIndices,:] = float('Inf')
        # Set the corresponding indices to a negative value
        allPointIndices[getIndices] = -1
        # Update the connectivity list with the correct point index
        for index in getIndices:
            points_con[np.where(points_con==index)] = newPointIndex

    ### PART 2: EDGES AND THEIR CONNECTIVITY
    # Initialise output variables
    stl_edgesC = np.empty(shape=mesh.normals.shape,dtype=np.uint)
    stl_edgePt = None
    # Iterate through all triangles
    for ii in range(points_con.shape[0]):
        # Get the triangle's edges
        edges = np.sort([[points_con[ii,0],points_con[ii,1]],
                         [points_con[ii,0],points_con[ii,2]],
                         [points_con[ii,1],points_con[ii,2]]])
        # Initialise the edge definition with the first pair
        if stl_edgePt is None:
            stl_edgePt = edges[0,:].reshape(1,2)
        # Go through the three edges
        for ee in range(3):
            findInd = np.where(np.all(stl_edgePt==edges[ee,:],axis=1))[0]
            if len(findInd)==0:
                stl_edgePt = np.append(stl_edgePt,edges[ee,:].reshape(1,2),axis=0)
                findInd = stl_edgePt.shape[0]-1
            else:
                findInd = findInd[0]
            #
            stl_edgesC[ii,ee] = findInd

    ### PART 3: FIND EDGES AND POINTS ON THE BORDERS OF THE STL
    # (this assumes there are not problems in the stl)
    # Find border edges and correspoinding points
    borderEdges = []
    borderPoints = []
    # This is a list of edges excluding the triangles used for capping the LAA
    for ii in range(stl_edgePt.shape[0]):
        # If the edge only appears in one triangle
        if np.sum(stl_edgesC==ii) == 1:
            borderEdges.append(ii)

            # Check the points on this edge
            for jj in range(2):
                if stl_edgePt[ii,jj] not in borderPoints:
                    borderPoints.append(stl_edgePt[ii,jj])

    return stl_points, points_con, stl_edgePt, stl_edgesC, borderPoints, borderEdges


def detect_cut_perimeter_pv(poly, P0, N0, tol=1e-6, no_parsing=True, return_area=False, debug=False):
    """Detect perimeter loops from a PyVista PolyData near a plane.

    Parameters
    - poly: pyvista.PolyData mesh
    - P0: point on plane (3,)
    - N0: plane normal (3,)
    - tol: distance tolerance from plane for selecting faces
    - return_area: if True also return polygon areas

    Returns
    - perimeters: list of numpy arrays shape (M,3) containing ordered loop points
    - areas (optional): list of floats (one per loop) computed from polygon vertices

    The algorithm:
    1. compute cell centers and cell normals
    2. select cells whose centers are within `tol` of the plane
    3. extract those cells and compute their boundary edges
    4. split boundary edges into connected loops and return ordered points
    """
    strOut = ""
    if not isinstance(poly, pv.PolyData):
        raise TypeError("poly must be a pyvista.PolyData")

    P0 = np.asarray(P0).reshape(3)
    N0 = np.asarray(N0).reshape(3)
    N0 = N0 / np.linalg.norm(N0)

    # Compute cell centers and normals
    poly_norm = poly.compute_normals(cell_normals=True, point_normals=False, inplace=False)
    centers = poly_norm.cell_centers().points

    # Distances from plane
    d = np.abs(np.dot(centers - P0, N0))
    sel_cells = np.where(d <= tol)[0]

    if sel_cells.size == 0:
        return ([] , []) if return_area else []

    sub = poly.extract_cells(sel_cells)
    # get boundary edges of selected region
    edges = sub.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                      manifold_edges=False, non_manifold_edges=False)
    if edges.n_points == 0:
        return ([] , []) if return_area else []

    # Split into connected loops
    loops = edges.split_bodies()
    if debug:
        strOut+=  "DEBUG: total number of points in all loops: %d\n" % edges.n_points
        strOut+=  "DEBUG: total number of loops found: %d\n" % len(loops)
        print("DEBUG: number of loops found:", len(loops))  # DEBUG
    perimeters = []
    areas = []

    def parse_lines_to_sequences(loop_pd: pv.PolyData, tolD=5e-3, debug=False):
        # loop_pd may be a PolyData (with .lines) or an UnstructuredGrid
        # (with .cells connectivity). Both contain vtk-style connectivity
        # arrays of the form [n0, i0, i1, ..., n1, j0, j1,...]. Handle both.
        pts = loop_pd.points
        seqs = []

        if debug:
            strOut =  "DEBUG: parsing loop with %d points and %d cells\n" % (loop_pd.n_points, loop_pd.n_cells)
            print("\nDEBUG: parsing loop with", loop_pd.n_points, "points and", loop_pd.n_cells, "cells")  # DEBUG
        # Prefer .lines when available
        lines = None
        if hasattr(loop_pd, 'lines') and getattr(loop_pd, 'lines') is not None and len(loop_pd.lines) > 0:
            if debug:
                strOut+=  "DEBUG: using .lines attribute with length %d\n" % len(loop_pd.lines)
                print("DEBUG: using .lines attribute with length", len(loop_pd.lines))  # DEBUG
            lines = np.asarray(loop_pd.lines, dtype=int)
        elif hasattr(loop_pd, 'cells') and loop_pd.n_cells > 0:
            # For UnstructuredGrid, cells contains the VTK cell connectivity
            # as a flat array: [npts_cell0, p0,p1,.., npts_cell1, ...]
            # We'll filter to include only cells that look like line/polylines
            try:
                cells = np.asarray(loop_pd.cells, dtype=int)
                # Build a list of per-cell connectivity arrays
                idx = 0
                parts = []
                for ci in range(loop_pd.n_cells):
                    npts = int(cells[idx])
                    if npts > 0:
                        part = cells[idx: idx + 1 + npts]
                        parts.append(part)
                        # if debug and len(parts)<=10:
                        #     print(f"DEBUG: cell {ci}, npts = {npts}, part = {part}")  # DEBUG
                    idx += 1 + npts
                if parts:
                    lines = np.concatenate(parts).astype(int)
                else:
                    lines = np.array([], dtype=int)
                if debug:
                    strOut+=  "DEBUG: using .cells attribute with total length %d\n" % len(lines)
                    print("DEBUG: using .cells attribute with total length", len(lines))  # DEBUG
                    # for ii in range(min(10, len(lines))):
                    #     print(f"DEBUG: lines[{ii}] = {lines[ii]}")  # DEBUG
            except Exception:
                lines = np.array([], dtype=int)
        else:
            if debug:
                strOut+=  "DEBUG: no .lines or .cells attribute found.\n"
                print("DEBUG: no .lines or .cells attribute found.")  # DEBUG
            lines = np.array([], dtype=int)

        if debug:
            strOut+=  "DEBUG: lines array length = %d\n" % len(lines)
            print("DEBUG: lines array length =", len(lines))  # DEBUG

        # Parse the vtk-style connectivity into sequences of point coords
        i = 0
        while i < len(lines):
            n = int(lines[i])
            if n <= 0:
                i += 1
                continue
            idxs = [int(lines[i + 1 + k]) for k in range(n)]
            seqs.append(np.asarray([pts[idx] for idx in idxs]))
            i += 1 + n
            if debug and i<20:
                strOut+= "=======================================\n"
                strOut+=  "DEBUG: parsing segment at index %d, n = %d\n" % (i, n)
                strOut+=  "DEBUG: lines segment = %s\n" % str(lines[i])
                strOut+=  "DEBUG: lines segment = %s\n" % str(lines[i:i+1+n])
                strOut+=  "DEBUG: idxs = %s\n" % str(idxs)
                strOut+=  "DEBUG: seq = %s\n" % str(seqs[-1])
                print(f"\nDEBUG: parsing segment at index {i}, n = {n}")  # DEBUG
                print(f"DEBUG: lines segment = {lines[i]}")  # DEBUG
                print(f"DEBUG: lines segment = {lines[i:i+1+n]}")  # DEBUG
                print(f"DEBUG: idxs = {idxs}")  # DEBUG
                print(f"DEBUG: seq = {seqs[-1]}")  # DEBUG

        verified_seqs = []
        num_seqs = len(seqs)
        if debug:
            strOut+=  "DEBUG: parsed %d sequences from lines\n" % num_seqs

        while seqs:

            loop = seqs.pop(0)
            minDist_V = 0
            while minDist_V < tolD:
                minDist_V = 1e12
                loop_merge_info = None
                for lI, loopI in enumerate(seqs):
                    firstToFirst = np.linalg.norm(loop[0] - loopI[0])
                    firstToLast = np.linalg.norm(loop[0] - loopI[-1])
                    lastToFirst = np.linalg.norm(loop[-1] - loopI[0])
                    lastToLast = np.linalg.norm(loop[-1] - loopI[-1])
                    dists_array = np.array([firstToFirst, firstToLast, lastToFirst, lastToLast])
                    if np.any(dists_array < tolD) and np.any(dists_array < minDist_V):
                        loop_merge_info = [lI, dists_array]
                        minDist_V = np.min(dists_array)

                if loop_merge_info is not None:
                    loopI = seqs.pop(loop_merge_info[0])
                    min_ind = np.argmin(loop_merge_info[1])
                    if min_ind == 0:  # firstToFirst
                        loop = np.vstack((loop, loopI[::-1]))
                    elif min_ind == 1:  # firstToLast
                        loop = np.vstack((loop, loopI))
                    elif min_ind == 2:  # lastToFirst
                        loop = np.vstack((loopI, loop))
                    elif min_ind == 3:  # lastToLast
                        loop = np.vstack((loopI[::-1], loop))

            verified_seqs.append(loop)

        if debug:
            strOut+=  "DEBUG: sequence shape = %s\n" % (str(verified_seqs[0].shape) if verified_seqs else "None")
            print("DEBUG: parsed", len(verified_seqs), "sequences from lines")  # DEBUG
            print("DEBUG: sequence shape =", verified_seqs[0].shape if verified_seqs else None)  # DEBUG
            return verified_seqs, strOut
        return verified_seqs
    # + + + END parse_lines_to_sequences + + +


    debug_all_pts = None
    for lI, loop in enumerate(loops):
        if debug:
            if debug_all_pts is None:
                debug_all_pts = loop.points.reshape(-1,3)
            else:
                debug_all_pts = np.append(debug_all_pts, loop.points.reshape(-1,3), axis=0)
            strOut+=  "\nDEBUG: processing loop %d with %d points\n" % (lI, loop.n_points)
            print(f"DEBUG: loop {lI} has {loop.n_points} points")  # DEBUG
            # continue
        if no_parsing:
            # Return all points in the loop as a single sequence
            perimeters.append(loop.points)
            if return_area:
                # compute polygon area via triangulated cross-sum
                v = loop.points
                # ensure closed
                if not np.allclose(v[0], v[-1]):
                    v = np.vstack([v, v[0]])
                cross_sum = np.sum(np.cross(v[:-1], v[1:]), axis=0)
                area = 0.5 * np.linalg.norm(cross_sum)
                areas.append(area)
            continue
        if debug and (lI < 1):
            seqs, debug_str = parse_lines_to_sequences(loop, debug=debugB)
            strOut+= debug_str
        else:
            seqs = parse_lines_to_sequences(loop, debug=debugB)
        for seq in seqs:
            # ensure closed loop for area computation
            if seq.shape[0] < 3:
                # if debugB:
                #     print(f"DEBUG: skipping sequence with less than 3 points (len={seq.shape[0]})")  # DEBUG
                continue
            perimeters.append(seq)
            if return_area:
                # compute polygon area via triangulated cross-sum
                v = seq
                # ensure closed
                if not np.allclose(v[0], v[-1]):
                    v = np.vstack([v, v[0]])
                cross_sum = np.sum(np.cross(v[:-1], v[1:]), axis=0)
                area = 0.5 * np.linalg.norm(cross_sum)
                areas.append(area)

    if debug:
        return perimeters, areas, strOut, debug_all_pts
        # return debug_all_pts
    if return_area:
        return perimeters, areas
    return perimeters

# =============================================================================
# ENHANCED STL CLASS
# =============================================================================
class enhanced_stl(object):
    _stl_points = None
    _stl_points_orig = None
    _t_Matrix = None
    _t_mesh = None
    _t_stl_points = None
    _updated_mesh = False
    _organised_mesh = False
    def __init__(self, pathStl=None, mesh=None, closedSurface=False, tolVal=1e-6, scaleF=1):
        # Check a valid stl is provided.
        if pathStl is None and mesh is None:
            raise InvalidInputStl("No input stl mesh provided.")
        if pathStl is not None:
            self.read_stl(pathStl)
        else:
            # Verify the mesh variable
            if not isinstance(mesh, stl.mesh.Mesh):
                raise InvalidInputStl("Provided mesh variable is invalid.")
            self.mesh = mesh

        self.tolVal = tolVal
        self.scaleF = scaleF

    def read_stl(self, pathStl):
        # Trye reading the mesh
        try:
            self.mesh = stl.mesh.Mesh.from_file(pathStl)
            self._updated_mesh = True
            self._organised_mesh = False
        except:
            raise InvalidInputStl("Provided path to .stl is invalid.")

    def isUpdated(self):
        return self._updated_mesh

    def isOrganised(self):
        return self._organised_mesh

    def organise_stl_points(self, runUpdate=True):
        ### PART 1: POINTS AND THEIR CONNECTIVITY
        # Get all point coordinates
        allPoints = np.concatenate((self.mesh.v0,self.mesh.v1,self.mesh.v2),axis=0)
        # Initialise output variables
        self._stL_numTri = self.mesh.normals.shape[0]
        self._points_con = np.empty(shape=self.mesh.normals.shape,dtype=np.uint)
        self._points_con[:,0] = np.arange(self._stL_numTri) + 0*self._stL_numTri
        self._points_con[:,1] = np.arange(self._stL_numTri) + 1*self._stL_numTri
        self._points_con[:,2] = np.arange(self._stL_numTri) + 2*self._stL_numTri
        # Create temporary variables
        allPointIndices = np.arange(allPoints.shape[0])
        newPointIndex = -1
        # Iterate through all points and find overlapping
        for ii in range(allPoints.shape[0]):
            # Skip already processed points
            if allPointIndices[ii] < 0:
                continue
            # Store current point as NEW
            newPointIndex += 1
            if self._stl_points is None:
                self._stl_points = np.copy(allPoints[ii,:].reshape(1,3))
            else:
                self._stl_points = np.append(self._stl_points,allPoints[ii,:].reshape(1,3),axis=0)
            # Get indices of all existing points equal to current
            getIndices = np.where(np.all(np.abs(allPoints - allPoints[ii,:]) < self.tolVal,axis=1))[0]
            # Replace point values in variable as NaN
            allPoints[getIndices,:] = float('Inf')
            # Set the corresponding indices to a negative value
            allPointIndices[getIndices] = -1
            # Update the connectivity list with the correct point index
            for index in getIndices:
                self._points_con[np.where(self._points_con==index)] = newPointIndex

        self._organised_mesh = True

        # Keep a backup of the original point coordinates
        if self._stl_points_orig is None:
            self._stl_points_orig = np.copy(self._stl_points)

        if runUpdate:
            self.update_stl_points()

    def update_stl_points(self, points=None, transf=False):
        if transf and self.t_Matrix is None:
            raise Exception("No transformed mesh object available")
        elif transf and points is None:
            raise Exception("No points provided")

        if not self.isOrganised():
            self.organise_stl_points(runUpdate=False)

        if transf:
            self._t_stl_points = points
            self._stl_points = applyTransformation(
                tMatrix=self.t_Matrix_I, points=self._t_stl_points, merOut=True
            )
        else:
            if points is not None:
                self._stl_points = points
            if self.t_Matrix is not None:
                self._t_stl_points = applyTransformation(
                    tMatrix=self.t_Matrix, points=self._stl_points, merOut=True
                )
        self._updated_mesh = False

    def update_stl_mesh(self):
        if self.isUpdated():
            return True

        for triI, triPts in enumerate(self._points_con):
            self.mesh.v0[triI, :] = self._stl_points[triPts[0], :]
            self.mesh.v1[triI, :] = self._stl_points[triPts[1], :]
            self.mesh.v2[triI, :] = self._stl_points[triPts[2], :]
            if self.t_mesh is not None:
                self.t_mesh.v0[triI, :] = self._t_stl_points[triPts[0], :]
                self.t_mesh.v1[triI, :] = self._t_stl_points[triPts[1], :]
                self.t_mesh.v2[triI, :] = self._t_stl_points[triPts[2], :]

        self.mesh.update_normals()
        if self.t_mesh is not None:
            self.t_mesh.update_normals()

        self._updated_mesh = True

        return True

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    @property
    def normals(self):
        return self.mesh.normals

    @property
    def number_of_tris(self):
        if not self.isOrganised():
            self.organise_stl_points()
        return self._stL_numTri

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    @property
    def stl_points(self):
        if not self.isOrganised():
            self.organise_stl_points()
        return self._stl_points

    @stl_points.setter
    def stl_points(self, points):
        self.update_stl_points(points=points, transf=False)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    @property
    def stl_points_0(self):
        if not self.isOrganised():
            self.organise_stl_points()
        return self._stl_points_orig

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    @property
    def stl_connectivity(self):
        if not self.isOrganised():
            self.organise_stl_points()
        return self._points_con

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    @property
    def stl_points_transformed(self):
        if self._t_stl_points is None and self.t_Matrix is not None:
            self.organise_stl_points()
        return self._t_stl_points

    @stl_points_transformed.setter
    def stl_points_transformed(self, points):
        self.update_stl_points(points=points, transf=True)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    @property
    def stl_points_transformed_0(self):
        if not self.isOrganised():
            self.organise_stl_points()
        return applyTransformation(tMatrix=self.t_Matrix, points=self._stl_points_orig, merOut=True)

    # def process_stl_data(self):
    #     stl_points, points_con, stl_edgePt, stl_edgesC, borderPoints, borderEdges = oganise_stl(mesh=self.mesh, tolVal=self.tolVal)

    #     self._stL_numTri = points_con.shape[0]
    #     self._stl_points = stl_points
    #     self._points_con = points_con
    #     self._stl_edgePt = stl_edgePt
    #     self._stl_edgesC = stl_edgesC
    #     self._borderPoints = borderPoints
    #     self._borderEdges = borderEdges

    def create_transformed_mesh(self, tMat):
        self.t_Matrix = tMat
        self.t_Matrix_I = np.linalg.inv(tMat)
        self.t_mesh = deepcopy(self.mesh)
        # self.update_stl_points()

    def get_normals(self):
        return self.normals

    def save_stl(self, filePath, transf=False):
        if transf and self.t_mesh is None:
            raise Exception("No transformed mesh object available")

        if not self.isUpdated():
            self.update_stl_mesh()

        if transf:
            self.t_mesh.save(filePath)
        else:
            self.mesh.save(filePath)


# Just a class for the mesh errors above
class InvalidInputStl(Exception):
    pass

# =============================================================================
# CREATE BOX STL
# =============================================================================
def stlBox(coordMin, coordMax, filePath, subdivisions=2, spacing=-1):
    if spacing > 0:
        subs = np.round((1/spacing)*(coordMax-coordMin)) #.astype(np.uint16)
    else:
        subs = np.array(subdivisions).flatten()
        if subs.size == 3:
            pass
        elif subs.size == 1:
            subs = subs*np.ones(3)
        else:
            raise InputError("Invalid 'subs' input.")

    # Let's make sure at least two points in each direction are used
    subs[subs<2] = 2

    vecs = [None, None, None]
    for ii in range(3):
        vecs[ii] = np.linspace(coordMin[ii], coordMax[ii], int(subs[ii]))

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # Face A (xy, N=(0,0,1))
    xPtsA, yPtsA = np.meshgrid(vecs[0], vecs[1])
    zPtsA = coordMax[2]*np.ones_like(xPtsA)
    # Indices
    ptIdsA = np.arange(subs[1]*subs[0]).reshape(xPtsA.shape).astype(np.uint64)
    # Points
    ptsOut = makeCoordinates(xPtsA,yPtsA,zPtsA)
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # Face B (xz', N=(0,1,0)) (First row is last of A)
    xPtsB, zPtsB = np.meshgrid(vecs[0], np.flip(vecs[2][:-1]))
    yPtsB = coordMax[1]*np.ones_like(xPtsB)
    # Indices
    ptIdsB = np.empty((int(subs[2]), int(subs[0]))).astype(np.uint64)
    ptIdsB[0,:] = ptIdsA[-1,:]
    ptIdsB[1:,:] = 1+ptIdsA.max() + np.arange((subs[2]-1)*subs[0]).reshape(xPtsB.shape)
    # Points
    ptsOut = np.append(
        ptsOut, makeCoordinates(xPtsB,yPtsB,zPtsB), axis=0
    )
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # Face C (xy', N=(0,0,-1)) (First row is last of B)
    xPtsC, yPtsC = np.meshgrid(vecs[0], np.flip(vecs[1][:-1]))
    zPtsC = coordMin[2]*np.ones_like(xPtsC)
    # Indices
    ptIdsC = np.empty((int(subs[1]), int(subs[0]))).astype(np.uint64)
    ptIdsC[0,:] = ptIdsB[-1,:]
    ptIdsC[1:,:] = 1+ptIdsB.max() + np.arange((subs[1]-1)*subs[0]).reshape(xPtsC.shape)
    # Points
    ptsOut = np.append(
        ptsOut, makeCoordinates(xPtsC,yPtsC,zPtsC), axis=0
    )
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # Face D (xz, N=(0,-1,)) (First row is last of C, Last row is first of A)
    xPtsD, zPtsD = np.meshgrid(vecs[0], vecs[2][1:-1])
    yPtsD = coordMin[1]*np.ones_like(xPtsD)
    # Indices
    ptIdsD = np.empty((int(subs[2]), int(subs[0]))).astype(np.uint64)
    ptIdsD[0,:] = ptIdsC[-1,:]
    ptIdsD[-1,:]= ptIdsA[0,:]
    ptIdsD[1:-1,:] = 1+ptIdsC.max() + np.arange((subs[2]-2)*subs[0]).reshape(xPtsD.shape)
    # Points
    ptsOut = np.append(
        ptsOut, makeCoordinates(xPtsD,yPtsD,zPtsD), axis=0
    )
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # Face E (zy, N=(-1,0,0)) SEE BELOW
    zPtsE, yPtsE = np.meshgrid(vecs[2][1:-1], vecs[1][1:-1])
    xPtsE = coordMin[0]*np.ones_like(zPtsE)
    # Indices
    ptIdsE = np.empty((int(subs[1]), int(subs[2]))).astype(np.uint64)
    # First row is first column of D
    ptIdsE[0,:] = ptIdsD[:,0]
    # Last row is first column of B, flipped
    ptIdsE[-1:,:] = np.flip(ptIdsB[:,0])
    # First column is first column of C, flipped
    ptIdsE[:,0] = np.flip(ptIdsC[:,0])
    # Last column is first column of A
    ptIdsE[:,-1] = ptIdsA[:,0]
    # then...
    ptIdsE[1:-1,1:-1] = 1+ptIdsD.max() + np.arange((subs[1]-2)*(subs[2]-2)).reshape(xPtsE.shape)
    # Points
    ptsOut = np.append(
        ptsOut, makeCoordinates(xPtsE,yPtsE,zPtsE), axis=0
    )
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # Face F (z'y, N=(1,0,0)) SEE BELOW
    zPtsF, yPtsF = np.meshgrid(np.flip(vecs[2][1:-1]), vecs[1][1:-1])
    xPtsF = coordMax[0]*np.ones_like(zPtsF)
    # Indices
    ptIdsF = np.empty((int(subs[1]), int(subs[2]))).astype(np.uint64)
    # First row is last column of D
    ptIdsF[0,:] = ptIdsD[:,-1]
    # Last row is last column of B, flipped
    ptIdsF[-1:,:] = np.flip(ptIdsB[:,-1])
    # First column is last column of A
    ptIdsF[:,0] = ptIdsA[:,-1]
    # Last column is last column of C, flipped
    ptIdsF[:,-1] = np.flip(ptIdsC[:,-1])
    # then...
    ptIdsF[1:-1,1:-1] = 1+ptIdsE.max() + np.arange((subs[1]-2)*(subs[2]-2)).reshape(xPtsE.shape)
    # Points
    ptsOut = np.append(
        ptsOut, makeCoordinates(xPtsF,yPtsF,zPtsF), axis=0
    )
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    faces = []
    for faceI in (ptIdsA, ptIdsB, ptIdsC, ptIdsD, ptIdsE, ptIdsF):
        iLen = faceI.shape[0]-1
        jLen = faceI.shape[1]-1

        for ii in range(iLen):
            for jj in range(jLen):
                faces.append([
                    faceI[ii  ,  jj  ],
                    faceI[ii  ,  jj+1],
                    faceI[ii+1,  jj  ],
                ])
                faces.append([
                    faceI[ii+1,  jj  ],
                    faceI[ii  ,  jj+1],
                    faceI[ii+1,  jj+1],
                ])

    faces = np.array(faces)


    meshlabMeshSet = pymeshlab.MeshSet()

    # create a new Mesh with the two arrays
    meshlabMesh = pymeshlab.Mesh(ptsOut, faces)
    # add the mesh to the MeshSet with the current name
    meshlabMeshSet.add_mesh(meshlabMesh, "boxOut")
    meshlabMeshSet.save_current_mesh(file_name=filePath)

# =============================================================================
# END OF FILE
# =============================================================================
