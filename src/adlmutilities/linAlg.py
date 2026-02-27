"""
# These are function developed by me to perform several day to day tasks.
# They are part of the repository adlmutilities, available at the repository
# link below.
#   Author: André Da Luz Moreira
#   Date: 2025.02
#   Repository: https://github.com/deconildo/MyPythonUtilities.git
#   License: Affero-GPL-3.0-or-later
"""
"""
These are functions I have developed to speed up repeating tasks.

As the name says, they are (mostly) performing operations related to
linear algebra.

There is possibly a lot of room from improvement and these are potentialy
redundant and better implemented elsewhere.
"""
# =============================================================================
# Import packages, etc
# =============================================================================
import scipy.optimize as optimize
from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np
import sympy as syp
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
from .misc import customFunc
from .misc import myCheckNumpyVar, checkPointList, makeCoordinates
from .exceptions import *

# =============================================================================
# NORMALISE A GIVEN VECTOR
# =============================================================================
def normVector(V):
    '''
    Normalise a given vector.

    INPUTS:
        V       : numpy array, any dimension
            The array to be normalised (norm=1)
    OUTPUTS:
        Vnorm   : numpy array, same dimensions as V
            V normalised.
    '''
    return np.dot((1/np.linalg.norm(V)),V)

# =============================================================================
# DISTANCE BETWEEN TWO POINTS IN CYLINDRICAL COORDINATES
# =============================================================================
def distCartesian(p1, p2):
    """
    DESCRIPTION
        Calculate distances between Cartesian points.

    INPUTS:
        p1, p2  : numpy arrays or list of points - shape (N,3) or (N,2) or single point
            Points (or point lists) in Cartesian coordinates -> (x, y, z) or (x, y).
            Accepted forms:
                - two 3-element points (1D arrays)
                - two 2-element points (1D arrays)
                - one point and an array of points
                - two arrays of equal length
    OUTPUTS:
        dist    : numpy array or float
            Euclidean distances between corresponding rows of p1 and p2.
            Returns a scalar if both inputs are single points.
    """
    p1 = np.asarray(p1)
    p2 = np.asarray(p2)

    def _to_3col(arr):
        # Convert 1D or 2D arrays to shape (N,3), padding z=0 for 2-col inputs.
        arr = np.asarray(arr)
        if arr.ndim == 1:
            if arr.size == 2:
                return arr.reshape(1, 2)
            elif arr.size == 3:
                return arr.reshape(1, 3)
            else:
                raise ValueError("Point must have length 2 or 3.")
        if arr.ndim == 2:
            if arr.shape[1] == 3:
                return arr.reshape(-1, 3)
            if arr.shape[1] == 2:
                # z = np.zeros((arr.shape[0], 1), dtype=arr.dtype)
                # return np.hstack((arr, z))
                return arr.reshape(-1, 2)
        raise ValueError("Input must be shape (N,2), (N,3) or a single 2/3-element point.")

    p1c = _to_3col(p1)
    p2c = _to_3col(p2)

    if p1c.shape[1] != p2c.shape[1]:
        raise ValueError("p1 and p2 must have the same number of dimensions (2 or 3).")

    # # Broadcast single-point to match array length if needed
    # if p1c.shape[0] == 1 and p2c.shape[0] > 1:
    #     p1c = np.repeat(p1c, p2c.shape[0], axis=0)
    # elif p2c.shape[0] == 1 and p1c.shape[0] > 1:
    #     p2c = np.repeat(p2c, p1c.shape[0], axis=0)
    # elif p1c.shape[0] != p2c.shape[0]:
    #     raise ValueError("p1 and p2 must have the same number of points or one may be a single point.")

    dists = np.linalg.norm(p2c - p1c, axis=1)
    if dists.size == 1:
        return float(dists[0])
    return dists

# =============================================================================
# DISTANCE BETWEEN TWO POINTS IN CYLINDRICAL COORDINATES
# =============================================================================
def distCylindrical(p1, p2):
    """
    Compute distances between points given in cylindrical coordinates using
    the Law of Cosines to calculate the distance in rho/phi.

        d = (rho1**2 + rho2**2 - 2*rho1*rho2*cos(phi2-phi1) + (z2-z1)**2)**0.5

    INPUTS:
        p1, p2 : numpy arrays or lists with shape (N,3)
            Points in cylindrical coordinates -> (rho, phi, z)
            Accepted argument forms are similar to distCartesian.
    OUTPUTS:
        dist : numpy array
            Euclidean distances computed using the cylindrical coordinate law of cosines.
    """
    # Make sure p1 an p2 are arrays and shaped (N,3)
    p1 = np.array(p1).reshape(-1, 3)
    p2 = np.array(p2).reshape(-1, 3)
    # d**2
    distSq = (p1[:, 0]**2 + p2[:, 0]**2 -
              2*p1[:, 0]*p2[:, 0]*np.cos(p2[:, 1]-p1[:, 1]) +
              (p2[:, 2]-p1[:, 2])**2
              )
    # This is a safeguard. Negative values occurred when this was called by a
    # minimisation function
    if np.any(distSq<0):
        return np.nan*np.empty_like(distSq)
    return np.sqrt(distSq)

# =============================================================================
# DISTANCE BETWEEN TWO POINTS IN SPHERICAL COORDINATES
# =============================================================================
def distSpherical(p1, p2):
    """
    Compute distances between points given in spherical coordinates. Uses a
    tedious expansion of the relation in Cartesian coords.

    INPUTS:
        p1, p2 : numpy arrays or lists with shape (N,3)
            Points in spherical coords -> (r, phi, theta)
            Accepted argument forms are similar to distCartesian.
    OUTPUTS:
        dist : numpy array
            Euclidean distances computed via conversion/expansion in Cartesian coords.
    """
    # Make sure p1 an p2 are arrays and shaped (N,3)
    p1 = np.array(p1).reshape(-1, 3)
    p2 = np.array(p2).reshape(-1, 3)
    # d**2
    distSq = (
        p1[:, 0]**2 + p2[:, 0]**2 -
        2*p1[:, 0]*p2[:, 0]*(
            np.sin(p1[:, 2]) * np.sin(p2[:, 2]) * np.cos(p2[:, 1]-p1[:, 1]) +
            np.cos(p1[:, 2]) * np.cos(p2[:, 2])
        )
    )
    # This is a safeguard. Negative values occurred when this was called by a
    # minimisation function
    if np.any(distSq < 0):
        return np.nan*np.empty_like(distSq)
    return np.sqrt(distSq)

# =============================================================================
# THE DISTANCE FROM A POINT TO A PLANE (CARTESIAN)
# =============================================================================
def distancePointToPlane(planePt, planeNm, point, vecOut=False, fullOut=False):
    """
    Given a plane, described by a point and a normal vector, calculate the
    distance from a point to this plane.

    The output can optionally be a vector, or both a distance and a projection
    vectors

    INPUTS:
        planePt : numpy array, list, tuple... - size 3
            A point in the plane.
        planeNm : numpy array, list, tuple... - size 3
            The plane's normal vector.
        point   : numpy array, list, tuple... - size (N,3)
            The point(s) from which the distance to the plane will be calculated.
        vecOut  : bool
            If True, a distance vector is returned.
        fullOut : bool
            If vecOut and fullOut are True, a projection vector is returned.

    OUTPUT:
        dist    : numpy array - (N,1)
            The distance(s) from `point` to the plane.
        dVec    : numpy array - (N,3)
            The distance(s) from `point` to the plane in vector form.
        pVec    : numpy array - (N,3)
            The projection(s) of `point` to the plane in vector form.

    """
    # Let's be sure the normal has length 1
    planeNm = normVector(planeNm).reshape(1,3)
    # And let's make the rest of the variables arrays with correct dims
    planePt = np.array(planePt).reshape(1,3)
    point = np.array(point).reshape(-1,3)
    # A vector from the plane to the point
    vM = point-planePt
    # The distance from the plane to the point is the projection of vM
    # into the plane normal
    dValue = np.dot(vM, planeNm.T)
    if vecOut or fullOut:
        # The distance VECTOR from the plane to the point
        dVec = np.dot(dValue, planeNm)

        if fullOut:
            # Also return the projection of vM ON the plane
            return dVec, vM - dVec

        # Return the distance vector
        return dVec

    return dValue

# =============================================================================
# VECTOR PROJECTION ON PLANE (CARTESIAN)
# =============================================================================
def projectionOnPlane(planePt, planeNm, point):
    """
    Given a plane, described by a point and a normal vector, calculate
    projection of a point (or set of points) on this plane.

    INPUTS:
        planePt : array-like size 3
            A point in the plane.
        planeNm : array-like size 3
            The plane normal vector.
        point   : array-like shape (N,3)
            Points to be projected onto the plane.

    OUTPUT:
        pVec    : numpy array - (N,3)
            The projection(s) of `point` on the plane (world coordinates).
    """
    _, pVec = distancePointToPlane(planePt, planeNm, point, fullOut=True)

    return pVec

# =============================================================================
# NORMALISE FROM ZERO TO ONE (CLIPPING IF DESIRED)
# =============================================================================
def normZeroToOne(im, minV=None, maxV=None):
    """
    Originally created for normalising an image (2D array) to values ranging
    from 0 to 1. Works for any numpy array, list .

    INPUTS:
        im      : numpy array, any dimension
        minV    : float
            Mimimum value. Input values <= to minV will be assigned value 0.
        maxV    : float
            Maximum value. Input values >= to maxV will be assigned value 1.
    OUTPUTS:
        iN      : numpy array, same dimensions as im
            The normalised array with values from 0 to 1.
    """
    # Make sure we have a numpy array
    if not isinstance(im, np.ndarray):
        im = np.array(im)
    # Check min/max value variables
    if minV is None:
        minV = im.min()
    if maxV is None:
        maxV = im.max()
    # Normalise array
    iN = (im-minV)/(maxV-minV)
    iN[iN < 0] = 0
    iN[iN > 1] = 1

    return iN

# =============================================================================
# Get the dot product of points and a normalised vector
# =============================================================================
def myInnerProduct(points, V):
    """
    This is an alias to get the dot product in the right format.

    INPUTS:
        points      : numpy array, Nx3
            A Nx3 matrix containing point coordinates.
        V           : numpy array, size 3
            A vector used for the dot operation.
    OUTPUTS:
        result      : numpy array, shape (N,1)
            Dot product of each point row with V.
    """
    # Check points list
    checkPointList(points)
    # Check the multiplying vector
    myCheckNumpyVar(V=V, size=3)
    V = V.reshape(3,1)

    return np.dot(points,V)

# =============================================================================
# Angle between vectors
# =============================================================================
def vecsAngle(v1, v2):
    """
    Return the angle (in radians) between vectors v1 and v2.

    Normalizes inputs and computes arccos of dot product.

    INPUTS:
        v1, v2 : array-like of length 3
            Vectors to compute the angle between.
    OUTPUTS:
        angle  : float
            Angle in radians between v1 and v2 (0..pi).
    """
    v1Nrm = normVector(v1).flatten()
    v2Nrm = normVector(v2).flatten()

    return np.arccos(myInnerProduct(v1Nrm,v2Nrm))

# =============================================================================
# Project points on a vector
# =============================================================================
def projectOnVector(points,V):
    """
    Get the component of the points (or vectors) in a given direction.

    INPUTS:
        points : numpy array shape (N,3)
            Points or vectors to project.
        V      : array-like length 3
            Direction vector.
    OUTPUTS:
        projectedPoints : numpy array shape (N,3)
            Projection vectors of `points` onto direction `V`.
    """
    # Get the vector normalised
    V = normVector(V)
    # Calculate the projection on the vector direction
    projectedPoints = myInnerProduct(points,V)*V

    return projectedPoints

# =============================================================================
# PROJECT POINTS ON PLANE AND NORMAL
# =============================================================================
def projectPointsOnPlane(points,planeC,planeN):
    """
    Get the component of the points (or vectors) in a given plane.

    INPUTS:
        points : numpy array shape (N,3)
            Points (or vectors) to project.
        planeC : array-like length 3
            A point in the plane.
        planeN : array-like length 3
            Plane normal vector.
    OUTPUTS:
        projectedPoints : numpy array shape (N,3)
            Points projected onto the plane (same coordinate system).
    """
    # Subtract the centre point from coordinates
    centredPoints = points-planeC
    # Calculate the projection on the normal vector
    normalProjections = projectOnVector(centredPoints,planeN)
    # Calculate the projection on the plane (centred around the origin)
    projectedPoints = points - normalProjections

    return projectedPoints

# =============================================================================
# PERFORM SVD ON A SET OF POINTS TO GET A PLANE FIT
# =============================================================================
def svdOnPoints(points, nByThree=True, makeCartesian=False):
    """
    Get a centre point and three vectors characterising a local coordinate
    system from SVD.

    INPUTS:
        points : numpy array shape (N,3) or (3,N)
            Point set to perform SVD on.
        nByThree : bool
            If True, input is Nx3 (default); will be transposed to 3xN.
        makeCartesian : bool
            If True, ensure output vectors form a right-handed Cartesian basis.

    OUTPUTS:
        cP  : numpy array length 3
            Centroid of the points.
        v1, v2, v3 : numpy arrays length 3
            Left singular vectors (principal directions). v3 is surface normal.
        svals : singular values array from SVD.
    """
    # Make the point matrix 3xN
    # (This is required because I always use Nx3 matrices)
    if nByThree:
        points=points.T
    # Get the centre point as the mean coordinate
    centreP = np.mean(points, axis=1, keepdims=True)
    # subtract out the centroid and take the SVD
    svd = np.linalg.svd(points - centreP)
    # It turns out that v1, v2, and v3 are not necessarily a Cartesian
    # coordinate set, so we recalculate v3 to guarantee it (if required)
    v1 = svd[0][:, 0]
    v2 = svd[0][:, 1]
    v3 = svd[0][:, 2]
    if makeCartesian:
        v3 = calcNormal(v1, v2)
    # Return centre point and left singular vectors (left = svd[0])
    # (the corresponding left singular vector is the normal vector of the best-fitting plane)
    return centreP.flatten(), v1, v2, v3, svd[1]

# =============================================================================
# TRANSFORMATION VECTORS FROM TRANSFORMATION MATRIX
# =============================================================================
def transformationMatrixToVectors(tM):
    '''
    Extract the 3 vectors and the centre point from a transformation matrix.

    INPUTS:
        tM
            A transformation matrix to displace points to the local C.S.
            to global coordinates.
    OUTPUTS:
        v1,v2,v3
            Vectors in the X,Y,Z directions of the displaced C.S.
        cP
            The location of the displaced C.S.'s origin.
    '''
    # Extract the 3 vectors from tM
    v1 = tM[0:3,0]
    v2 = tM[0:3,1]
    v3 = tM[0:3,2]
    # Extract the centre point from tM
    cP = tM[0:3,3]
    return v1, v2, v3, cP

# =============================================================================
# TRANSFORMATION MATRIX FROM 3 (OR 4) VECTORS
# =============================================================================
def createTransformationMatrix(v1,v2,v3,cP=None,fourByFour=True):
    '''
    Create a 3x3 (or 4x4) transformation matrix from 3 vectors defining the
    axes of a displaced Cartesian coordinate system.

    INPUTS:
        v1,v2,v3 : array-like length 3
            Axis direction vectors for new coordinate system.
        cP       : array-like length 3, optional
            Origin of the displaced coordinate system.
        fourByFour : bool
            If True (default) return a 4x4 homogeneous transform, otherwise 3x3.

    OUTPUTS:
        tM : numpy array (4x4 or 3x3)
            Transformation matrix that maps local coords to global coords.
    '''
    if cP is not None or fourByFour:
        # Create tM - 4x4
        tM = np.eye(4)
        # If the cP is not given, just create a zero vector
        if cP is None:
            cP = np.zeros(3)
        # Assign the displacement to the 4th column of tM
        tM[0:3,3] = cP
    else:
        # Create tM - 3x3
        tM = np.zeros(shape=[3,3])
    # Assign the 3 vectors to tM
    tM[0:3,0] = v1
    tM[0:3,1] = v2
    tM[0:3,2] = v3

    return tM

# =============================================================================
# ADJUST ANGLE VALUES TO BE WITHIN A GIVEN RANGE
# =============================================================================
def restrictAngleRange(phi_in, phi_min=-np.pi, phi_max=np.pi, degres=False):
    # Define the value of a full rotation (degrees or radians)
    if degres:
        deltaAng = 360
    else:
        deltaAng = 2*np.pi
    # If we have a single value, fake an array for now
    if isinstance(phi_in, (int, float)):
        extractVal = True
        phi_in = [phi_in]
    else:
        extractVal = False
    # Make sure we have a numpy array
    phi_in = np.array(phi_in)
    # Correct the array
    while np.any(phi_in>phi_max) or np.any(phi_in<=phi_min):
        phi_in[phi_in<=phi_min] += deltaAng
        phi_in[phi_in> phi_max] -= deltaAng
    # Make it back to a value  if needed
    if extractVal:
        phi_in = phi_in[0]

    return phi_in

# =============================================================================
# ROTATION MATRIX FROM 3 ANGLES
# =============================================================================
def createRotationsMatrix(a1=0, a2=0, a3=0, cP=None,
                          degrees=False, fourByFour=True,
                          matSeq="ZYX"):
    '''
    Create a 3x3 (or 4x4) transformation matrix from 3 angles defining the
    rotations around the three cartesian axes. These are performed around the
    fixed coordinate system (Tait-Brian rotation) in a sequence.

    The default sequence of X, Y and Z is shown here as an example.

    In other words, the rotation matrix rM is

        rM = R_z(alpha) * R_y(beta) * R_x(gamma)

    If
        cos(gamma) = cX, sin(gamma) = sX ,
        cos(beta)  = cY, sin(beta)  = sY ,
        cos(alpha) = cZ, sin(alpha) = sZ ,

    then

        R_x = [[  1,   0,   0],
               [  0,  cX, -sX],
               [  0,  sX,  cX]] ,

        R_y = [[ cY,   0,  sY],
               [  0,   1,   0],
               [-sY,   0,  cY]] ,

        R_z = [[ cZ, -sZ,   0],
               [ sZ,  cZ,   0],
               [  0,   0,   1]] ,

    and

        rM = [[cY*cZ, -cX*sZ + cZ*sX*sY, cX*cZ*sY + sX*sZ],
              [cY*sZ,  cX*cZ + sX*sY*sZ, cX*sY*sZ - cZ*sX],
              [  -sY,             cY*sX,            cX*cY]] .

    Other combinations may be seen using symbolicRotationsMatrix().

    INPUTS:
        aX,aY,aZ [degrees or rad]
            Angles of rotation around the X,Y,Z directions.
            (Also referred to as gamma, beta and alpha, respectively)
        cP [OPTIONAL]
            A displacement vector for the C.S. origin.
            Set to zero if not provided.
        fourByFour [OPTIONAL]
            A boolean specifying if the output is a 4x4 or 3x3 matrix.
            In a 3x3 matrix cP is disregarded.
    OUTPUTS:
        tM
            A transformation matrix to rotate points using the given angles.
    '''
    # Check the matrix sequence is valid
    if not isinstance(matSeq, str) or len(matSeq)!=3:
        raise InputError(
            "The matrix multiplication input 'matSeq' must be a str of lenght 3 specifying the order multiplications. Example matSeq = 'ZYX'")
    # Make sure the rotation sequence uses capital letters
    matSeq = matSeq.upper()

    # Assemble an array with angles
    angVal = np.array([a1, a2, a3])

    # Convert to radians if needed
    if degrees:
        angVal = angVal*np.pi/180

    # Initialise a rotation matrix - 3x3
    rM = np.eye(3)

    # And for each angle, update it
    for aI, (axName, aVal) in enumerate(zip(matSeq, angVal)):
        if aVal==0:
            continue
        rM = np.matmul(
            rM,
            rotMatComponent(axName, aVal)
        )

    # Return [3x3] rotation matrix
    if not fourByFour:
        return rM

    # Create tM - 4x4
    tM = np.eye(4)
    # Add rM to it
    tM[0:3, 0:3] = rM
    # If the cP is given, assign it to the 4th column
    if cP is not None:
        tM[0:3,3] = cP

    # Return [4x4] transformation matrix
    return tM


def rotMatComponent(axis, ang, flipSine=False):
    """
    Returns a 3x3 matrix with a rotation 'ang' around 'axis'.

    INPUTS:
        axis : str
            One of 'X','Y','Z' (case-insensitive).
        ang  : float
            Rotation angle in radians.
        flipSine : bool
            If True, flip sign of sine term.
    OUTPUTS:
        rM : numpy array shape (3,3)
            Rotation matrix for the given axis and angle.
    """
    # The cosine and sine values of the given angle
    cc = np.cos(ang)
    ss = np.sin(ang)
    # Flip the sign of the sine value
    if flipSine:
        ss *= -1
    # Rotation based on axis
    if axis in ("X", "x"):
        return np.array([[1, 0, 0], [0, cc, -ss], [0, ss, cc]])
    elif axis in ("Y", "y"):
        return np.array([[cc, 0, ss], [0, 1, 0], [-ss, 0, cc]])
    elif axis in ("Z", "z"):
        return np.array([[cc, -ss, 0], [ss, cc, 0], [0, 0, 1]])
    else:
        raise InputError("The input axis must be a valid cartesian component (X, Y or Z)")


def rotMatComponent_symb(axis, ang=None, cc=None, ss=None, flipSine=False):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    if ang is not None:
        if isinstance(ang, (int, float)):
            cc = np.round(np.cos(ang), 15)
            ss = np.round(np.sin(ang), 15)
        else:
            cc = syp.cos(ang)
            ss = syp.sin(ang)
    elif cc is None or ss is None:
        raise InputError("A symbolic angle (ang) or a combination of symbolic sine and cosine (ss and cc) must be provided.")
    # Flip the sign of the sine value
    if flipSine:
        ss *= -1
    # Rotation based on axis
    if axis in ("X", "x"):
        return syp.Matrix([[1, 0, 0], [0, cc, -ss], [0, ss, cc]])
    elif axis in ("Y", "y"):
        return syp.Matrix([[cc, 0, ss], [0, 1, 0], [-ss, 0, cc]])
    elif axis in ("Z", "z"):
        return syp.Matrix([[cc, -ss, 0], [ss, cc, 0], [0, 0, 1]])
    else:
        raise InputError(
            "The input axis must be a valid cartesian component (X, Y or Z)")


def symbolicRotationsMatrix(matSeq="ZYX", forSol=False,
                            applyVal = [None, None, None],
                            revSeq=False, flipSine=False):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    # Check the matrix sequence is valid
    # if not isinstance(matSeq, str) or len(matSeq) != 3:
    if not isinstance(matSeq, str):
        raise InputError(
            "The matrix multiplication input 'matSeq' must be a str of lenght 3 specifying the order multiplications. Example matSeq = 'ZYX'")

    # Initialise the final matrix
    Rsym = None

    # Define variables
    if forSol:
        # Symbolic variables for each rotation
        if len(set(matSeq)) == len(matSeq):
            angleVars = syp.var(["a_%s" % i for i in matSeq])
        else:
            # angleVars = syp.var('a1:%d' % (len(matSeq)+1))
            angleVars = syp.var(["a_%d%s" % (ii, vv) for ii, vv in enumerate(matSeq)])
    else:
        # Define the cos/sin
        cosV = syp.var('c1:%d' % (len(matSeq)+1))
        sinV = syp.var('s1:%d' % (len(matSeq)+1))

    # Create the enumerator
    if revSeq:
        enumerator = reversed(list(enumerate(matSeq)))
    else:
        enumerator = enumerate(matSeq)

    # Calculate each rotation
    for ii, ax in enumerator:
        # The rotation matrix around the given axis
        if forSol:
            if applyVal[ii] is None:
                ang = angleVars[ii]
            else:
                ang = applyVal[ii]
            rA = rotMatComponent_symb(
                ang=ang, axis=ax, flipSine=flipSine)
        else:
            rA = rotMatComponent_symb(
                cc=cosV[ii], ss=sinV[ii], axis=ax, flipSine=flipSine)
        # The final rotation matrix
        if Rsym is None:
            Rsym = rA
        else:
            Rsym *= rA

    # The simbolyc final rotation matrix
    if forSol:
        return Rsym, angleVars
    return Rsym



def findAnglesFromRotMat(rM=None, matSeq="ZYX", degrees=False, intrinsic=False, twoSols=False,
                         flipV=False, flipSine=False):
    """
    Decompose a rotation matrix into its corresponding rotation angles according to a specified axis sequence.

    Given a 3x3 rotation matrix `rM`, this function computes the rotation angles that, when applied in the order specified by `matSeq`,
    would produce the input matrix. The decomposition can be performed for intrinsic or extrinsic rotations, and the angles can be returned
    in degrees or radians. Optionally, the function can attempt to return both possible solutions for the angles.

    Parameters
    ----------
    rM : numpy.ndarray, shape (3, 3)
        The rotation matrix to decompose.
    matSeq : str, default "ZYX"
        A string of length 3 specifying the order of rotation axes (e.g., "ZYX" for Z, then Y, then X).
    degrees : bool, default False
        If True, return angles in degrees. If False, return angles in radians.
    intrinsic : bool, default False
        If True, use intrinsic (rotating axes) rotations. If False, use extrinsic (fixed axes) rotations.
    twoSols : bool, default False
        If True, attempt to return both possible solutions for the angles. If False, return only one solution.
    flipV : bool, default False
        If True, flip the sign of the returned angles (useful for certain conventions).
    flipSine : bool, default False
        If True, flip the sign of the sine terms in the decomposition (useful for certain conventions).

    Returns
    -------
    angles : numpy.ndarray, shape (3,) or (3, 2)
        The rotation angles corresponding to the input matrix and axis sequence. If `twoSols` is True, returns both solutions as a (3, 2) array.
    sepVars : numpy.ndarray, shape (3, 3)
        Array containing symbolic separation of variables for each matrix element (for advanced use).
    numVars : numpy.ndarray, shape (3, 3)
        Array containing the number of variables in each matrix element (for advanced use).
    eqMults : numpy.ndarray, shape (3, 3)
        Array containing equation multipliers for each matrix element (for advanced use).

    Notes
    -----
    - The function currently returns only one of two possible solutions for the angles unless `twoSols` is set to True.
    - The decomposition assumes the input matrix is a valid rotation matrix. Numerical rounding is applied to mitigate floating-point errors.
    - The function is intended for use with 3D rotation matrices and may not generalize to higher dimensions.
    - For certain axis sequences or edge cases (e.g., gimbal lock), the returned angles may be ambiguous or undefined.
    """
    """
    TODO: Right now this only returns one of two solutions. There is always an
    independent term in the transformation matrix
    """
    rM_vals = np.round(rM, 15)
    # Initialise the solution matrix and other variables
    solMat = np.empty((3,2))*np.nan
    sepVars = np.empty((3,3),dtype=list)
    numVars = np.empty((3,3),dtype=int)
    eqMults = np.ones((3,3))

    # Symbolic version of the Rotation Matrix
    rMsym, angleVars = symbolicRotationsMatrix(
        matSeq=matSeq, forSol=True, revSeq=intrinsic, flipSine=flipSine)
    angleVars = np.array(angleVars)
    # Symbolic sine and cosines of the angle variables
    trigFuncs = np.array([[syp.sin(aV), syp.cos(aV)] for aV in angleVars])

    # For each matrix element, find how many variables it contains
    for ii in range(3):
        for jj in range(3):
            vv = rMsym[ii,jj]
            numVars[ii,jj] = len(vv.free_symbols)
            sepVars[ii,jj] = [ss for ss in vv.free_symbols]
            # Also find the items that are multiplied by -1
            if str(rMsym[ii,jj])[0] == "-" and len(str(rMsym[ii,jj]))<25:
                eqMults[ii,jj] = -1

    # Find the "lonely" variable (matrix term with only one variable)
    # Where in the matrix
    indVar1 = np.where(numVars==1)
    # Which variable is it? (name)
    v1 = sepVars[indVar1][0][0]
    # Which variable is it? (index)
    indSol1 = np.where(angleVars==v1)[0]
    # Find the solutions (symbolic solver)
    sols1 = syp.solve(rMsym[indVar1][0]-rM_vals[indVar1], v1)
    # Store them
    solMat[indSol1, 0] = float(sols1[0][0])
    # In case one sol is found
    if len(sols1)==1:
        methodA = False
    else:
        # Make second value between -pi and pi
        solVal2 = restrictAngleRange(float(sols1[1][0]))

        # And only use it in case it's different (0 is the same as 2pi, etc.)
        if solMat[indSol1, 0]==solVal2:
            methodA = False
        else:
            solMat[indSol1, 1] = solVal2
            methodA = True

    # The 2nd and 3rd solutions
    # Their indices in the solution matrix
    indSl23 = np.where(np.isnan(solMat[:,0]))[0]
    # Their names
    varNm23 = np.array([angleVars[indSl23[0]], angleVars[indSl23[1]]])
    # Exact solution
    if methodA:
        # Initialise a variable to store where their sine and cosine instances are
        indEq23 = np.empty((2,2,2), dtype=int)
        # This is to store the denominator in thes (0 is sine, 1 cosine)
        indDn23 = np.empty((2,2), dtype=int)

        # Go though terms in the rotation matrix where two variables occur
        for indVar in np.array(np.where(numVars==2)).T:
            # For each of the two variables in the terms
            for vv in sepVars[indVar[0], indVar[1]]:
                # Check if one is the 2nd and 3rd angles
                findVV = np.where(varNm23==vv)[0]
                # If so...
                for ii in findVV:
                    # Find if will be divided by the sine or cosine of v1
                    if str(trigFuncs[indSol1, 0][0]) in str(rMsym[indVar[0],indVar[1]]):
                        dnInd = 0
                    else:
                        dnInd = 1
                    # And find if it's a sine or cosine instance of vv
                    if str(syp.sin(vv)) in str(rMsym[indVar[0],indVar[1]]):
                        indEq23[ii, 0, :] = indVar
                        indDn23[ii, 0] = dnInd
                    else:
                        indEq23[ii, 1, :] = indVar
                        indDn23[ii, 1] = dnInd

        # Finally we solve for v2 and v3
        for vI, (sI, vN) in enumerate(zip(indSl23, varNm23)):
            # The denominators for the sine/cosine, using the two sols. for v1
            denV = np.empty((2,2), dtype=float)
            for sol1I, sol1 in enumerate(solMat[indSol1, :].flatten()):
                denV[0, sol1I] = float(trigFuncs[indSol1, indDn23[ii, 0]][0].evalf(subs={v1: sol1}))
                denV[1, sol1I] = float(trigFuncs[indSol1, indDn23[ii, 1]][0].evalf(subs={v1: sol1}))

            # Any division by zero should be dealt with
            denV[denV==0] = np.nan

            # Solve with the correct quadrant
            solMat[sI, :] = np.arctan2(
                eqMults[indEq23[vI, 0, 0], indEq23[vI, 0, 1]]*rM_vals[indEq23[vI, 0, 0], indEq23[vI, 0, 1]]/denV[0],
                eqMults[indEq23[vI, 1, 0], indEq23[vI, 1, 1]]*rM_vals[indEq23[vI, 1, 0], indEq23[vI, 1, 1]]/denV[1]
            )
    # Infinite solutions
    else:
        print(" WARNING: Infinite solutions possible. %s set to ZERO!" % str(varNm23[indSl23[0]]))
        # Define zero for a2
        val2 = 0
        solMat[indSl23[0], 0] = val2
        # Recompute the symbolic matrix with only the remaining angle
        applyVal = [None, None, None]
        applyVal[indSol1[0]] = solMat[indSol1, 0][0]
        applyVal[indSl23[0]] = val2
        rMsym3, _ = symbolicRotationsMatrix(
            matSeq=matSeq, forSol=True, revSeq=intrinsic, flipSine=flipSine,applyVal=applyVal)

        # Find an instance of sin and one of cosine in the matrix
        eqMults = np.ones((3,3))
        doBreak = 0
        sinInd = None
        cosInd = None
        for ii in range(3):
            for jj in range(3):
                vv = rMsym3[ii,jj]
                # Find sine
                if sinInd is None and "sin" in str(vv):
                    sinInd = [ii, jj]
                    doBreak += 1
                # Find cosine
                if cosInd is None and "cos" in str(vv):
                    cosInd = [ii, jj]
                    doBreak += 1
                # Check the multiplier
                if str(rMsym3[ii,jj])[0] == "-":
                    eqMults[ii,jj] = -1
                # Stop after one of each is found
                if doBreak > 1:
                    break
            if doBreak > 1:
                break

        # Solve!
        solMat[indSl23[1], 0] = np.arctan2(
            eqMults[sinInd[0],sinInd[1]]*rM_vals[sinInd[0],sinInd[1]],
            eqMults[cosInd[0],cosInd[1]]*rM_vals[cosInd[0],cosInd[1]],
        )
    # Fix angle ranges from -pi to pi
    solMat = restrictAngleRange(solMat)
    # Modify as required
    if degrees:
        solMat *= 180/np.pi
    if not twoSols:
        solMat = solMat[:,0]
    if flipV:
        solMat = np.flip(solMat, axis=0)

    # Done!
    return solMat


def findAnglesFromRotMat_Old(rM, matSeq="ZYX", degrees=False, intrinsic=False, twoSols=False,
                         flipV=False, flipSine=False):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    """
    TODO: Right now this only returns one of two solutions. There is always an
    independent term in the transformation matrix
    """
    # Symbolic version of the Rotation Matrix
    rMsym, angleVars = symbolicRotationsMatrix(
        matSeq=matSeq, forSol=True, revSeq=intrinsic, flipSine=flipSine)
    # Find solution
    sol = solveSymbolicMatrix(
        symMat=rMsym, vals=rM[0:3, 0:3], vars=angleVars)

    # Test
    if twoSols and len(matSeq)==3:
        """
        THIS IS NOT WORKING!
        """
        # Create the final solution array (each row a solution)
        sol = np.stack((sol.reshape(-1), sol.reshape(-1)))
        # Determine if the independent term is a sin or cos function
        isCos = False
        for eq in rMsym:
            if len(eq.free_symbols) == 1:
                # Evaluate the function at 90 [deg]
                fVal = eq.subs(next(iter(eq.free_symbols)), np.pi/2)
                if abs(fVal) < 1e-16:
                    isCos = True
                # else:
                #     isCos = False
                # print(eq, fVal, isCos)
                break
        if isCos:
            sol[1, 1] = - sol[0, 1]
        else:
            sol[1,1] = np.pi - sol[0,1]
        # sol[1,1] = - sol
        # print(rMsym)
        for ii, ee in enumerate(rMsym):
            rMsym[ii] = ee.subs(angleVars[1], sol[1, 1])
        for eq in rMsym:
            if len(eq.free_symbols) == 1:
                print(eq)
        # print(rMsym)
        sol2 = solveSymbolicMatrix(
            symMat=rMsym, vals=rM[0:3, 0:3], vars=(angleVars[0], angleVars[2]))


        sol[1,0] = sol2[0,0]
        sol[1,2] = sol2[1,0]

    # Fix "large" values (make them between -pi and pi)
    cA = np.cos(sol)
    sA = np.sin(sol)
    sol = np.arctan2(sA, cA)

    # Modify as required
    if degrees:
        sol *= 180/np.pi
    if flipV:
        sol = np.flip(sol)
    return sol

def solveSymbolicMatrix(symMat, vals, vars):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    # Assemble the system of equations
    equations = []
    for ss, vv in zip(symMat, vals.flatten()):
        equations.append(ss - vv)
    # Solve it!
    try:
        sol = syp.nsolve(equations, vars, np.zeros(len(vars)))
    except:
        print("Could not find verifyiable solution. Running with verify=False")
        sol = syp.nsolve(equations, vars, np.zeros(len(vars)), verify=False)
    sol = np.array(sol).astype(dtype=float)

    return sol


# =============================================================================
# ROTATION OF A SET OF POINTS AROUND THE Z AXIS
# =============================================================================
def rotAroundZ(alpha, points=None, xx=None, yy=None, zz=None,
               degrees=False, merOut=False):
    '''
    Description.

    INPUTS:
        xx, yy
            Coordinates in X and Y.
        alpha [rad]
            A rotation angle around Z.
    OUTPUTS:
        xT, yT
            The transformed X and Y coordinates.
    '''
    # The rotation matrix
    rM = createRotationsMatrix(
        a1=alpha, a2=0, a3=0, matSeq="ZYX", degrees=degrees
    )

    # If points are provided as a matrix, it's always merged
    if points is not None:
        merOut = True

    # If merged, not separate
    if merOut:
        sepOut = False
    else:
        sepOut = True

    # Apply the rotation
    rotatedPointData = applyTransformation(
        tMatrix=rM, points=points, xx=xx, yy=yy, zz=zz,
        sepOut=sepOut, merOut=merOut
    )
    # In this case, only return xT, yT
    if sepOut and zz is None:
        return rotatedPointData[:2]

    # Return either xT, yT, zT or pointsT (depends on boolean variables)
    return rotatedPointData

# =============================================================================
# GET EULER ANGLES FROM TRANSFORMATION MATRIX (ZYX)
# =============================================================================
def EulerAnglesFromTransformationMatrix(tMat,twoSolutions=False):
    '''
    Given a transformation matrix 3x3 (or even a full 4x4 one), calculate
    the three Euler angles for coordinates rotation.

    INPUTS:
        tMat
            A 3x3 (or even a full 4x4) transformation matrix.
        twoSolutions
            A boolean allowing for two solutions in the standard case.
    OUTPUTS:
        psi [rad]
            Rotation around the X axis (gamma also commonly used).
        theta [rad]
            Rotation around the Y axis (beta also commonly used).
        phi [rad]
            Rotation around the Z axis (alpha also commonly used).

    Acknowledgements:
    The notations and methods in this function follow Gregory G. Slabaugh's
    explanations in "Computing Euler angles from a rotation matrix",
    retrieved on 22/Apr/2022 from:
        http://eecs.qmul.ac.uk/~gslabaugh/publications/euler.pdf
    '''
    # Cases where cos(theta)=0 (which would mean divisions by zero)
    if abs(tMat[2,0]) == 1:
        # phi can be arbitrary (so zero) - The problem has infinite solutions.
        phi = np.array([0]).reshape(1,1)
        # Case where theta=pi/2
        if tMat[2,0] == 1:
            theta = np.array([-np.pi/2]).reshape(1,1)
            psi = -phi + np.arctan2(-tMat[0,1],-tMat[0,2])
        # Case where theta=-pi/2
        else:
            theta = np.array([np.pi/2]).reshape(1,1)
            psi = phi + np.arctan2(tMat[0,1],tMat[0,2])
    # Standard case
    else:
        # Calculate the 2 possible solutions or just the first??
        if twoSolutions:
            theta = np.array([-np.arcsin(tMat[2,0]), np.pi+np.arcsin(tMat[2,0])])
        else:
            theta = np.array([-np.arcsin(tMat[2,0])]).reshape(1,1)
        psi = np.arctan2(tMat[2,1]/np.cos(theta),tMat[2,2]/np.cos(theta))
        phi = np.arctan2(tMat[1,0]/np.cos(theta),tMat[0,0]/np.cos(theta))

    return psi, theta, phi

# =============================================================================
# GET EULER ANGLES FROM TRANSFORMATION MATRIX (ZXY)
# =============================================================================

# =============================================================================
# GIVEN X, Y, Z COORDINATES AND A TRANSFORMATION MATRIX, APPLY TRANSFORMATION
# =============================================================================
def applyTransformation(tMatrix, points=None, xx=None, yy=None, zz=None,
                        sepOut=False, merOut=False):
    '''
    Transform a set of coordinates using a 4x4 transformation matrix.

    INPUTS:
        xx,yy,zz
            Arrays containing the X,Y,Z coordinates.
        tMatrix
            A 4x4 transformation matrix that allows for scaling, rotation and
            translation.
    OUTPUTS:
        tX, tY, tZ
            Arrays containing the transformed X,Y,Z coordinates.
        tP
            A Nx3 matrix containing the point coordinates in its rows.
    '''
    if points is None:
        # Make sure xx,yy,zz are numpy arrays
        xx = np.array(xx)
        yy = np.array(yy)
        if zz is None:
            zz = np.zeros_like(xx)
        zz = np.array(zz)
        # Define the poins in a proper matrix structure, with a fourth line of ones
        originalPoints = makeCoordinates(
            xx=xx, yy=yy, zz=zz, fourthColumn=True, transpose=False)
    else:
        points = np.array(points).reshape(-1, 3)
        originalPoints = np.append(points.T, np.ones(points.shape[0]).reshape(1,-1),axis=0)
    # Transform
    transformedPoints = np.matmul(tMatrix,originalPoints)
    # Return the transformed points in one variable
    if merOut and not sepOut:
        return transformedPoints[0:3, :].T
    # Adjust x, y and z to match shape of inputs
    if points is None:
        xT = transformedPoints[0,:].reshape(xx.shape)
        yT = transformedPoints[1,:].reshape(yy.shape)
        zT = transformedPoints[2,:].reshape(zz.shape)
    else:
        xT = transformedPoints[0,:].reshape(-1, 1)
        yT = transformedPoints[1,:].reshape(-1, 1)
        zT = transformedPoints[2,:].reshape(-1, 1)
    # Return the coordinates as separate variables
    if sepOut and not merOut:
        return xT, yT, zT
    # All forms of the transformed outputs
    return xT, yT, zT, transformedPoints[0:3,:].T


# =============================================================================
# SPHERICAL COORDINATES FROM CARTESIAN
# =============================================================================
def cartToSpherical(xx, yy, zz=None, sph=True, symbolic=False, justSph=True):
    """
    Cartesian coordinates to spherical (or cylindrical) coordinates.

    Symbolic equations may be input for x, y and z, with symbolic outputs.
    """
    # Do the cylindrical coordinates part first
    XsqPlusYsq = xx**2 + yy**2
    if symbolic:
        rho = syp.sqrt(XsqPlusYsq)
        phi = syp.atan2(yy, xx)
    else:
        rho = np.sqrt(XsqPlusYsq)
        phi = np.arctan2(yy, xx)
    if zz is None and sph:
        rr = rho
        if symbolic:
            theta = 0.5*syp.pi
        else:
            theta = 0.5*np.pi*np.ones(shape=xx.shape)
    elif sph:
        if symbolic:
            rr = syp.sqrt(XsqPlusYsq + zz**2)
            theta = syp.atan2(rho, zz)
        else:
            rr = np.sqrt(XsqPlusYsq + zz**2)
            theta = np.arctan2(rho, zz)
    else:
        return rho, phi, zz

    if justSph:
        return rr, phi, theta

    return rr, phi, theta, rho


# =============================================================================
# CYLINDRICAL COORDINATES FROM CARTESIAN
# =============================================================================
def cartToCylindrical(xx, yy, zz=None, symbolic=False):
    """
    Cartesian coordinates to cylindrical using cartToSpherical.
    """
    return cartToSpherical(xx=xx, yy=yy, zz=zz, sph=False, symbolic=symbolic)


# =============================================================================
# CARTESIAN COORDINATES FROM SPHERICAL
# =============================================================================
def sphericalToCartesian(rr, phi, theta, symbolic=False):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    if symbolic:
        x = rr*syp.sin(theta)*syp.cos(phi)
        y = rr*syp.sin(theta)*syp.sin(phi)
        z = rr*syp.cos(theta)
    else:
        x = rr*np.sin(theta)*np.cos(phi)
        y = rr*np.sin(theta)*np.sin(phi)
        z = rr*np.cos(theta)

    return x, y, z


# =============================================================================
# CARTESIAN COORDINATES FROM CYLINDRICAL
# =============================================================================
def cylindricalToCartesian(rho, phi, z=0, symbolic=False):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    if symbolic:
        x = rho*syp.cos(phi)
        y = rho*syp.sin(phi)
        z = z
    else:
        x = rho*np.cos(phi)
        y = rho*np.sin(phi)
        z = z

    return x, y, z

# =============================================================================
# PERFORM A SIMPLE LINEAR INTERPOLATION
# =============================================================================
def linearFit(x1,x2,y1,y2,X):
    '''
    A standard, basic, linear fit in 2D.

    INPUTS:
        x1,y1
            X and Y coordinates to the first known point.
        x2,y2
            X and Y coordinates to the second known point.
        X
            X coordinate for which a Y value is wanted.
    OUTPUTS:
        Y
            The Y value corresponding to X using the linear fit from two points.
    '''
    # Make sure y1 and y2 are row vectors
    y1 = np.array(y1).reshape(1, -1)
    y2 = np.array(y2).reshape(1, -1)
    # Make sure X is a column vector
    X = np.array(X).reshape(-1, 1)
    if x1 == x2:
        return y1*np.ones_like(X)
    else:
        return y1 + ((y2-y1)/(x2-x1))*(X-x1)


# =============================================================================
# LINEAR INTERPOLATION IN 3D
# =============================================================================
def linInterp3d(v0, v1, pt0=None, pt1=None, ptN=None, lF=None):
    """
    Given 2 points in space, P1 and P2, and values assigned to these two
    coordinates, interpolate values at a third point based on its projection
    on the vector connecting P1 and P2.
    """
    if pt0 is None and pt1 is None and lF is None:
        raise InputError(
            "Interpolation requires either point coordinates or factors.")
    elif pt0 is None and pt1 is None and ptN is None:
        projRat = lF
    elif lF is None:
        myCheckNumpyVar(V=pt0, size=3)
        myCheckNumpyVar(V=pt1, size=3)
        myCheckNumpyVar(V=ptN, size=3)
        # Make sure pt1, pt2, ptN are row vectors
        pt0 = np.array(pt0).reshape(3)
        pt1 = np.array(pt1).reshape(3)
        ptN = np.array(ptN).reshape(3)
        # Vector between two points
        v0_1 = pt1 - pt0
        # Distance between two points
        d0_1 = np.linalg.norm(v0_1)
        # Vector from 1 to ptN
        v0_N = ptN - pt0
        # Projection of v1N on v12, normalised by d12
        projRat = np.dot(v0_N, v0_1)/d0_1
    else:
        raise InputError("Check inputs. Incorrect information provided.")

    # If outside of interpolation range, don't extrapolate
    if projRat < 0:
        return v0
    elif projRat > 1:
        return v1

    return v0*(1-projRat) + v1*projRat

# =============================================================================
# BI-LINEAR INTERPOLATION IN 3D
# =============================================================================
def biLinInterp3d(vls, pts=None, ptN=None, lF=None):
    """
    This only works for PARALLELOGRAMS
    """
    if pts is None and lF is None:
        raise InputError(
            "Interpolation requires either point coordinates or factors.")
    elif pts is None and ptN is None:
        # Retrieve the factors
        l1 = lF[0]
        l2 = lF[1]
        # Interpolation values
        v00 = vls[0]
        v10 = vls[1]
        v01 = vls[2]
        v11 = vls[3]
        # Interpolate between 00 and 10
        interp0 = linInterp3d(v0=v00, v1=v10, lF=l1)
        # Interpolate between 01 and 11
        interp1 = linInterp3d(v0=v01, v1=v11, lF=l1)
        # Final interpolation
        return linInterp3d(v0=interp0, v1=interp1, lF=l2)
    elif lF is None:
        myCheckNumpyVar(V=pts, shape=(4, 3))
        # Four points
        p00 = pts[0, :]
        p10 = pts[1, :]
        p01 = pts[2, :]
        p11 = pts[3, :]
        # Their values
        v00 = vls[0]
        v10 = vls[1]
        v01 = vls[2]
        v11 = vls[3]

        # Interpolate between 00 and 10
        interp0 = linInterp3d(v0=v00, v1=v10, pt0=p00, pt1=p10, ptN=ptN)
        # Interpolate between 01 and 11
        interp1 = linInterp3d(v0=v01, v1=v11, pt0=p01, pt1=p11, ptN=ptN)
        # Final interpolation
        return linInterp3d(v0=interp0, v1=interp1, pt0=p00, pt1=p01, ptN=ptN)
    else:
        raise InputError("Check inputs. Incorrect information provided.")

# =============================================================================
# TRI-LINEAR INTERPOLATION IN 3D
# =============================================================================
def triLinInterp3d(vls, pts=None, ptN=None, lF=None):
    """
    This only works for PARALLELEPIPEDS
    """
    if pts is None and lF is None:
        raise InputError(
            "Interpolation requires either point coordinates or factors.")
    elif pts is None and ptN is None:
        interp0 = biLinInterp3d(vls=vls[0:4], lF=lF[0:2])
        interp1 = biLinInterp3d(vls=vls[4:8], lF=lF[0:2])
        return linInterp3d(v0=interp0, v1=interp1, lF=lF[2])
    elif lF is None:
        myCheckNumpyVar(V=pts, shape=(8, 3))
        interp0 = biLinInterp3d(vls=vls[0:4], pts=pts[0:4, :], ptN=ptN)
        interp1 = biLinInterp3d(vls=vls[4:8], pts=pts[4:8, :], ptN=ptN)
        return linInterp3d(v0=interp0, v1=interp1,
                           pt0=pts[0, :], pt1=pts[4, :], ptN=ptN)
    else:
        raise InputError("Check inputs. Incorrect information provided.")

# =============================================================================
# CALCULATE THE NORMALISED NORMAL TO TWO VECTORS
# =============================================================================
def calcNormal(V1,V2):
    '''
    Calculate a vector with length 1, normal to two input vectors.

    INPUTS:
        V1, V2
            Two 3D vectors.
    OUTPUTS:
        nV
            A vector normal to V1 and V2, with length 1.
    '''
    myCheckNumpyVar(V=V1,size=3)
    myCheckNumpyVar(V=V2,size=3)
    return normVector(np.cross(V1,V2))

# =============================================================================
# MATRIX WITH POLYNOMIAL TERMS AS COLUMNS
# =============================================================================
def polyColumns(xx, yy, order=2, maxCombOrder=None, addZero=False):
    """
    Given X and Y values, create a matrix with polynomial terms combining these.

    INPUTS:
        xx              : numpy array
        yy              : numpy array, same dimensions as xx
        order           : integer or list
            The highest order of the X and Y terms. If an integer is provided
            the order in X and Y will be the same.
        maxCombOrder    : integer
            If provided, limits the highest order combined terms.
        addZero         : boolean
            If true the first column will be filled with ones.
    OUTPUTS:
        polyColumns     : pandas DataFram
    """
    # Check X and Y variables
    myCheckNumpyVar(V=xx)
    myCheckNumpyVar(V=yy, shape=xx.shape, size=xx.size, ndim=xx.ndim)
    # Initialise data and polynomial order variables
    polyCols = {}
    if isinstance(order, int):
        order = [order, order]
    if not isinstance(order, list) or len(order)>2:
        raise TypeError(
            "Order must be either a list containing the order in X and Y or an integer.")
    if maxCombOrder is None:
        if order[0] == order[1]:
            maxCombOrder = order[0]
        else:
            maxCombOrder = np.inf
    # Calculate matrix columns
    for iX in range(order[0]+1):
        for iY in range(order[1]+1):
            if (not addZero and iX == iY == 0) or (iX+iY > maxCombOrder):
                continue
            coluStr = "x^%d*y^%d" % (iX, iY)
            polyCols[coluStr] = (np.multiply(xx**iX, yy**iY)).flatten()

    return pd.DataFrame(polyCols)

# =============================================================================
# MATRIX WITH POLYNOMIAL TERMS AS COLUMNS
# =============================================================================
def polyColumnsB(XX, order=2, maxCombOrder=None, addConstant=False,
                 variableNames=None, returnTuple=False, justOrders=False):
    """
    Given N independent variables, create a matrix with polynomial terms
    combining these.

    INPUTS:
        XX = (x0,x1,...): tuple or list
            x0, x1, etc : numpy arrays with same dimensions
        order           : integer or list
            The highest order of the X and Y terms. If an integer is provided
            the order in X and Y will be the same.
        maxCombOrder    : integer
            If provided, limits the highest order combined terms.
        addConstant      : boolean
            If true the 1st column is filled with ones (constant poly term).
    OUTPUTS:
        polyColumns     : pandas DataFrame
    """
    # Check X and Y variables
    for xA in XX:
        myCheckNumpyVar(V=xA, shape=XX[0].shape, size=XX[0].size, ndim=XX[0].ndim)
    # Check variable names¨
    if variableNames is None:
        variableNames = ["x_{%d}"%ii for ii in range(len(XX))]
    if len(variableNames) != len(XX):
        raise InputError("Provided number of variable names must match the number of input variables.")
    # Initialise data and polynomial order variables
    if isinstance(order, int):
        order = order*np.ones(len(XX))
    if not (isinstance(order, list) or isinstance(order, np.ndarray)) or len(order) != len(XX):
        raise TypeError(
            "Order must be either a list containing the order of each variable or an integer.")
    if maxCombOrder is None:
        if np.all(np.array(order)==order[0]) and not isinstance(order[0], list):
            maxCombOrder = order[0]
        else:
            maxCombOrder = np.inf

    # Calculate all possible order combinations
    orderRanges = []
    for oo in order:
        if isinstance(oo, (list, tuple)):
            # Specific orders for variable are provided
            if isinstance(oo[0], (list, tuple)):
                orderRanges.append(np.array(oo[0]))
                continue
            # Range with min and max orders for variable is provided
            orderRanges.append(np.arange(oo[0], oo[1]+1))
        # Maximum order for variable is provied
        else:
            orderRanges.append(np.arange(oo+1))
    orderCombs = np.array(np.meshgrid(*orderRanges)).T.reshape(-1, len(order))
    # Calculate all matrix columns
    polyCols = {}
    polyList = []
    polyOrds = []
    for iO, oVec in enumerate(orderCombs):
        # Skip, if required
        if np.sum(oVec) > maxCombOrder or (not addConstant and np.sum(oVec)==0):
            continue
        if justOrders:
            polyOrds.append(oVec)
            continue
        # In case all exponents are zero, it's a constant term
        if np.sum(oVec)==0:
            cA = np.ones_like(XX[0]).flatten()
            cL = np.ones_like(XX[0])
            cS = "Const."
        # Else...
        else:
            # Start with the first variable
            cA = (XX[0].flatten())**oVec[0]
            cL = (XX[0])**oVec[0]
            if oVec[0]==0:
                cS = ""
            elif oVec[0]==1:
                cS = "(%s)*" % (variableNames[0])
            else:
                cS = "(%s^{%d})*" % (variableNames[0], oVec[0])
            # Do the rest
            for ii in range(1, len(order)):
                cA *= (XX[ii].flatten())**oVec[ii]
                cL *= (XX[ii])**oVec[ii]
                if oVec[ii]==1:
                    cS += "(%s)*" % (variableNames[ii])
                elif oVec[ii]>1:
                    cS += "(%s^{%d})*" % (variableNames[ii], oVec[ii])
            # Get rid of trailing "*"
            cS = cS[:-1]
        # Add data to variables
        polyCols[cS] = cA
        polyList.append(cL)

    if justOrders:
        return polyOrds
    if returnTuple:
        return tuple(polyList)

    return pd.DataFrame(polyCols)

# =============================================================================
# PRINT THE RESULTS OF A FUNCTION FIT
# =============================================================================
def printFunctionFit(solution):
    printStr = ""
    for cc, col in zip(solution["coeffs"], solution["labels"]):
        printStr += "%10.4f \\times %s \n" % (cc, col)
    print(printStr)

# =============================================================================
# SUPPORT VARIABLES AND FUNCTIONS FOR LINEAR FITTING
# =============================================================================
# Variables
minimIteCnt = 0
minimIteCntSub = 0
minimLssVal = None
minimVarVal = None
minimPenFun = None
minimPenPar = None
do_callback_print = False
do_callback_write = False

# Callback printing
def callback_print(x, f, accepted, minimIteCnt, minimIteCntSub):
    """
    Simple console callback used during optimization to print iteration info.

    Parameters
    - x: current solution vector
    - f: current objective value
    - accepted: boolean whether the step was accepted
    - minimIteCnt: outer iteration counter
    - minimIteCntSub: inner iteration counter
    """
    print("It. # %05d / %05d    Sol: %s, with minimum %.4e. Accepted: %s." % (minimIteCnt, minimIteCntSub, str(x), f, str(accepted)))

# Callback writing
def callback_write(x, f, accepted, minimIteCnt, minimIteCntSub):
    """
    Store optimization progress information to global buffers for later analysis.

    Appends the current iteration, objective and acceptance flag to global
    minimization history variables used elsewhere in this module.
    """
    # Retrieve globals
    global minimLssVal
    global minimVarVal
    global minimPenFun
    # Start the array to be stored with losses
    tmpLossArray = [minimIteCnt, minimIteCntSub] # loss
    # Add the custom penalty
    if minimPenFun is not None:
        global minimPenPar
        if minimPenPar is None:
            penVal = 0
        else:
            penVal = minimPenFun(x, minimPenPar)
        tmpLossArray.append(f-penVal)
        tmpLossArray.append(penVal)
    else:
        tmpLossArray.append(f)
    # Add the accepted boolean
    tmpLossArray.append(accepted)
    tmpLossArray = np.array(tmpLossArray).reshape(1,-1)
    # Store the values
    if minimLssVal is None:
        minimLssVal = tmpLossArray
        minimVarVal = x.reshape(1,-1)
    else:
        minimLssVal = np.append(minimLssVal, tmpLossArray, axis=0)
        minimVarVal = np.append(minimVarVal, x.reshape(1,-1), axis=0)

# Basin hopping-specific callback
def callback_fun_bh(x, f, accepted):
    """
    Basin-hopping algorithm callback wrapper.

    Updates global iteration counters and optionally prints/writes progress.
    """
    # Update iteration count
    global minimIteCnt
    minimIteCnt += 1
    global minimIteCntSub
    # Print information if requested
    global do_callback_print
    if do_callback_print:
        callback_print(x, f, accepted, minimIteCnt, minimIteCntSub)
    # Store information if requested
    global do_callback_write
    if do_callback_write:
        callback_write(x, f, accepted, minimIteCnt, minimIteCntSub)
    minimIteCntSub = 0

# Differential evolution-specific callback
def callback_fun_de(intermediate_result):
    """
    Differential evolution callback wrapper.

    Unpacks the intermediate_result and updates iteration counters and
    optionally logs the progress.
    """
    x = intermediate_result.x
    f = intermediate_result.fun
    # Update iteration count
    global minimIteCnt
    minimIteCnt += 1
    # Retrieve sub-iteration count
    global minimIteCntSub
    # Print information if requested
    global do_callback_print
    if do_callback_print:
        callback_print(x, f, None, minimIteCnt, minimIteCntSub)
    # Store information if requested
    global do_callback_write
    if do_callback_write:
        callback_write(x, f, True, minimIteCnt, minimIteCntSub)
    # Reset sub-iteration count
    minimIteCntSub = 0

# Minimizer callback
def sub_callback_fun(intermediate_result):
    """
    Generic local optimizer callback to update inner-iteration counter and
    optionally write progress to storage.
    """
    # Update iteration count
    global minimIteCntSub
    minimIteCntSub +=1
    # Store information if requested
    global do_callback_write
    if do_callback_write:
        # Vals and results
        x = intermediate_result.x
        f = intermediate_result.fun
        # Retrieve outer iteration count
        global minimIteCnt
        # Write
        callback_write(x, f, True, minimIteCnt, minimIteCntSub)


# Code below copied from https://stackoverflow.com/a/47058263
""" Custom step-function """
class RandomDisplacementBounds(object):
    """random displacement with bounds:  see: https://stackoverflow.com/a/21967888/2320035
        Modified! (dropped acceptance-rejection sampling for a more specialized approach)
    """
    def __init__(self, xmin, xmax, stepsize=0.5):
        self.xmin = xmin
        self.xmax = xmax
        self.stepsize = stepsize

    def __call__(self, x):
        """take a random step but ensure the new position is within the bounds """
        min_step = np.maximum(self.xmin - x, -self.stepsize)
        max_step = np.minimum(self.xmax - x, self.stepsize)

        random_step = np.random.uniform(low=min_step, high=max_step, size=x.shape)
        xnew = x + random_step

        return xnew

# =============================================================================
# SOLVE POLYNOMIAL LINEAR SYSTEM
# =============================================================================
def fitNDPolynom(XX, vv, fit_intercept=True, x0=None,
                 weights=None, bounds=None, regAlpha=None,
                 order=2, maxCombOrder=None, solutionType="minimisation",
                 basinHop=False, basinHopDict={},
                 diffEvol=False, diffEvolDict={},
                 logVars=False, customPenFun=None, penFunPars=None,
                 trackProgress=False, displayProgress=False,
                 variableNames=None, storeSol=False):
    """

    INPUTS:
        XX = (x0,x1,...): tuple or list
            x0, x1, etc : numpy arrays with same dimensions
        vv              : numpy array, same dimensions as x0, x1, etc
            Corresponding results for fitting function of x0, x1, etc.
        fit_intercept   :
        x0              : numpy array (used in solutionType="minimisation")
            Initial guess for polynom constants. The dimensions depend on the
            selected polynom "order" and "maxCombOrder" variables.
        weights         : numpy array, same dimensions as x0,x1,..., vv
        bounds          :
        regAlpha        :
        order           : int or list
        maxCombOrder    : int
        solutionType    : string
        variableNames   :
        storeSol        :
    OUTPUTS:
    """
    # Check solution type
    if solutionType not in ["minimisation", "regularised", "regression", "ridge"]:
        raise TypeError("The solutionType variable must be either minimisation,  regression or ridge!")
    if bounds is not None and not isinstance(bounds, optimize._constraints.Bounds):
        # If not a Bounds object, `bounds` should be a list or tuple sequence
        # of (min, max) values of the variables.
        bounds = optimize.Bounds([b[0] for b in bounds], [b[1] for b in bounds])
    # Retrieve the polynomial terms as columns of a matrix
    Xmat = polyColumnsB(
        XX, order=order, maxCombOrder=maxCombOrder,
        addConstant=fit_intercept, variableNames=variableNames)
    # Check Z values (X and Y are checked in polyColumns)
    myCheckNumpyVar(V=vv, shape=XX[0].shape, size=XX[0].size, ndim=XX[0].ndim)
    # Initialise solution variable
    solution = {}
    solution["type"] = solutionType
    solution["order"] = order
    solution["fit_intercept"] = fit_intercept
    solution["orderSequence"] = polyColumnsB(
        XX, order=order, maxCombOrder=maxCombOrder,
        addConstant=fit_intercept, variableNames=variableNames, justOrders=True)
    solution["maxCombOrder"] = maxCombOrder
    solution["labels"] = list(Xmat.columns)
    # SOLVE!
    if solutionType in ("minimisation", "regularised"):
        # Minimisation initial solution variables
        if x0 is None:
            #  Initial guess from regression
            solA = fitNDPolynom(
                XX, vv,  fit_intercept=fit_intercept,
                weights=weights, order=order, maxCombOrder=maxCombOrder, solutionType="regression")
            x0 = solA["coeffs"]
            solution["guessSol"] = solA

        # Calculate the log of x0 if logVars is True
        if logVars:
            x0solut = np.log(x0)
        else:
            x0solut = x0

        # Weights array, if empty
        if weights is None:
            weights = 1
        # Define inputs and solve
        global fInputs
        if solutionType == "minimisation":
            minFunction = linSysWeightedMeanSqResidual
            fInputs = (Xmat.values, vv, weights, logVars, customPenFun, penFunPars)
        else:
            minFunction = linSysWeightedMeanSqResidual_Reg
            fInputs = (Xmat.values, vv, weights, regAlpha, logVars, customPenFun, penFunPars)
        # Monitor iterations using a callback function
        if (basinHop or diffEvol) and (displayProgress or trackProgress):
            # Reset the iteration counts
            global minimIteCnt
            minimIteCnt = 0
            # Reset the iteration counts on subprocesses
            global minimIteCntSub
            minimIteCntSub = 0
            # Reset the minimisation values variable
            global minimLssVal
            minimLssVal = None
            # Reset the minimisation variable storing results progress
            global minimVarVal
            minimVarVal = None
            # Define a customisable penalty function given as an input
            global minimPenFun
            minimPenFun = customPenFun
            # Define a guess array used by the custom penalty
            global minimPenPar
            minimPenPar = penFunPars
            # Define the boolean callback print
            global do_callback_print
            do_callback_print = displayProgress
            # Define the boolean callback write
            global do_callback_write
            do_callback_write = trackProgress
            # Get the algorithm specific callback functions
            if basinHop:
                callbackFunc = callback_fun_bh
            else:
                callbackFunc = callback_fun_de
            # And the subprocess callback function
            subCallbFunc = sub_callback_fun
        else:
            callbackFunc = None
            subCallbFunc = None
            # Continue adding this counter and a storage variable to the callback function

        # Local optimizer parameters
        minimizer_kwargs = {
            "args":     fInputs,
            "method":   "Nelder-Mead",
            "bounds":   bounds,
            "tol":      1e-8,
            "callback": subCallbFunc,
            "options":  {
                'maxiter':  5000,
                'disp':     False
            }
        }
        # Run minimisation
        if basinHop:
            mnSol = optimize.basinhopping(
                minFunction, x0=x0solut, **basinHopDict,
                callback=callbackFunc,
                minimizer_kwargs=minimizer_kwargs
            )
        elif diffEvol:
            mnSol = optimize.differential_evolution(
                minFunction, bounds=bounds, args=fInputs, x0=x0solut,
                callback=callbackFunc,
                **diffEvolDict
            )
        else:
            mnSol = optimize.minimize(
                minFunction, x0=x0, **minimizer_kwargs
            )
        # Add coefficients to solution
        solution["coeffs"] = mnSol.x
    elif solutionType == "regression":
        # Solve with linear regression
        mnSol = LinearRegression(fit_intercept=fit_intercept)
        mnSol.fit(Xmat, vv.flatten(), sample_weight=weights)
        # Add coefficients to solution
        if fit_intercept:
            solution["coeffs"] = np.append(mnSol.intercept_, mnSol.coef_)
        else:
            solution["coeffs"] = mnSol.coef_
    # Add final solution to dictionary (this is not great for saving data)
    if storeSol:
        solution["sol"] = mnSol
    # Correct if the log of the solution is used
    if logVars:
        solution["coeffs"] = np.exp(solution["coeffs"])
    return solution

# =============================================================================
# SOLVE POLYNOMIAL LINEAR SYSTEM (WITH CUSTOM INPUT FUNCTIONS)
# =============================================================================
def fitCustomNDPolynom(XX, vv, fit_intercept=True, x0=None,
                       weights=None, bounds=None, regAlpha=None,
                       order=2, maxCombOrder=None, solutionType="minimisation",
                       basinHop=False, basinHopDict={},
                       diffEvol=False, diffEvolDict={},
                       logVars=False, customPenFun=None, penFunPars=None,
                       trackProgress=False, displayProgress=False,
                       variableNames=None, storeSol=False,
                       functionTypes=None):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    # Change the inputs accordingly
    if variableNames is None:
        variableNames = ["x_{%d}"%ii for ii in range(len(XX))]
    if functionTypes is not None:
        XX = [customFunc(fT[0], XX[fT[1]]) for fT in functionTypes]
        variableNames = [customFunc(func=fT[0], evalFunc=False, inputVar=variableNames[fT[1]]) for fT in functionTypes]
    # Use the ND polynom fit function
    solution = fitNDPolynom(
        XX=XX, vv=vv, fit_intercept=fit_intercept, x0=x0,
        weights=weights, bounds=bounds, regAlpha=regAlpha,
        order=order, maxCombOrder=maxCombOrder, solutionType=solutionType,
        basinHop=basinHop, basinHopDict=basinHopDict,
        diffEvol=diffEvol, diffEvolDict=diffEvolDict,
        logVars=logVars, customPenFun=customPenFun, penFunPars=penFunPars,
        trackProgress=trackProgress, displayProgress=displayProgress,
        variableNames=variableNames, storeSol=storeSol,)
    # Add the function types to the solution object
    solution["functionTypes"] = functionTypes
    return solution

# =============================================================================
# RETURN POLYNOMIAL LINEAR SYSTEM RESULTS
# =============================================================================
def calculateNDPolynom(XX, solution, coeffs=None):
    """
    Given a solution variable (see function fit2DPolynom), calculate results
    for the two variables xx and yy.

    INPUTS:
        XX = (x0,x1,...): tuple or list
            x0, x1, etc : numpy arrays with same dimensions
        solution        : dictionary (see function fit2DPolynom)
            Dictionary containing the constant terms in a 2D polynom.
    OUTPUTS:
        vv              : numpy array, same dimensions as xx
            Corresponding results using the provided polynom solution as
            function of xx and yy.
    """
    # if solution["type"] == "minimisation":
    #     isMin = True
    # elif solution["type"] == "regression":
    #     isMin = False
    # else:
    #     raise TypeError(
    #         "The solutionType variable must be either minimisation or regression!")
    # Retrieve the polynomial terms as columns of a matrix
    Xmat = polyColumnsB(
        XX, addConstant=solution["fit_intercept"],
        order=solution["order"], maxCombOrder=solution["maxCombOrder"])

    return np.matmul(Xmat.values, solution["coeffs"].reshape(-1, 1)).reshape(XX[0].shape)
    # I'm keeping the code below (for now), but the return above should
    # suffice for any of the methods.
    if isMin:
        # Results from minimisation
        # Xmat * Coeff
        if coeffs is None:
            coeffs = solution["coeffs"]
        return np.matmul(Xmat.values, coeffs.reshape(-1, 1)).reshape(XX[0].shape)
    else:
        # Results from regression object
        return solution["sol"].predict(Xmat)

# =============================================================================
# RETURN POLYNOMIAL LINEAR SYSTEM RESULTS (WITH CUSTOM INPUT FUNCTIONS)
# =============================================================================
def calculateCustomNDPolynom(XX, solution, coeffs=None):
    """
    TODO: Add documentation.

    DESCRIPTION

    INPUTS:
    OUTPUTS:
    """
    try:
        functionTypes = solution["functionTypes"]
    except:
        functionTypes = None
    # Change the inputs accordingly
    if functionTypes is not None:
        XX = [customFunc(fT[0], XX[fT[1]]) for fT in functionTypes]
    # Use calculateNDPolynom to finish
    return calculateNDPolynom(XX=XX, solution=solution, coeffs=coeffs)

# =============================================================================
# CALCULATE LINEAR SYSTEM RESIDUALS
# =============================================================================
def linSysResiduals(xx, Amat, b):
    return np.matmul(Amat, xx.reshape(-1, 1)).reshape(b.shape) - b

# =============================================================================
# CALCULATE LINEAR SYSTEM WEIGHTED RESIDUALS
# =============================================================================
def linSysWeightedMeanResidual(x, Amat, b, W, logVars=False):
    if logVars:
        xx = np.exp(x)
    else:
        xx = x
    return (1/b.size)*(
        np.dot(
            W,
            np.absolute(linSysResiduals(xx, Amat, b))
        )
    ).sum()

# =============================================================================
# CALCULATE LINEAR SYSTEM WEIGHTED LEAST SQUARED RESIDUALS
# =============================================================================
def linSysWeightedMeanSqResidual(x, Amat, b, W, logVars=False,
                                 customPenFun=None, penFunPars=None):
    """
    GIVEN A LINEAR SYSTEM
        Amax*x = b ,
    Calculate the weighted residuals for an array x as
        0.5 || sqrt(W)*(Amax*x - b) ||^2 .

    INPUTS:
        x       : numpy array, shape=(n,)   -> Solution
        Amat    : numpy array, shape=(m,n)  -> Coefficients
        b       : numpy array, shape=(m,)   -> Target
        W       : numpy array, shape=(m,)   -> Weights
    OUTPUTS:
        res     : float
    """
    # If the minimiser is using log variables, revert
    if logVars:
        xx = np.exp(x)
    else:
        xx = x
    # return np.sum(                          # sum of
    #     np.square(                          # the squared
    #         np.dot(                         # dot product
    #             np.sqrt(W),                 # of the square root of the weights
    #             np.matmul(                  # times the matrix product
    #                 Amat,                   # of the coefficients matrix
    #                 xx.reshape(-1,1)        # time the variables vector
    #             ).reshape(b.shape) - b      # minus the reference values
    #         )
    #     )
    # )

    lossFu = (1/b.size)*(                       # the mean
        np.dot(                                 # of the dot product
            W,                                  # of the weights
            np.square(                          # and the squared
                linSysResiduals(xx, Amat, b)    # linear system residuals
            )
        )
    ).sum()                                     # summed

    if customPenFun is not None and penFunPars is not None:
        lossFu += customPenFun(xx, *penFunPars)

    return lossFu

# =============================================================================
# CALCULATE LINEAR SYSTEM WEIGHTED RESIDUALS WITH REGULARISATION
# =============================================================================
def linSysWeightedMeanSqResidual_Reg(x, Amat, b, W, alpha, logVars=False,
                                 customPenFun=None, penFunPars=None):
    """
    GIVEN A LINEAR SYSTEM
        Amax*x = b ,
    Calculate the weighted residuals for an array x as
        0.5 (|| W*(Amat*x - b) ||_2)^2 + alpha (|| W*x ||_2)^2.

    ( The notation _2 indicates the l2 norm)

    INPUTS:
        x       : numpy array, shape=(n,)   -> Solution
        Amat    : numpy array, shape=(m,n)  -> Coefficients
        b       : numpy array, shape=(m,)   -> Target
        W       : numpy array, shape=(m,)   -> Weights
        apha    : float                     -> Regularisation term
        k_l     : float                     -> Max. condition number

    OUTPUTS:
        res     : float
    """
    # If the minimiser is using log variables, revert
    if logVars:
        xx = np.exp(x)
    else:
        xx = x
    # Calculate the non-regularised least squares norm
    lsq = linSysWeightedMeanSqResidual(xx, Amat, b, W,
                                       customPenFun=customPenFun,
                                       penFunPars=penFunPars)
    # If not provided, calculate the regularisation term
    if alpha is None:
        # Calculate the Hessian
        H = Amat.T@(Amat)
        # Compute the eigenvalues
        Lambd = np.linalg.eig(H)
        l_M = np.max(Lambd[0])  # Max
        l_m = np.min(Lambd[0])  # Min
        # If above the limit, define regularisation
        k_l = 1e4 #1e6
        if l_M/l_m > k_l:
            alpha = (l_M - k_l*l_m)/(k_l - 1)
        else:
            alpha = 0
    # Calcualte regularisation
    if alpha > 0:
        reg = alpha * np.linalg.norm(
            xx
        )
        # Regularised
        return lsq + reg
    # Non-regularised
    return lsq

# =============================================================================
# CALCULATE THE PERIMETER OF AN ELLIPSE USING ONE OF THE AVAILABLE APPROXIMATIONS
# =============================================================================
def ellipsePerimeter(a,b,method="ramanujan1", seriesTerms=20):
    """
    Methods according to
        https://www.mathsisfun.com/geometry/ellipse-perimeter.html
    """
    if method == "simple":
        return 2*np.pi*np.sqrt((a**2 + b**2)/2)
    elif method == "ramanujan1":
        return np.pi*(3*(a+b)-np.sqrt((3*a+b)*(a+3*b)))
    elif method == "ramanujan2":
        h = ((a-b)/(a+b))**2
        return np.pi*(a+b)*(1+3*h/(10+np.sqrt(4-3*h)))
    elif method == "series1":
        e = (1/a)*np.sqrt(a**2 - b**2)

    elif method == "series2":
        pass
    else:
        raise InputError("Invalid method.")

# =============================================================================
# CALCULATE THE AREA OF AN ELLIPSE
# =============================================================================
def ellipseArea(a,b):
    return np.pi*a*b

# =============================================================================
# CALCULATE THE ROUNDNESS OF AN ELLIPSE
# =============================================================================
def ellipseRoundness(a,b):
    area = ellipseArea(a,b)
    peri = ellipsePerimeter(a,b)
    return 4*np.pi*area/(peri**2)

# =============================================================================
# CALCULATE THE AREA OF A POLYGON USING THE SHOE-LACE FORMULA
# =============================================================================
def shoelaceArea(points, signed=False, force2D=False):
    """
    Compute polygon area using the 2D shoelace formula.

    INPUTS:
        points       : array-like shape (N,3) or (N,2)
            Polygon vertices in 3D (will be projected to best-fit plane) or 2D.
        signed       : bool
            If True return signed area (positive for current winding, negative otherwise).
            If False return absolute area.
        force2D     : bool
            If True, points are assumed to be 2D even if provided as 3D.

    OUTPUTS:
        area         : float
            Polygon area (signed if signed=True).
    """
    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError("shoelaceArea: points must be shape (N,2) or (N,3)")

    if pts.shape[0] < 3:
        return 0.0

    # If 3D, project to best-fit plane
    if pts.shape[1] == 3 and not force2D:
        cP, v1, v2, v3, _ = svdOnPoints(pts, makeCartesian=True)
        tMatB = np.linalg.inv(createTransformationMatrix(v1, v2, v3, cP))
        local = applyTransformation(xx=pts[:,0], yy=pts[:,1], zz=pts[:,2], tMatrix=tMatB, merOut=True)
        x = local[:,0]; y = local[:,1]
    else:
        # assume 2D
        x = pts[:,0]; y = pts[:,1]

    # shoelace sum (2*area signed)
    area2 = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    area = 0.5 * area2
    return area if signed else abs(area)

# =============================================================================
#
# =============================================================================
def scalePolygonToArea(points, target_area, radius_based=False, vectorBased=False,
                       center=None, displace=False, svdOn3d=True,
                       return_scale=False, debug=False):
    """
    Scale a 2D polygon so its area matches `target_area`.

    INPUTS:
        points      : array-like shape (N,2) or (N,3)
            Polygon vertices. If 3D, they are assumed to be coplanar or will be
            projected to their best-fit plane before scaling (in-plane scaling).
        target_area : float
            Desired polygon area (positive).
        center      : None or array-like length 2 or 3
            Point to scale about. If None, polygon centroid is used.
        return_scale: bool
            If True return (scaled_points, scale_factor) else just scaled_points.

    OUTPUTS:
        scaled_pts  : numpy.array same shape as `points`
            Scaled polygon vertices.
        scale_factor: float (optional)
            Multiplicative linear scale applied to in-plane coordinates.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError("points must be shape (N,2) or (N,3)")

    if target_area <= 0:
        raise ValueError("target_area must be positive")

    # If 2D: simple centroid scaling
    if pts.shape[1] == 2:
        cur_area = shoelaceArea(pts, signed=False)
        if cur_area <= 0:
            raise ValueError("Current polygon area is zero or invalid")
        if debug:
            print("2D polygon scaling")
            print(" Current area:", cur_area, " Target area:", target_area)
        s = np.sqrt(float(target_area) / float(cur_area))
        if displace:
            if center is None:
                c = pts.mean(axis=0)
            else:
                c = np.asarray(center, dtype=float).reshape(2)
        else:
            c = np.zeros(2)

        displaced = pts - c
        if vectorBased:
            scaled = compute_vector_change_to_area(displaced, target_area)
            s = None # scale factor not defined in vector-based scaling
        elif radius_based:
            scaled = compute_radial_change_to_area(displaced, target_area)
            s = None # scale factor not defined in radial scaling
        else:
            scaled = s * displaced
        corrected = c + scaled
        return (corrected, s) if return_scale else scaled

    # pts are 3D: project to best-fit plane, scale in-plane, transform back
    if svdOn3d:
        cP, v1, v2, v3, _ = svdOnPoints(pts, makeCartesian=True)
        tMatA = createTransformationMatrix(v1, v2, v3, cP)   # local->global
        tMatB = np.linalg.inv(tMatA)                         # global->local
        local = applyTransformation(
            points=pts, tMatrix=tMatB, merOut=True
        )
    else:
        local = pts.copy()
    XY = local[:, :2]
    cur_area = shoelaceArea(XY, signed=False, force2D=True)
    if cur_area <= 0:
        raise ValueError("Current polygon area is zero or invalid (after projection)")
    s = np.sqrt(float(target_area) / float(cur_area))
    if displace:
        if center is None:
            c_local = XY.mean(axis=0)
        elif svdOn3d:
            # transform center to local coords
            c_glob = np.asarray(center, dtype=float).reshape(3)
            c_local = applyTransformation(xx=np.array([c_glob[0]]),
                                        yy=np.array([c_glob[1]]),
                                        zz=np.array([c_glob[2]]),
                                        tMatrix=tMatB, merOut=True)[0,:2]
        else:
            c_local = np.asarray(center, dtype=float).reshape(3)[:2]
    else:
        c_local = np.zeros(2)

    displaced = XY - c_local
    if vectorBased:
        scaled_XY = compute_vector_change_to_area(displaced, target_area)
        s = None # scale factor not defined in vector-based scaling
    elif radius_based:
        scaled_XY = compute_radial_change_to_area(displaced, target_area)
        s = None # scale factor not defined in radial scaling
    else:
        scaled_XY = s * displaced
    corrected_XY = c_local + scaled_XY
    # rebuild local coords (keep original local Z)
    local_scaled = np.empty_like(local)
    local_scaled[:, :2] = corrected_XY
    local_scaled[:, 2] = local[:, 2]
    # transform back to global (if needed)
    if svdOn3d:
        new_pts = applyTransformation(
            points=local_scaled, tMatrix=tMatA, merOut=True
        )
    else:
        new_pts = local_scaled
    return (new_pts, s) if return_scale else new_pts

# =============================================================================
#
# =============================================================================
def vec_change_loss(fPars, *fInputs):
    del_X = fPars
    points, d_vecs, target_area = fInputs

    area = shoelaceArea(points+del_X*d_vecs, signed=False)
    return abs(area - target_area)

def compute_vector_change_to_area(points, target_area):
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must be shape (N,2)")

    if target_area <= 0:
        raise ValueError("target_area must be positive")


    z = np.zeros((pts.shape[0], 1), dtype=pts.dtype)
    v_next = np.hstack((np.roll(pts, -1, axis=0) - pts, z))
    v_prev = np.hstack((pts - np.roll(pts, 1, axis=0), z))
    d_vecs = 0.5*(
        np.cross(v_next, np.array([0,0,1]))[:,:2] +
        np.cross(v_prev, np.array([0,0,1]))[:,:2]
    )
    d_vecs = d_vecs/np.linalg.norm(d_vecs, axis=1).reshape(-1,1)
    # mid_pts = 0.5*(pts + np.roll(pts, 1, axis=0))
    # mid_pts_norm = mid_pts/np.linalg.norm(mid_pts, axis=1).reshape(-1,1)
    # numIntPts = 4

    # d_vecs = np.empty_like(pts)
    # for ptI, opPt in enumerate(pts):
    #     dists = distCartesian(opPt, mid_pts)
    #     d_srt = np.argsort(dists)
    #     uN = 0
    #     uD = 0
    #     nP = 0
    #     for dI, dV in enumerate(d_srt):
    #         if dists[dV] < 1e-10:
    #             continue

    #         invD = 1.0/dists[dV]
    #         uN += invD*mid_pts_norm[dV]
    #         nP += 1
    #         uD += invD
    #         if nP >= numIntPts:
    #             break
    #     d_vecs[ptI,:] = uN/uD

    fInputs = (points, d_vecs, target_area)

    res = optimize.minimize_scalar(
        vec_change_loss,
        args=fInputs,
        method='brent'
    )

    if not res.success:
        raise RuntimeError("Optimization to find radial change failed: " + res.message)

    new_pts = points + res.x*d_vecs

    return new_pts

# =============================================================================
# COMPUTE RADIAL CHANGE TO ACHIEVE TARGET AREA
# =============================================================================
def rad_change_loss(fPars, *fInputs):
    """
    Loss function to compute the difference between the area of a polygon
    after applying a radial change and a target area.
    INPUTS:
        fPars       : tuple
            del_R : float
                Radial change to apply to all points.
        fInputs     : tuple
            points      : array-like shape (N,2)
                Polygon vertices in cylindrical coordinates (r, theta).
            target_area : float
                Desired polygon area (positive).
            is_cyl      : bool (optional)
                If True, points are in cylindrical coordinates. If False,
                points are in Cartesian coordinates (x,y) and will be converted.
    OUTPUTS:
        loss        : float
            Absolute difference between polygon area after radial change and target area.
    """
    del_R = fPars
    if len(fInputs) != 3:
        points, target_area = fInputs
        is_cyl = False
    else:
        points, target_area, is_cyl = fInputs

    if is_cyl:
        # Cylindrical coordinates
        r = points[:,0]
        theta = points[:,1]
    else:
        r = np.sqrt(points[:,0]**2 + points[:,1]**2)
        theta = np.arctan2(points[:,1], points[:,0])

    pts = np.column_stack(
        (
            (r + del_R) * np.cos(theta),
            (r + del_R) * np.sin(theta)
        )
    )

    area = shoelaceArea(pts, signed=False)
    return abs(area - target_area)

def compute_radial_change_to_area(points, target_area):
    """
    Compute the radial change needed to scale a 2D polygon to a target area.

    INPUTS:
        points      : array-like shape (N,2)
            Polygon vertices. If 3D, they are assumed to be coplanar or will be
            projected to their best-fit plane before scaling (in-plane scaling).
        target_area : float
            Desired polygon area (positive).
    OUTPUTS:
        del_R       : float
            Radial change to apply to all points to achieve target area.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must be shape (N,2)")

    if target_area <= 0:
        raise ValueError("target_area must be positive")

    points_cyl = np.column_stack((
        np.sqrt(points[:,0]**2 + points[:,1]**2),
        np.arctan2(points[:,1], points[:,0])
    ))

    fInputs = (points_cyl, target_area, True)

    res = optimize.minimize_scalar(
        rad_change_loss,
        args=fInputs,
        method='brent'
    )

    if not res.success:
        raise RuntimeError("Optimization to find radial change failed: " + res.message)

    new_pts = np.column_stack((
        (points_cyl[:,0] + res.x) * np.cos(points_cyl[:,1]),
        (points_cyl[:,0] + res.x) * np.sin(points_cyl[:,1])
    ))

    return new_pts

# =============================================================================
# QUADRATIC BEZIER CURVE
# =============================================================================
def quadrBezier(p0, p1, p2, numPts=10, fstD=True, scdD=False, t=None, returnT=False):
    # Reshape points
    p0 = np.array(p0).reshape(1,-1)
    p1 = np.array(p1).reshape(1,-1)
    p2 = np.array(p2).reshape(1,-1)
    # Parameter t
    if t is None:
        t = np.linspace(0,1,numPts)
    t = t.reshape(-1,1)
    # Calculate points
    B = p0*((1-t)**2) + 2*p1*((1-t)*t) + p2*(t**2)
    # Derivatives
    if fstD or scdD:
        Bprime = (p1-p0)*2*(1-t) + (p2-p1)*2*t
        if scdD:
            Bprimeprime = 2*(p2 -2*p1+p0)
            return B, Bprime, Bprimeprime
        return B, Bprime

    if returnT:
        return B, t
    return B

# =============================================================================
# CUBIC BEZIER CURVE
# =============================================================================
def cubicBezier(p0, p1, p2, p3, numPts=10, fstD=True, scdD=False, t=None, returnT=False):
    # Reshape points
    p0 = np.array(p0).reshape(1,-1)
    p1 = np.array(p1).reshape(1,-1)
    p2 = np.array(p2).reshape(1,-1)
    p3 = np.array(p3).reshape(1,-1)
    # Parameter t
    if t is None:
        t = np.linspace(0,1,numPts).reshape(-1,1)
    else:
        t = np.array(t).reshape(-1,1)
    # Calculate points
    B = p0*((1-t)**3) + 3*p1*(((1-t)**2)*t) + +3*p2*((1-t)*(t**2)) + p3*(t**3)
    # Derivatives
    if fstD or scdD:
        Bprime = (p1-p0)*3*((1-t)**2) + (p2-p1)*6*((1-t)*t) + (p3-p2)*3*(t**2)
        if scdD:
            Bprimeprime = (p2-2*p1+p0)*6*(1-t) + (p3-2*p2+p1)*6*(t)
            return B, Bprime, Bprimeprime
        return B, Bprime

    if returnT:
        return B, t
    return B

# =============================================================================
# GENERIC BEZIER CURVE FUNCTION
# =============================================================================
def bezierCurve(bezierPnts, cubic=None, numPts=10, fstD=True, scdD=False, t=None, returnT=False):
    if cubic is None and bezierPnts.shape[0]==4:
        cubic = True
    elif bezierPnts.shape[0]==3:
        cubic = False
    elif cubic is None:
        raise InputError("Invalid inputs")
    if cubic:
        return cubicBezier(
            p0=bezierPnts[0, :], p1=bezierPnts[1, :],
            p2=bezierPnts[2, :], p3=bezierPnts[3, :],
            numPts=numPts, fstD=fstD, scdD=scdD, t=t, returnT=returnT
        )
    return quadrBezier(
        p0=bezierPnts[0, :], p1=bezierPnts[1, :], p2=bezierPnts[2, :],
        numPts=numPts, fstD=fstD, scdD=scdD, t=t, returnT=returnT
    )

# =============================================================================
# BEZIER CURVE AND ROTATIONS ALONG IT
# =============================================================================
def bezierAndRotations(bezierPnts, refX, tMat0=None, cubic=True,
                       numPts=10, degrees=True, fullOut=False, debug=False):
    if debug:
        print(bezierPnts)
    B, Bprime = bezierCurve(bezierPnts=bezierPnts, cubic=cubic, numPts=numPts)

    rotAngles = np.empty((numPts, 3))
    if fullOut:
        tMatrices = np.empty((numPts, 4, 4))

    if tMat0 is None:
        v1_0=refX
    else:
        v1_0 = tMat0[:3, 0]
    for ii in range(numPts):
        if tMat0 is not None and ii==0:
            rM = tMat0[:3, :3]
            rotation = findAnglesFromRotMat(
                rM, degrees=degrees, twoSols=False, matSeq="ZYX", flipV=True
            )
            cP = tMat0[:3, 3]
        else:
            v3 = normVector(Bprime[ii,:])
            rotation, rM = rotationAnglesFromV3(
                v3, v1_0=v1_0, degrees=degrees, flip=True
            )
            cP = B[ii, :]

        if debug:
            print(ii, B[ii, :], rotation)
            print(rM)
        v1_0 = rM[:,0]

        rotAngles[ii, :] = rotation
        if fullOut:
            tMatrices[ii, :, :] = np.eye(4)
            tMatrices[ii, :3, :3] = rM
            tMatrices[ii, :3, 3] = cP

    if fullOut:
        return B, Bprime, rotAngles, tMatrices

    return B, Bprime, rotAngles

# =============================================================================
# BEZIER CURVE ANALYSIS
# =============================================================================
def bezierAnalysis(bezierPnts, slicesRad, numSgm=None, cubic=True):
    if numSgm is None:
        numSgm = slicesRad.size
    points, norms = bezierCurve(bezierPnts=bezierPnts, cubic=cubic, numPts=numSgm)

    tt = np.linspace(0, 1, numSgm)
    tt = tt[:-1]
    delX = points[1:]-points[:-1]
    delXn = np.linalg.norm(delX, axis=1)

    fullOut = pd.DataFrame(
        data=np.empty(shape=(numSgm, 22))*np.nan,
        columns=(
            "X","Y","Z",
            "nX","nY","nZ",
            "dX","dY","dZ",
            "pX","pY","pZ",
            "lX","lY","lZ",
            "l1","hh","l2","ll",
            "rad","alpha","beta"
        )
    )
    fullOut[["X","Y","Z"]] = points
    fullOut[["nX","nY","nZ"]] = norms
    fullOut.loc[:-1,["dX","dY","dZ"]] = delX

    for ii in range(numSgm-1):
        fullOut.loc[ii,["alpha"]] = np.arccos(
            np.round(np.dot(
                normVector(norms[ii, :]),
                normVector(norms[ii+1, :])
            ), decimals=10)
        )
        fullOut.loc[ii,["beta"]] = np.arccos(
            np.round(np.dot(
                normVector(norms[ii, :]),
                normVector(delX[ii, :])
            ), decimals=10)
        )
        if np.isnan(fullOut["alpha"][ii]) or np.isnan(fullOut["beta"][ii]):
            print(ii,
                    fullOut["alpha"][ii], normVector(norms[ii, :]), normVector(norms[ii+1, :]),
                    fullOut["beta"][ii], normVector(norms[ii, :]), normVector(delX[ii, :]),)
            raise Exception("Oops..")

        delXproj = projectPointsOnPlane(
            points=delX[ii,:].reshape(-1,3),
            planeC=np.array([0,0,0]).reshape(-1,3),
            planeN=normVector(norms[ii, :]).reshape(-1,3)
        )
        nProj = normVector(projectPointsOnPlane(
            points=norms[ii+1,:].reshape(-1,3),
            planeC=np.array([0,0,0]).reshape(-1,3),
            planeN=normVector(norms[ii, :]).reshape(-1,3)
        ))


        fullOut.loc[ii,["l1"]] = delXn[ii]*np.sin(fullOut["beta"][ii])
        fullOut.loc[ii,["hh"]] = delXn[ii]*np.cos(fullOut["beta"][ii])
        if np.tan(fullOut["alpha"][ii]) == 0.0:
            fullOut.loc[ii,["l2"]] = np.inf
            fullOut.loc[ii,["ll"]] = np.inf
            fullOut.loc[ii, ["lX","lY","lZ"]] = np.zeros(3)
        else:
            fullOut.loc[ii,["l2"]] = fullOut["hh"][ii]/np.tan(fullOut["alpha"][ii])
            fullOut.loc[ii,["ll"]] = np.linalg.norm(delXproj + fullOut["l2"][ii]*nProj)
            fullOut.loc[ii, ["lX","lY","lZ"]] = fullOut["l2"][ii]*nProj

        fullOut.loc[ii, ["pX","pY","pZ"]] = delXproj

    fullOut["rad"] = slicesRad

    normDiff = (fullOut["ll"][:-1])/(fullOut["rad"][:-1])

    return normDiff, fullOut

# =============================================================================
# ROTATION MATRIX FROM V3
# =============================================================================
def rotMatFromV3(v3, v1_0=None):
    """
    Build a right-handed rotation matrix whose third column is the normalized
    vector `v3`. The first column is chosen either from `v1_0` projected into
    the plane orthogonal to v3 or from a default direction when v1_0 is None.

    Returns a 3x3 rotation matrix with columns [v1, v2, v3].
    """
    v3 = normVector(v3)
    rM = np.empty(shape=[3,3])

    if v3[2]==0:
        if v1_0 is None:
            v2 = np.array([v3[1],-v3[0],0])
            v1 = np.cross(v2, v3)
        else:
            proj = projectionOnPlane(
                planePt=np.zeros(3), planeNm=v3, point=v1_0
            ).flatten()
            v1 = np.array([proj[0],proj[1],proj[2]])
    else:
        if v1_0 is None:
            v1x = 1
            v1y = 0
            # Plane equation in Cartesian coordinates
            # vNx*(x-P_x) + vNy*(y-P_y) +vNz*(z-P_z) = 0
            v1z = -(v3[0]*v1x)/v3[2]
            v1 = np.array([v1x,v1y,v1z])
            v1 = normVector(v1)
        else:
            v1 = projectionOnPlane(
                planePt=np.zeros(3), planeNm=v3, point=v1_0
            ).flatten()
            # v1x = proj[0]
            # v1y = proj[1]

    v2 = np.cross(v3, v1)
    rM[:,0] = v1
    rM[:,1] = v2
    rM[:,2] = v3

    return rM

# =============================================================================
# ROTATION ANGLES FROM V3
# =============================================================================
def rotationAnglesFromV3(v3, v1_0=None, degrees=False, matSeq="ZYX", flip=False):
    """
    Compute Euler rotation angles (and rotation matrix) that align the Z-axis
    with vector `v3`. Optionally provide `v1_0` to influence the X-axis direction.

    Returns (rotation_angles, rotation_matrix).
    """
    rM = rotMatFromV3(v3, v1_0=v1_0)
    rotation = findAnglesFromRotMat(
        rM, degrees=degrees, twoSols=False, matSeq=matSeq, flipV=flip
    )
    return rotation, rM

# =============================================================================
# Regularise point array based on minimum distance threshold
# =============================================================================
def regularisePtArray(points, minDistThr=None, fullOut=False):
    boolOut = np.ones(points.shape[0]).astype(bool)

    for ptI in range(points.shape[0]):
        if not boolOut[ptI]:
            continue
        if ptI == (points.shape[0]-1):
            dVec = distCartesian(points[ptI], points[0])
            boolOut[ptI] = dVec > minDistThr
            continue
        validPts = np.ones(points.shape[0]).astype(bool)
        validPts[:(ptI+1)] = 0
        dVec = distCartesian(points[ptI], points[validPts])
        boolOut[validPts] = dVec>minDistThr

    if fullOut:
        return points[boolOut], boolOut

    return points[boolOut]

# =============================================================================
# END OF FILE
# =============================================================================
