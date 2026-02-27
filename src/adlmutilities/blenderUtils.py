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
# Blender specific imports
import bpy
from bpy import data, ops, context, utils
from addon_utils import check, enable, modules
import addon_utils as aoUt
import mathutils
from mathutils import Vector
import bmesh
# Other imports
import numpy as np
import random
import string
import pymeshlab
import os
import shutil
from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlretrieve
import matplotlib.pyplot as plt
# Internal imports
from . import linAlg as laF
from . import fourierUtilities as fU
from .misc import printTitle

# =============================================================================
# GLOBAL VARIABLES
# =============================================================================
verboseLevel_global = 0

# =============================================================================
# PLOTTING CONFIGURATION
# =============================================================================
plt.rc('text', usetex=True)
plt.rc('font', family='serif')
plt.rc('xtick',labelsize=10)
plt.rc('ytick',labelsize=10)
plt.rc('text.latex', preamble=r'\usepackage{amsmath}')

# =============================================================================
# ENSURE OBJECT MODE
# =============================================================================
def ensure_object_mode(verbose=False) -> bool:
    """
    Ensure Blender is in OBJECT mode. If not, switch to OBJECT mode.

    Parameters
    - verbose (bool): if True, print error messages on failure.

    Returns
    - bool: True if Blender is in OBJECT mode after the call, False otherwise.
    """
    try:
        if context.mode != 'OBJECT':
            ops.object.mode_set(mode='OBJECT')
        return context.mode == 'OBJECT'
    except Exception as exc:
        if verbose:
            print("ensure_object_mode: failed to switch to OBJECT mode:", exc)
        return False

# =============================================================================
# Remove object from Blender scene
# =============================================================================
def objectRemoval(objName, verboseLevel=None):
    if verboseLevel is None:
        verboseLevel = verboseLevel_global
    if verboseLevel>0:
        print("         HOUSEKEEPING: Removing (or trying) object '%s'." % objName)
    try:
        data.objects.remove(data.objects[objName])
        if verboseLevel>0:
            print("                      REMOVED!")
    except:
        if verboseLevel>0:
            print("                      Not found!")
        pass

# =============================================================================
# CLEAN ALL OBJECTS FROM WORKSPACE
# =============================================================================
def deleteAll(verify=False, verboseLevel=None):
    """
    Remove all collections, objects and materials from the current Blender file.

    Parameters
    - verify (bool): must be True to actually perform deletion; otherwise no-op.
    - verboseLevel (int|None): verbosity override (falls back to module global).

    Returns
    - int: 1 if deletion performed, otherwise None.
    Side effects
    - Permanently deletes data.collections and data.materials entries.
    """
    if verboseLevel is None:
        verboseLevel = verboseLevel_global
    if verify:
        # ops.object.mode_set(mode='OBJECT')
        for col in data.collections:
            col.hide_viewport = False
            all_objects = col.objects[:]
            for obj in all_objects:
                context.view_layer.objects.active = obj
                if obj.hide_viewport == True:
                    obj.hide_viewport = False
            ops.object.select_all(action='SELECT')
            ops.object.delete(use_global=False)

            data.collections.remove(col)
        for obj in data.objects:
            objectRemoval(obj.name, verboseLevel=verboseLevel)
        for mat in data.materials:
            data.materials.remove(mat)
        return 1
    if verboseLevel>0:
        printTitle("No action taken. Confirmation with deleteAll(True) is required.")

# =============================================================================
# CHECK IF A UTILITY IS INSTALLED AND IF NOT, INSTALL IT
# =============================================================================
def install_blender_util(util_name, fileUrl, forceInstall=False):
    """
    Download and extract a Blender add-on zip into the user's script addons folder.

    Parameters
    - util_name (str): folder name for the addon.
    - fileUrl (str): URL to the zip file.
    - forceInstall (bool): if True, remove existing addon folder before install.

    Returns nothing. Creates addon folder and unzips contents.
    """
    user_scripts_path = utils.script_path_user()
    # addons_path = user_scripts_path
    addons_path = os.path.join(user_scripts_path, "addons")
    addon_path = os.path.join(addons_path, util_name)

    if forceInstall and os.path.exists(addon_path):
        shutil.rmtree(addon_path, ignore_errors=True)

    if not os.path.exists(addon_path):
        Path(addon_path).mkdir(exist_ok=True, parents=True)

        fileName = fileUrl.split("/")[-1]
        tgtFile = Path(os.path.join(addon_path, fileName))
        print(tgtFile.suffix)

        urlretrieve(fileUrl, tgtFile)
        # path, headers = urlretrieve(fileUrl, tgtFile)
        # for name, value in headers.items():
        #      print(name, value)


        # Extract the zip file
        with ZipFile(tgtFile, 'r') as zF:
            zF.extractall(addon_path)

# =============================================================================
# CHECK IF A UTILITY IS ENABLED AND IF NOT, ENABLE IT
# =============================================================================
utils_reference = {
    "print3d_toolbox" : {
        "url": "https://extensions.blender.org/download/sha256:454375e4cf08b1a9e2c0218dcfb86088be4deda703f6216dfaa6aad553ba6157/add-on-print3d-toolbox-v1.2.1.zip"
    }
}
def checkAndEnableUtil(util_name, seconRun=False):
    """
    Ensure a Blender utility (addon) is installed and enabled.

    Attempts to enable the addon; if not found it will try to install it using
    the URL found in utils_reference and then enable it on a second attempt.

    Parameters
    - util_name (str): addon module name
    - seconRun (bool): internal flag used on the recursive call

    Raises
    - Exception on failure to enable after attempting install.
    """
    utils.refresh_script_paths()
    is_enabled, is_loaded = check(util_name)

    if is_enabled and is_loaded:
        return
    try:
        # ops.preferences.addon_disable(module=util_name)
        ops.preferences.addon_enable(module=util_name)
    except:
        if seconRun:
            raise Exception("Failed to enable %s" %util_name)
        print("Add on not found. I'll try to install.")
        install_blender_util(util_name, utils_reference[util_name]["url"])
        print("Installation successful")
        checkAndEnableUtil(util_name, seconRun=True)


# =============================================================================
# LEGACY: INSTALL A BLENDER UTILITY
# =============================================================================
def install_blender_utilOld(util_name):
    """
    Legacy helper: check installed modules and enable an addon.

    NOTE: this function contains legacy behaviour and is not used by new code.
    Raises ImportError if the extension cannot be found.
    """
    #
    installed_modules = []
    for mod in aoUt.modules():
        installed_modules.append(mod.bl_info.get('name', "NO_NAME"))
    if util_name in util_name:
        return 0
    else:
        raise ImportError("Extension not found")
    #
    is_enabled, is_loaded = check(util_name)
    if is_enabled and is_loaded:
        return
    bpy.ops.preferences.addon_enable(module=util_name)

# =============================================================================
# CHECK IF A UTILITY IS ENABLED AND IF NOT, ENABLE IT
# =============================================================================
def enable_blender_util(util_name):
    """
    Enable an already-installed Blender addon.

    Returns a short string indicating whether the addon was already loaded or
    was just enabled.
    """
    is_enabled, is_loaded = aoUt.check(util_name)
    if is_enabled and is_loaded:
        return "Previously loaded"
    ops.preferences.addon_enable(module=util_name)
    return "Loaded"

# =============================================================================
# CHANGE AN OBJECT'S COLLECTION
# =============================================================================
def changeCollection(obj, targetCol, verbose=False):
    """
    Move an object to a specific collection by unlinking from current collections
    and linking to the provided targetCol.

    Parameters
    - obj (bpy.types.Object): object to move
    - targetCol (bpy.types.Collection): target collection
    - verbose (bool): print log messages when True
    """
    for existing_col in obj.users_collection:
        if verbose:
            print("changeCollection: Unlinking '%s' from collection '%s'."%(obj.name, existing_col.name))
        existing_col.objects.unlink(obj)
    if verbose:
        print("changeCollection: Linking '%s' to collection '%s'."%(obj.name, targetCol.name))
    targetCol.objects.link(obj)

# =============================================================================
# CUTTING OBJECT
# =============================================================================
class cutterObject(object):
    '''
    This class manages objects used for the multiple cuts and operations
    in cardiac geometries.
    '''
    validObjTypes = ("cube", "cylinder", "sphere",
                     "circle", "disc", "ngon",
                     "ngon3d", "double_circle")
    def __init__(self, objType,
                 name="object",
                 typing=None,
                 solid=True,
                 location=(0,0,0),      # Position
                 scale=(1,1,1),         # Size (x, y, z)
                 rotation=(0,0,0),      # Rotations angles in degrees
                 degrees=True,          # or Radians if degrees=False
                 tMat=None,
                 extension=1,
                 verbose=False):
        if objType not in self.validObjTypes:
            raise Exception("Invalid object type. Valid types are: ", self.validObjTypes)

        self.objType = objType
        self.verbose = verbose
        self.solid = solid
        self.setName(name, typing=typing)
        self.setScale(scale)
        self.setTransfMat(tMat=tMat, degrees=degrees)
        if self.tMat is None:
            self.setLocation(location)
            self.setRotation(rotation, degrees=degrees)
        self.setExtenstion(extension)
        if objType in ("circle", "disc", "ngon"):
            self.threeD = False
        else:
            self.threeD = True

    # SETTERS AND GETTERS
    def setName(self, name:str, typing=None):
        if typing is None:
            typing = self.objType
        self.name = "%s%s" % (name, typing.capitalize())
        if self.verbose or verboseLevel_global>1:
            print("- Setting object name to '%s'." % (self.name, ))

    def getName(self):
        return self.name

    def getCubeName(self):
        return '%s%s' % (self.name, self.objType)

    def setLocation(self, location:tuple):
        self.location = tuple(location)
        if self.verbose or verboseLevel_global>1:
            print("- Setting object '%s' location." % (self.name,))
            print('     Location:   (%+.10f, %+.10f, %+.10f)' % self.location)
    def getLocation(self):
        return self.location

    def setScale(self,scale):
        self.scale = tuple(scale)
        if self.verbose or verboseLevel_global>1:
            print("- Setting object '%s' dimensions." % (self.name,))
            print('     Scale:   (%+.10f, %+.10f, %+.10f)' % self.scale)

    def getScale(self):
        return self.scale

    def setRotation(self, rotation, degrees=True):
        self.rotation = np.array(rotation)
        if degrees:
            self.rotation = self.rotation*np.pi/180
        self.rotmat = laF.createRotationsMatrix(*self.rotation, fourByFour=False)
        self.normal = self.rotmat[:,2]
        if self.verbose or verboseLevel_global>1:
            print("- Setting object '%s' rotations." % (self.name,))
            print('     Rotations:   (%+.10f, %+.10f, %+.10f) [deg]' % tuple((180/np.pi)*self.rotation))

    def setTransfMat(self, tMat, degrees=True):
        self.tMat = tMat
        if tMat is None:
            return 0
        self.setLocation(location=tMat[0:3,3])
        self.setRotation(rotation=laF.findAnglesFromRotMat(rM=tMat[:3,:3], degrees=degrees, twoSols=False, matSeq="ZYX", flipV=True))

    def getRotation(self):
        return self.rotation

    def getRotMat(self):
        return self.rotmat

    def getNormal(self):
        return self.normal

    def setExtenstion(self,extension):
        self.extension = extension
    def getExtension(self):
        return self.extension

    # INITIALISE THE OBJECT
    def initialise(self, ngonVert=None, numVertices=128, fill_type=None, cP=None, triangulate=False, z3d=False):
        if self.verbose or verboseLevel_global>1:
            print("- Creating '%s' mesh." % (self.name,))
            if self.tMat is None:
                print('     Location:   (%+.10f, %+.10f, %+.10f)' % self.location)
                print('     Rotation:   (%+.10f, %+.10f, %+.10f)' % tuple(self.rotation))
            else:
                print('     Transformation: [')
                for row in self.tMat:
                    print('         [%+.10f, %+.10f, %+.10f, %+.10f]' % tuple(row))
                print('                     ]')
            print('     Dimensions: (%+.10f, %+.10f, %+.10f)' % self.scale)

        if self.objType == "cube":
            self.mesh = ops.mesh.primitive_cube_add(
                size=1, enter_editmode=False,
            )
            self.obj = context.scene.objects['Cube']
            self.obj.name = self.name
            if self.tMat is None:
                self.obj.scale = self.scale
                self.obj.rotation_euler = self.rotation
                self.obj.location = self.location
            else:
                scaleMat = np.eye(4)
                scaleMat[0,0] = self.scale[0]
                scaleMat[1,1] = self.scale[1]
                scaleMat[2,2] = self.scale[2]
                finalMat = np.matmul(self.tMat, scaleMat)
                self.obj.matrix_world = finalMat.T
        elif self.objType in ("cylinder", "ngon3d", "double_circle"):
            if self.objType == "ngon3d":
                vertices = ngonVert.shape[0]
                if fill_type is None:
                    fill_type = 'NOTHING'
                elif fill_type == 'TRIFAN':
                    fill_type = 'NGON'
                    triangulate = True
                self.mesh = ops.mesh.primitive_cylinder_add(
                    enter_editmode=False,
                    radius=0.5, depth=1, vertices=vertices,
                    end_fill_type=fill_type,
                )
                self.obj = context.scene.objects['Cylinder']
                ngonVert = (ngonVert, ngonVert)
            elif self.objType == "double_circle":
                ring_A = ngonVert[0]
                ring_B = ngonVert[1]
                if ring_A.shape[0] != ring_B.shape[0]:
                    raise Exception("double_circle: both rings must have the same number of vertices.")
                vertices = ring_A.shape[0]
                if fill_type is None:
                    fill_type = 'NOTHING'
                elif fill_type == 'TRIFAN':
                    fill_type = 'NGON'
                    triangulate = True
                self.mesh = ops.mesh.primitive_cylinder_add(
                    enter_editmode=False,
                    radius=0.5, depth=2, vertices=vertices,
                    end_fill_type=fill_type,
                )
                self.obj = context.scene.objects['Cylinder']
                ngonVert = (ring_A, ring_B)
            elif self.solid:
                self.mesh = ops.mesh.primitive_cylinder_add(
                    enter_editmode=False,
                    radius=0.5, depth=1, vertices=numVertices,
                    end_fill_type="TRIFAN",
                )
                self.obj = context.scene.objects['Cylinder']
            else:
                self.mesh = ops.surface.primitive_nurbs_surface_cylinder_add(
                    enter_editmode=False,
                    radius=0.5,
                )
                self.obj = context.scene.objects['SurfCylinder']
            self.obj.name = self.name
            # if self.objType == "ngon3d":
            if self.objType in ("ngon3d", "double_circle"):
                if fill_type in ('NOTHING', 'NGON'):
                    delI = 0
                else:
                    delI = 2
                for vI, vv in enumerate(self.obj.data.vertices):
                    # print("\nVertex %d: original coords = %f,%f,%f" % (vI, vv.co[0], vv.co[1], vv.co[2]))

                    if vI<delI:
                        vv.co = Vector(
                            np.array([0, 0, (2*(vI%2)-1)*0.5])
                        )
                    else:
                        rngI = (vI-delI)%2
                        pntI = (vI-delI)//2
                        xx = ngonVert[rngI][pntI]
                        if z3d:
                            zC = xx[2]
                        else:
                            zC = (2*(vI%2)-1)*0.5
                        vv.co = Vector(
                            np.array([xx[0], xx[1], zC])
                        )
                    # if vI>10:
                    #     raise Exception("Stopping after 10 vertices for debug.")
                    # print("Vertex %d: final coords = %f,%f,%f" % (vI, vv.co[0], vv.co[1], vv.co[2]))
            if self.tMat is None:
                self.obj.scale = self.scale
                self.obj.rotation_euler = self.rotation
                self.obj.location = self.location
            else:
                scaleMat = np.eye(4)
                scaleMat[0,0] = self.scale[0]
                scaleMat[1,1] = self.scale[1]
                scaleMat[2,2] = self.scale[2]
                finalMat = np.matmul(self.tMat, scaleMat)
                self.obj.matrix_world = finalMat.T

            ops.object.select_all(action='DESELECT')
            context.view_layer.objects.active = self.obj
            self.obj.select_set(True)
            ops.object.mode_set(mode='EDIT')
            ops.mesh.select_all(action='DESELECT')
            ops.mesh.select_mode(use_extend=False, use_expand=False, type='FACE')
            ops.mesh.select_all(action='SELECT')
            ops.mesh.normals_make_consistent(inside=False)
            ops.mesh.select_all(action='DESELECT')
            ops.object.mode_set(mode='OBJECT')

        elif self.objType == "sphere":
            if self.solid:
                self.mesh = ops.mesh.primitive_ico_sphere_add(
                    enter_editmode=False,
                    radius=0.5, subdivisions=5,
                )
                self.obj = context.scene.objects['Icosphere']
            else:
                self.mesh = ops.surface.primitive_nurbs_surface_sphere_add(
                    enter_editmode=False,
                    radius=0.5,
                )
                self.obj = context.scene.objects['SurfSphere']
            self.obj.name = self.name
            if self.tMat is None:
                self.obj.scale = self.scale
                self.obj.location = self.location
            else:
                scaleMat = np.eye(4)
                scaleMat[0,0] = self.scale[0]
                scaleMat[1,1] = self.scale[1]
                scaleMat[2,2] = self.scale[2]
                finalMat = np.matmul(self.tMat, scaleMat)
                self.obj.matrix_world = finalMat.T

        elif self.objType in ("circle", "disc", "ngon"):
            if self.objType == "circle":
                fill_type = 'NOTHING'
                vertices = numVertices
            elif self.objType == "ngon":
                if fill_type is None:
                    fill_type = 'NOTHING'
                elif fill_type == 'TRIFAN':
                    fill_type = 'NGON'
                    triangulate = True
                vertices = ngonVert.shape[0]
            else:
                fill_type = "NGON"
                vertices = numVertices

            if self.tMat is None:
                cLoc = self.location
                cRot = self.rotation
            else:
                cLoc = (0, 0, 0)
                cRot = (0, 0, 0)

            self.mesh = ops.mesh.primitive_circle_add(
                enter_editmode=False,
                radius=0.5, vertices=vertices, fill_type=fill_type,
                location=cLoc,
                rotation=cRot
            )

            self.obj = context.scene.objects['Circle']
            self.obj.name = self.name
            if self.objType == "ngon":
                if fill_type in ('NOTHING', 'NGON'):
                    delI = 0
                else:
                    delI = 1
                for vI, vv in enumerate(self.obj.data.vertices):
                    if delI>0 and vI == 0:
                        if cP is not None:
                            vv.co = Vector(cP)
                        continue
                    vv.co = Vector(ngonVert[vI-delI])

            if self.tMat is None:
                self.obj.scale = self.scale
                self.obj.rotation_euler = self.rotation
                self.obj.location = self.location
            else:
                scaleMat = np.eye(4)
                scaleMat[0,0] = self.scale[0]
                scaleMat[1,1] = self.scale[1]
                scaleMat[2,2] = self.scale[2]
                finalMat = np.matmul(self.tMat, scaleMat)
                self.obj.matrix_world = finalMat.T
        else:
            raise Exception("Invalid shape.")

        if triangulate:
            ops.object.select_all(action='DESELECT')
            context.view_layer.objects.active = self.obj
            self.obj.select_set(True)
            ops.object.mode_set(mode='EDIT')
            ops.mesh.quads_convert_to_tris()
            ops.object.mode_set(mode='OBJECT')
        '''
        Uncomment the following 5 lines to create small cubes to check for normal orientation.
        '''
        # locnew = self.location + 0.01*self.normal.transpose()
        # loc = (locnew[0,0],locnew[0,1],locnew[0,2])
        # ops.mesh.primitive_cube_add(size=0.002, enter_editmode=False, location=loc, rotation=self.rotation)
        # obj = context.scene.objects['Cube']
        # obj.name = '%sCubeB' % self.name

# =============================================================================
# SEPARATE FACES
# =============================================================================
def separateFacesAt(objName, P0, N0, R0=None, verboseLevel=None,
                     thresholdDist=1e-5, thresholdNorm=0.98, tgtPer=None,
                     delete=False, fix=False, name=None, separate=False,
                     debug=False):
    """
    Select and optionally separate faces of a mesh that lie close to a plane.

    The function finds faces of object `objName` whose centroids lie within
    `thresholdDist` of the plane defined by point(s) P0 and normal(s) N0 and
    whose normals align (abs(dot) > thresholdNorm) with the plane normal.
    Matching faces are selected and, depending on flags, their vertices can be
    snapped to the plane (`fix=True`), the selected region can be separated
    into a new object, and the separated object optionally deleted.

    Parameters
    - objName (str): name of the target Blender mesh object.
    - P0 (array-like or Nx3): point(s) on the plane(s). Accepts multiple planes.
    - N0 (array-like or Nx3): normal vector(s) of the plane(s). Accepts multiple.
    - R0 (float or sequence|None): in-plane radius filter(s). If provided, only
      faces whose projected in-plane distance < R0 are considered. Can be None.
    - verboseLevel (int|None): verbosity override (falls back to module global).
    - thresholdDist (float): maximum perpendicular distance from plane to consider.
    - thresholdNorm (float): minimum absolute dot(face_normal, plane_normal) to consider.
    - tgtPer (optional): when provided, attempts to preserve edge vertices listed by tgtPer.
    - delete (bool): if True, remove the separated object after separation.
    - fix (bool): if True, snap matching vertices to the plane (make coplanar).
    - name (str|None): name to assign to the separated object; if None a default
      is used based on the source object name.
    - separate (bool): if True, split the separated region into loose parts.
    - debug (bool): if True, print debug information.

    Returns
    - int: 1 if no faces matched (no separation performed), 0 on successful
      separation or deletion. Side effects: edits mesh geometry, creates/removes
      Blender objects and switches object/edit modes.
    """
    if verboseLevel is None:
        verboseLevel = verboseLevel_global
    # Retrieve the target object from name
    splitObj = data.objects[objName]
    # Make sure P0 and N0 are arrays in the right format
    #   (this allows for multiple plane definitions)
    P0 = np.array(P0).reshape(-1,3)
    N0 = np.array(N0).reshape(-1,3)
    if R0 is None:
        R0 = [None for _ in P0]
    else:
        R0 = np.array(R0).reshape(-1,1)

    # Select the object
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = splitObj
    splitObj.select_set(True)
    ops.object.mode_set(mode='EDIT')
    msh = splitObj.data

    # Transformation matrices
    tM = splitObj.matrix_world
    tMI = tM.copy()
    tMI.invert()

    # Make a bmesh object,
    bm = bmesh.from_edit_mesh(msh)

    # Retrieve faces and vertices information
    faces = bm.faces
    faces.ensure_lookup_table()
    edges = bm.edges
    edges.ensure_lookup_table()
    verts = bm.verts
    verts.ensure_lookup_table()

    # Put these in the right coordinates as numpy arrays
    faceCentres = np.empty((len(faces), 3))
    faceNormals = np.empty_like(faceCentres)
    for fI, ff in enumerate(faces):
        faceCentres[fI, :] = np.array(tM @ ff.calc_center_median_weighted())
        faceNormals[fI, :] = np.array(ff.normal)

    edgeVerts = [[], []]
    if tgtPer is not None:
        ops.mesh.select_mode(use_extend=False, use_expand=False, type='EDGE')
        ops.mesh.select_all(action='DESELECT')
        ops.mesh.edges_select_sharp(sharpness=60*np.pi/180)
        for eI, ee in enumerate(edges):
            if ee.select:
                meanPt = np.array( tM @ (0.5 * (ee.verts[0].co + ee.verts[1].co)))
                for vv in ee.verts:
                    if vv.index not in edgeVerts[0]:
                        edgeVerts[0].append(vv.index)
                        edgeVerts[1].append(vv.index)

    ops.mesh.select_mode(use_extend=False, use_expand=False, type='FACE')
    ops.mesh.select_all(action='DESELECT')

    countSelected = 0
    stats = {}
    for ii, (pp, nn, rr) in enumerate(zip(P0, N0, R0)):
        # Let's just make sure nn has norm 1
        nn = np.dot((1/np.linalg.norm(nn)),nn).reshape(1,3)
        pp = pp.reshape(1,3)

        # The face vectors from the cap centre
        pToP0Vecs = faceCentres - pp
        # The projection of these vectors on the normal
        nProjVecs = np.dot(nn, pToP0Vecs.T).T*nn
        # The rejection vector (in-plane)
        nRejcVecs = pToP0Vecs - nProjVecs

        # The distances
        distInPlane = np.linalg.norm(nRejcVecs, axis=1)
        distToPlane = np.linalg.norm(nProjVecs, axis=1)

        # Filter the faces
        if rr is None:
            boolInPlane = np.bool_(np.ones_like(distInPlane))
        else:
            boolInPlane = distInPlane < rr
        boolToPlane = np.logical_and(
            distToPlane<thresholdDist,
            np.abs(np.dot(faceNormals, nn.reshape(3,1))).flatten()>thresholdNorm
        )
        validFaces = np.where(np.logical_and(boolInPlane, boolToPlane))[0]

        vertexToFix = []
        faceAreasOr = np.empty(len(validFaces))
        for fN, fI in enumerate(validFaces):
            faces[fI].select = True
            countSelected += 1
            faceAreasOr[fN] = faces[fI].calc_area()
            for vv in faces[fI].verts:
                if vv.index not in vertexToFix:
                    vertexToFix.append(vv.index)

        if not fix:
            continue

        stats[ii] = faceAreaStatistics(areas=faceAreasOr)

        # Fix points to make sure faces are really flat with plane
        pp = pp.flatten()
        nn = nn.flatten()
        for vI in vertexToFix:
            # The point original coordinates
            Pg = np.array(tM @ verts[vI].co)

            # if tgtPer is not None and vI in edgeVerts:

            # A vector from the opening centre to the point
            PgTpP0 = Pg - pp
            # Its projection on the normal
            proj = np.dot(PgTpP0, nn)*nn
            # The point projected on the plane
            Pg_prime = Pg - proj

            # Assign new value to point, considering the transformation matrix
            verts[vI].co  = tMI @ Vector(Pg_prime)

    if countSelected>0:
        ops.mesh.separate(type='SELECTED')
    ops.object.mode_set(mode='OBJECT')
    if debug:
        print("separateFacesAt: Selected %d faces for separation." % countSelected)
    if countSelected == 0:
        return 1

    if delete:
        data.objects.remove(data.objects[splitObj.name+'.001'])
        return 0
    else:
        ops.object.select_all(action='DESELECT')
        data.objects[splitObj.name+'.001'].select_set(True)
        for obj in context.selected_objects:
            if name is not None:
                obj.name = name
            else:
                obj.name = splitObj.name+'.SEP'
                name  = splitObj.name+'.SEP'

    if not separate:
        return 0

    # Break it into separate surfaces
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = data.objects[name]
    data.objects[name].select_set(True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.separate(type='LOOSE')
    ops.object.mode_set(mode='OBJECT')

    # Rename the caps
    countCaps = 0
    for obj in data.objects:
        if obj.name.startswith(name):
            obj.name = splitObj.name + "_Sep%03d" % countCaps
            if verboseLevel>1:
                print("Created surface %s" % obj.name)
            countCaps += 1

# =============================================================================
# FACE CENTRES AND NORMALS
# =============================================================================
def getFacesAndNormals(objName):
    """
    Return arrays of face centres, face normals and face areas for an object.

    The object is read in EDIT mode with bmesh and world transforms are applied.

    Parameters
    - objName (str): Blender object name

    Returns
    - (faceCentres, faceNormals, faceAreaVal): numpy arrays with shape (n_faces,3),
      (n_faces,3), and (n_faces,) respectively.
    """
    theObj = data.objects[objName]

    ops.object.select_all(action='DESELECT')
    theObj.select_set(True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.select_mode(use_extend=False, use_expand=False, type='FACE')
    ops.mesh.select_all(action='DESELECT')

    msh = theObj.data

    # Transformation matrices
    tM = theObj.matrix_world
    tMI = tM.copy()
    tMI.invert()

    # Make a bmesh object,
    bm = bmesh.from_edit_mesh(msh)

    # Retrieve faces and vertices information
    faces = bm.faces
    faces.ensure_lookup_table()


    # Put these in the right coordinates as numpy arrays
    faceCentres = np.empty((len(faces), 3))
    faceNormals = np.empty_like(faceCentres)
    faceAreaVal = np.empty(len(faces))
    for fI, ff in enumerate(faces):
        faceCentres[fI, :] = np.array(tM @ ff.calc_center_median_weighted())
        faceNormals[fI, :] = np.array(ff.normal)
        faceAreaVal[fI] = ff.calc_area()

    ops.object.mode_set(mode='OBJECT')
    return faceCentres, faceNormals, faceAreaVal

# =============================================================================
# ALINGN FLAT FACE NORMALS
# =============================================================================
def correctFaceNormals(objName, n):
    """
    Ensure face normals on object `objName` point consistently and, if the mean
    normal is opposite to the provided vector `n`, flip all normals.

    Parameters
    - objName (str): Blender object name
    - n (iterable): reference normal vector (length 3)
    """
    ops.object.select_all(action='DESELECT')
    data.objects[objName].select_set(True)
    ops.object.transform_apply(location=False, rotation=True, scale=True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.select_all(action='DESELECT')
    ops.mesh.select_mode(use_extend=False, use_expand=False, type='FACE')
    ops.mesh.select_all(action='SELECT')
    ops.mesh.normals_make_consistent(inside=False)
    bm = bmesh.from_edit_mesh(data.objects[objName].data)
    meanN = 0
    faces = bm.faces
    for face in faces:
        meanN += np.array(face.normal)
    meanN *= (1/len(faces))

    if np.dot(n,meanN)<0:
        ops.mesh.select_all(action='DESELECT')
        ops.mesh.select_mode(use_extend=False, use_expand=False, type='FACE')
        ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.flip_normals()

    ops.object.mode_set(mode='OBJECT')

# =============================================================================
# FORCE POINTS TO BE ON A GIVEN PLANE
# =============================================================================
def forcePointsToPlane(points, ):
    """
    Placeholder utility: project a set of points onto a plane.

    Parameters
    - points (iterable): Nx3 points

    Returns
    - projected points (currently unimplemented)
    """
    pass

# =============================================================================
# GET SURFACE AREA
# =============================================================================
def getSurfaceArea(objName):
    """
    Compute the total surface area of a mesh object (sum of face areas).

    Parameters
    - objName (str): Blender mesh object name

    Returns
    - float: total area (world-space)
    Raises
    - Exception: if computed area is effectively zero.
    """
    ops.object.select_all(action='DESELECT')
    data.objects[objName].select_set(True)
    ops.object.mode_set(mode='EDIT')
    bm = bmesh.from_edit_mesh(data.objects[objName].data)

    area = sum(f.calc_area() for f in bm.faces)
    # area2 = sum(abs(f.calc_area()) for f in bm.faces)
    # print("\narea=",area,
    #       "\narea2=", area2)
    ops.object.mode_set(mode='OBJECT')
    if area<1e-12:
        raise Exception("Zero area!")

    return area

# =============================================================================
# GET EXTERNAL PERIMETER FROM OPEN SURFACE
# =============================================================================
def getMultPerimeter(objName, sort=True, edges=False):
    """
    Extract multiple perimeters from an open surface by selecting non-manifold
    edges, separating them and returning perimeters for each separate object.

    Parameters
    - objName (str): source object name
    - sort (bool): pass-through to getPerimeter
    - edges (bool): pass-through to getPerimeter

    Returns
    - list of numpy arrays: perimeter point sets for each opening
    """
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = data.objects[objName]
    data.objects[objName].select_set(True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.select_all(action='DESELECT')
    ops.mesh.select_mode(use_extend=False, use_expand=False, type='EDGE')
    ops.mesh.select_non_manifold()
    ops.mesh.separate(type='SELECTED')
    ops.object.mode_set(mode='OBJECT')


    ops.object.select_all(action='DESELECT')
    data.objects[objName+'.001'].select_set(True)
    for obj in context.selected_objects:
        obj.name = "Temporary_Perimeter"

    # Break it into separate surfaces
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = data.objects['Temporary_Perimeter']
    data.objects['Temporary_Perimeter'].select_set(True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.separate(type='LOOSE')
    ops.object.mode_set(mode='OBJECT')

    prmPts = []
    for obj in data.objects:
        if obj.name.startswith("Temporary_Perimeter"):
            prmPts.append(getPerimeter(objName=obj.name, sort=sort, edges=edges))
            data.objects.remove(obj)

    return prmPts

# =============================================================================
# GET EXTERNAL PERIMETER FROM OPEN SURFACE
# =============================================================================
def getPerimeter(objName, sort=True, sortByAngle=False, edges=False, sortMode=None):
    """
    For flat surfaces only. Returns the perimeter points ordered as a ring.
    Works for concave/non-convex contours by traversing the boundary-edge graph.

    Sorting options:
      - sortMode=None (legacy): follows (sort, sortByAngle) inputs:
            sort=False -> no sorting
            sort=True, sortByAngle=True -> angle sort (default legacy behaviour)
            sort=True, sortByAngle=False -> graph traversal sort
      - sortMode='none'  -> no sorting (return unordered unique perimeter points)
      - sortMode='angle' -> sort points by angle in best-fit plane around centroid
      - sortMode='graph' -> order points by traversing boundary-edge graph (works for concave)
    If edges=True return edge midpoints instead of vertex coordinates.
    """
    # select object and prepare bmesh
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = data.objects[objName]
    data.objects[objName].select_set(True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.select_all(action='DESELECT')
    ops.mesh.select_mode(use_extend=False, use_expand=False, type='EDGE')
    ops.mesh.select_non_manifold()
    mesh = data.objects[objName].data
    tM = data.objects[objName].matrix_world
    bm = bmesh.from_edit_mesh(mesh)


    verts = bm.verts
    verts.ensure_lookup_table()

    # collect boundary edges (non-manifold)
    boundary_edges = []
    for ee in bm.edges:
        if not ee.is_manifold:
            v0 = ee.verts[0].index
            v1 = ee.verts[1].index
            boundary_edges.append((v0, v1))

    # Nothing found
    if len(boundary_edges) == 0:
        ops.object.mode_set(mode='OBJECT')
        raise Exception("No boundary edges found in object %s" % objName)

    # Build adjacency map and edge set
    adj = {}
    edge_set = set()
    for a, b in boundary_edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
        edge_set.add((min(a, b), max(a, b)))

    visited_edges = set()
    loops = []

    # Helper to consume an edge and walk a chain/loop
    def walk_from_edge(a, b):
        seq = [a, b]
        visited_edges.add((min(a, b), max(a, b)))
        # walk forward
        while True:
            prev, cur = seq[-2], seq[-1]
            neighs = adj.get(cur, [])
            next_candidate = None
            for n in neighs:
                ekey = (min(cur, n), max(cur, n))
                if n != prev and ekey not in visited_edges:
                    next_candidate = n
                    break
            if next_candidate is None:
                # try to close to start (for loops)
                if seq[0] in adj.get(seq[-1], []):
                    # closing edge present but maybe already marked
                    pass
                break
            seq.append(next_candidate)
            visited_edges.add((min(cur, next_candidate), max(cur, next_candidate)))
            # prevent infinite loops
            if len(seq) > len(edge_set) + 5:
                break
        return seq

    # Build all sequences by consuming edges
    for a, b in list(edge_set):
        if (a, b) in visited_edges:
            continue
        seq = walk_from_edge(a, b)
        # try walking backwards to extend to maximal chain (in case we started in middle)
        if len(seq) >= 2:
            while True:
                start = seq[0]
                neighs = adj.get(start, [])
                found = False
                for n in neighs:
                    ekey = (min(start, n), max(start, n))
                    if ekey not in visited_edges:
                        back_seq = walk_from_edge(n, start)
                        seq = back_seq + seq[1:]
                        found = True
                        break
                if not found:
                    break
        loops.append(seq)

    # choose the longest loop/chain by geometric length
    def loop_length(loop_idx_list):
        coords = [np.array(tM @ verts[i].co) for i in loop_idx_list]
        if len(coords) < 2:
            return 0.0
        coords = np.array(coords)
        dists = np.linalg.norm(coords[1:] - coords[:-1], axis=1)
        # if closed (first connected to last) include closing segment
        if loop_idx_list[0] in adj.get(loop_idx_list[-1], []):
            dists = np.append(dists, np.linalg.norm(coords[0] - coords[-1]))
        return dists.sum()

    best_loop = max(loops, key=loop_length)

    # Prepare points (from vertex indices) or edge midpoints (if edges=True)
    if edges:
        pts = []
        closed = (best_loop[0] in adj.get(best_loop[-1], []))
        for i in range(len(best_loop)):
            a = best_loop[i]
            if closed:
                b = best_loop[(i + 1) % len(best_loop)]
            else:
                b = best_loop[i + 1] if (i + 1) < len(best_loop) else None
            if b is None:
                continue
            pa = np.array(tM @ verts[a].co)
            pb = np.array(tM @ verts[b].co)
            pts.append(0.5 * (pa + pb))
        pts = np.array(pts)
    else:
        pts = np.array([np.array(tM @ verts[i].co) for i in best_loop])

    ops.object.mode_set(mode='OBJECT')

    # Determine sort mode (backwards compatible)
    if sortMode is None:
        if not sort:
            mode = 'none'
        else:
            mode = 'angle' if sortByAngle else 'graph'
    else:
        mode = str(sortMode).lower()
        if mode not in ('none', 'angle', 'graph'):
            raise ValueError("Invalid sortMode '%s'. Use 'none','angle' or 'graph'." % sortMode)

    if mode == 'none' or pts.size == 0:
        return pts

    if mode == 'graph':
        # pts already in graph traversal order (best_loop). Ensure consistent winding:
        # use shoelace signed area to determine winding
        area_signed = laF.shoelaceArea(pts, signed=True)
        if area_signed < 0:
            pts = pts[::-1]
        return pts

    # mode == 'angle'
    # Project to best-fit plane and order by angle around centroid to form a ring
    cP, v1, v2, v3, _ = laF.svdOnPoints(pts, makeCartesian=True)
    tMatA = laF.createTransformationMatrix(v1, v2, v3, cP)
    tMatB = np.linalg.inv(tMatA)
    local = laF.applyTransformation(xx=pts[:,0], yy=pts[:,1], zz=pts[:,2], tMatrix=tMatB, merOut=True)
    angles = np.arctan2(local[:,1], local[:,0])
    order = angles.argsort()
    pts = pts[order]
    # Ensure positive winding using shoelace signed area
    area_signed = laF.shoelaceArea(pts[:,:2], signed=True)
    if area_signed < 0:
        pts = pts[::-1]
    return pts

# =============================================================================
# GENERATE A DUCT CONNECTING TWO OPENINGS
# =============================================================================
def makeDuct(bezierPnts, d0, dEnd=None,  diamMult=None, thickness=0, thicknessMult=None,
             numSgm=150, cubic=False, name="segm", layerNames=None, prevsSol=None, reuseSol=None,
             addCaps=True, returnInOut=False, returnRings=False, isIn=False, mergeOuterShells=False,
             flare=False, flareStart=None, flareEnd=None, flareLen=0, flareSpacing=0,
             d0pts=None, adjustBySize=False, edgeSize=1e-3, superCyl=False,
             v1_0=None, tMat0=None, endCircular=True, trimRange=None, bezierAnalysis=False,
             debug=False):
    """
    Generate a tubular duct mesh connecting two openings described by a Bézier
    centerline. Creates ring cutters, bridges edge loops and optionally creates
    cap geometry for inlet/outlet.

    Parameters (summary)
    - bezierPnts: control points for centreline (Nx3)
    - d0: initial diameter (float)
    - dEnd: end diameter (float)
    - numSgm: number of segments along the duct
    - thickness: wall thickness scalar or array
    - many other optional parameters control shape and output behaviour

    Returns:
    - Depending on flags, may return dictionaries of inlet/outlet geometry or
      created object names. Most common behaviour returns 0 on success.
    """
    # Initialise a dictionary for returning points if required
    if returnInOut or returnRings:
        inOutGeom = {}


    if prevsSol is None:
        # Verify thickness input
        thickness = np.array(thickness).flatten()
        if np.all(thickness>0):
            thickness = np.append([0], thickness)
        if thickness.size == 1:
            addCaps = False

        # Define parameters for flaring using default values, if missing inputs
        if flareStart is None:
            flareStart = numSgm - 2

        if flareEnd is None:
            flareEnd = numSgm - 1

        if diamMult is None:
            diamMult = np.ones(numSgm)

        if thicknessMult is None:
            thicknessMult = np.ones(numSgm)

        # If sizing is prescribed,
        if adjustBySize:
            # Get the Bézier points with high resolution
            points = laF.bezierCurve(bezierPnts=bezierPnts, cubic=cubic, numPts=10*numSgm, fstD=False)

            newNum = int(
                ((1/edgeSize)*np.linalg.norm(
                    points[1:,:] - points[:-1,:], axis=1
                ).sum()).round() +1
            )
            # Adjust the number of segments
            flareEnd = min(round(flareEnd*newNum/numSgm), newNum-1)
            flareStart = min(round(flareStart*newNum/numSgm), flareEnd-1)

            # Adjust the trimRange variale if needed
            if trimRange is not None:
                trimRange = (
                    int(round(newNum*trimRange[0]/numSgm)),
                    int(round(newNum*(trimRange[-1]+1)/numSgm)),
                )

            numSgm = newNum

            # Adjust the multiplier array
            diamMult = np.interp(np.arange(numSgm)/numSgm, np.arange(diamMult.size)/diamMult.size, diamMult)
            thicknessMult = np.interp(np.arange(numSgm)/numSgm, np.arange(thicknessMult.size)/thicknessMult.size, thicknessMult)

            numVertices = None
        else:
            # This variable is only used for fully circular ducts
            numVertices = 64


        # Calculate the segment diameters
        segmDiam = np.ones(numSgm)*d0

        # Make any flaring adjustments
        if flare:
            tValsOrig = None
            tValsRefn = None
            if flareLen>0 or flareSpacing>0:
                # Let's guesstimate a mean spacing
                points, tValsOrig = laF.bezierCurve(
                    bezierPnts=bezierPnts, cubic=cubic, numPts=numSgm, fstD=False, returnT=True
                )
                segmDist = laF.distCartesian(points[:-1,:], points[1:,:])
                # t value at flareEnd
                flareEndT = tValsOrig[flareEnd]
                # A mean distance value
                meanDp = segmDist.mean()
                # The original length of the flared section
                flareLenOrig = segmDist[flareStart:(flareEnd-1)].sum()

            if flareSpacing>0:
                if not flareLen>0:
                    flareLenTgt = flareLenOrig
                else:
                    flareLenTgt = flareLen
                # And compute a refined set of points
                numRefSegm = 50*numSgm*max(int(round(meanDp/flareSpacing)),2)
                pointsRef, tValsRef = laF.bezierCurve(
                    bezierPnts=bezierPnts, cubic=cubic, fstD=False,
                    numPts=numRefSegm, returnT=True
                )
                # Distance between refined points
                segmDist = laF.distCartesian(pointsRef[:-1,:], pointsRef[1:,:])
                # Total distance
                extLength = segmDist.sum()
                #
                tValsRefn = [flareEndT]
                pntIn = np.absolute(tValsRef-flareEndT)
                flareEndInd = np.where(pntIn==pntIn.min())[0][0]
                pntIn = flareEndInd

                flrLn = 0
                while flrLn<flareLenTgt and pntIn>0:
                    segLen = 0
                    while segLen<flareSpacing:
                        pntIn -= 1
                        segLen += segmDist[pntIn]

                    flrLn += segLen
                    if pntIn<flareEndInd:
                        tValsRefn.append(tValsRef[pntIn])

                # Reverse list
                tValsRefn.reverse()
                # Make it a Numpy array
                tValsRefn = np.array(tValsRefn)
            elif flareLen>0:
                # This one only updates flareStart so that the lenght is >= flareLen
                flareStart = flareEnd
                flrLn = 0
                while flrLn<flareLen and flareStart>0:
                    flareStart -= 1
                    flrLn += segmDist[flareStart]


            if flareStart is None:
                flareStart = int(0.75*numSgm)
            elif flareStart>=flareEnd:
                flareStart = flareEnd - 1

            if dEnd is None:
                dEnd = 1.25*d0

        if flare:
            flareN = np.linspace(0, 1, flareEnd-flareStart, endpoint=False)
            segmDiam[flareStart:flareEnd] += (dEnd-d0)*0.5*(1.0 - np.cos(np.pi*flareN))
            segmDiam[flareEnd:] = dEnd

        if trimRange is None:
            trimRange = range(numSgm)
        else:
            trimRange = range(trimRange[0], trimRange[-1])

    else:
        # Just use values provided in a dictionary
        dEnd = prevsSol["dEnd"]
        cubic = prevsSol["cubic"]
        flare = prevsSol["flare"]
        flareStart = prevsSol["flareStart"]
        flareEnd = prevsSol["flareEnd"]
        numSgm = prevsSol["numSgm"]
        thickness = prevsSol["thickness"]
        if diamMult is None:
            diamMult = prevsSol["diamMult"]
        else:
            diamMult = np.interp(np.arange(numSgm)/numSgm, np.arange(diamMult.size)/diamMult.size, diamMult)
        if thicknessMult is None:
            thicknessMult = prevsSol["thicknessMult"]
        elif thicknessMult.size > 0:
            thicknessMult = np.interp(np.arange(numSgm)/numSgm, np.arange(thicknessMult.size)/thicknessMult.size, thicknessMult)
        numVertices = prevsSol["numVertices"]
        segmDiam = prevsSol["segmDiam"]
        trimRange = prevsSol["trimRange"]
        v1_0 = prevsSol["v1_0"]
        tMat0 = prevsSol["tMat0"]

    # Analyse diameters and rotations between segments
    if bezierAnalysis:
        if thickness.size > 0:
            thickness = thickness.max()
        else:
            thickness = 0.0
        return laF.bezierAnalysis(
            bezierPnts=bezierPnts, slicesRad=(0.5*(segmDiam*diamMult)+(thickness*thicknessMult)),
            numSgm=numSgm, cubic=cubic
        )

    if prevsSol is None:
        # Calculate the FULL Bézier curve to be utilised
        points, norms, rotAngles, tMatrices = laF.bezierAndRotations(
            bezierPnts=bezierPnts, refX=v1_0, tMat0=tMat0,
            cubic=cubic, numPts=numSgm,  fullOut=True, debug=False
        )

        if flare and tValsRefn is not None:
            initInd = np.absolute(tValsOrig - tValsRefn[0])
            initInd = np.where(initInd==initInd.min())[0][0]

            newPts = []
            newNrm = []
            newRot = []
            newMat = []
            for ii in range(initInd):
                newPts.append(points[ii,:])
                newNrm.append(norms[ii,:])
                newRot.append(rotAngles[ii,:])
                newMat.append(tMatrices[ii,:,:])
            flareStart = len(newPts)

            for ii, tV in enumerate(tValsRefn):
                i0 = np.where(tValsOrig<=tV)[0][-1]
                if i0 == (tValsOrig.size-1):
                    mult = 0
                    i1 = i0
                else:
                    i1 = i0 + 1
                    mult = (tV - tValsOrig[i0]) / (tValsOrig[i1] - tValsOrig[i0])

                newPts.append(
                    points[i0,:]*(1-mult) + mult*points[i1,:]
                )

                newNrm.append(
                    norms[i0,:]*(1-mult) + mult*norms[i1,:]
                )
                newRot.append(
                    rotAngles[i0,:]*(1-mult) + mult*rotAngles[i1,:]
                )
                newMat.append(
                    tMatrices[i0,:,:]*(1-mult) + mult*tMatrices[i1,:,:]
                )
            flareEnd = len(newPts)
            if tValsRefn[-1]<1:
                # TODO: Test the code:
                # initInd = np.where(tValsOrig>tValsRefn[-1])[0][0]
                initInd = np.absolute(tValsOrig - tValsRefn[-1])
                initInd = np.where(initInd==initInd.min())[0][0] + 1
                for ii in range(initInd, numSgm):
                    newPts.append(points[ii,:])
                    newNrm.append(norms[ii,:])
                    newRot.append(rotAngles[ii,:])
                    newMat.append(tMatrices[ii,:,:])

            points = np.array(newPts)
            norms = np.array(newNrm)
            rotAngles = np.array(newRot)
            tMatrices = np.array(newMat)
            newNum = len(newPts)
            # Adjust the segmDiam variable
            segmDiam = np.ones(newNum)*d0
            flareN = np.linspace(0, 1, flareEnd-flareStart, endpoint=False)
            segmDiam[flareStart:flareEnd] += (dEnd-d0)*0.5*(1.0 - np.cos(np.pi*flareN))
            segmDiam[flareEnd:] = dEnd
            # Adjust the trimRange variable
            trA = trimRange[0]
            if trimRange[-1] == (numSgm-1):
                trB = newNum
            else:
                trB = int(round(newNum*(trimRange[-1]+1)/numSgm))
            trimRange = range(trA, trB)
            # Adjust the numSgm variable
            numSgm = newNum
            # Adjust the diamMult variable
            diamMult = np.interp(np.arange(numSgm)/numSgm, np.arange(diamMult.size)/diamMult.size, diamMult)
            thicknessMult = np.interp(np.arange(numSgm)/numSgm, np.arange(thicknessMult.size)/thicknessMult.size, thicknessMult)

    else:
        # Use values provided in prevsSol
        points = prevsSol["points"]
        norms = prevsSol["norms"]
        rotAngles = prevsSol["rotAngles"]
        tMatrices = prevsSol["tMatrices"]

    if prevsSol is not None:
        # The pt coordinates
        objType = prevsSol["objType"]
        if objType == "ngon":
            endCircular = prevsSol["endCircular"]
            d0pts = prevsSol["d0pts"]
            circPts0 = prevsSol["circPts0"]
            circPts1 = prevsSol["circPts1"]
            fourrier_data = prevsSol["fourrier_data"]
    else:
        objType = "ngon"
        if isinstance(d0pts, np.ndarray):
            d0pts_list = []
            for _ in thickness:
                d0pts_list.append(d0pts)
            d0pts = d0pts_list
        elif d0pts is None or len(d0pts)==0:
            d0pts = [None for _ in thickness]
            # d0pts = []
            objType = "circle"
            endCircular = False

        fourrier_data = [None for _ in d0pts]
        circPts0 = [None for _ in thickness]
        circPts1 = [None for _ in thickness]
        for lI, pts in enumerate(d0pts):
            # Determine if the points are clockwise or counter-clockwise
            area_signed = laF.shoelaceArea(pts[:,0:2], signed=True)
            isClockwise = area_signed<0
            #
            # if mergeOuterShells:
            #
            if debug:
                print("  Computing Fourier coeffs for layer %d" % (lI))
            # Calculate Fourier coefficients for the shape
            n_coef = pts.shape[0]//2 + 1
            cP = np.mean(pts, axis=0)
            if debug:
                print("    Center point : %.6f, %.6f, %.6f" % (cP[0], cP[1], cP[2]))
                cPB = np.mean(pts[:,0:2]-cP[:2], axis=0)
                print("    Center point 2D: %.6f, %.6f" % (cPB[0], cPB[1]))
            distanceBased = True
            # regVerts = regularisePtArray(
            #     points,
            #     minDistThr
            # )
            coeff = fU.dftOnVerts(verts=pts[:,0:2]-cP[:2], nCoeff=n_coef, useDistance=distanceBased, debug=debug)
            circlesParams = fU.coeffToCircleParams(coeff=coeff)
            fourrier_data[lI] = {
                "numVertices": pts.shape[0],
                "n_coef": n_coef,
                "coeff": coeff,
                "circlesParams": circlesParams,
                "cP": cP,
                "isClockwise": isClockwise,
                # "minCoeffs": 8,
                "minCoeffs": max(8, int(round(n_coef*0.5))),
                "maxCoeffs": int(round(n_coef*0.75)),
                # "maxCoeffs": n_coef,
                # "maxCoeffs": min(40, n_coef),
                "distanceBased": distanceBased,
                "orig_t": coeff["orig_t"]
            }
            if lI>0:
                distToPrev = laF.distCartesian(pts[0,:], d0pts[0])
                indexOffset = np.argmin(distToPrev)
                tFourOffset = fourrier_data[0]["coeff"]["cumLengths"][indexOffset, 1]
                fourrier_data[lI]["offset_index"] = indexOffset
                fourrier_data[lI]["tFour_offset"] = tFourOffset
                fourrier_data[lI]["vertex_ratio"] = fourrier_data[0]["numVertices"]/pts.shape[0]

            if not endCircular:
                continue

            #
            phi0_0 = np.arctan2(pts[:,1], pts[:,0])
            # Circle 0 - align with start points
            circPts0[lI] = np.zeros_like(pts)
            circPts0[lI][:, 0] = 0.5*np.cos(phi0_0)
            circPts0[lI][:, 1] = 0.5*np.sin(phi0_0)

            # Circle 1 -
            # Compute the points with less Fourier coefficients
            if mergeOuterShells and lI>0:
                fData = fourrier_data[0]
                if fData["distanceBased"]:
                    tFour_temp = np.linspace(0, 1, fourrier_data[lI]["numVertices"], endpoint=True)
                    offset_val = fourrier_data[lI]["tFour_offset"]
                    max_val = 1.0
                else:
                    tFour_temp = np.arange(fourrier_data[lI]["numVertices"])*fourrier_data[lI]["vertex_ratio"]
                    offset_val = fourrier_data[lI]["offset_index"]
                    max_val = fData["numVertices"]
                # Reverse direction if needed
                if fData["isClockwise"] != fourrier_data[lI]["isClockwise"]:
                    tFour_temp = np.flip(tFour_temp)
                # Apply offset
                tFour_temp += offset_val
                # Wrap around
                tFour_temp %= max_val
                # Convert to integer indices
                if not fData["distanceBased"]:
                    tFour_temp = np.round(tFour_temp).astype(int)
            else:
                fData = fourrier_data[lI]
                if fData["distanceBased"]:
                    tFour_temp = np.linspace(0, 1, fourrier_data[lI]["numVertices"], endpoint=True)
                else:
                    tFour_temp = np.arange(fourrier_data[lI]["numVertices"])
            lPts_temp = np.zeros((fourrier_data[lI]["numVertices"], 3))
            for ptI, tF in enumerate(tFour_temp):
                lPts_temp[ptI, 0:2] = fU.calculatePoints(
                    coeff=fData["coeff"],
                    circlesParams=fData["circlesParams"],
                    time=tF,
                    numCoeff=4
                )
            # lPts_temp += fData["cP"]

            phi = np.arctan2(lPts_temp[:,1], lPts_temp[:,0])
            circPts1[lI] = np.zeros_like(pts)
            circPts1[lI][:, 0] = 0.5*np.cos(phi)
            circPts1[lI][:, 1] = 0.5*np.sin(phi)

    if objType == "circle" and returnRings:
        phi = np.pi*np.linspace(-1,1,numVertices,endpoint=False)
        genCircPts = np.zeros((numVertices,3))
        genCircPts[:, 0] = 0.5*np.cos(phi)
        genCircPts[:, 1] = 0.5*np.sin(phi)

    if isinstance(reuseSol, dict):
        # Just use values provided in a dictionary
        reuseSol["dEnd"] = dEnd
        reuseSol["cubic"] = cubic
        reuseSol["flare"] = flare
        reuseSol["flareStart"] = flareStart
        reuseSol["flareEnd"] = flareEnd
        reuseSol["diamMult"] = diamMult
        reuseSol["numSgm"] = numSgm
        reuseSol["numVertices"] = numVertices
        reuseSol["segmDiam"] = segmDiam
        reuseSol["trimRange"] = trimRange
        reuseSol["points"] = points
        reuseSol["norms"] = norms
        reuseSol["rotAngles"] = rotAngles
        reuseSol["tMatrices"] = tMatrices
        reuseSol["v1_0"] = v1_0
        reuseSol["tMat0"] = tMat0
        reuseSol["thickness"] = thickness
        reuseSol["thicknessMult"] = thicknessMult
        # The pt coordinates
        reuseSol["objType"] = objType
        if objType == "ngon":
            reuseSol["endCircular"] = endCircular
            reuseSol["d0pts"] = d0pts
            reuseSol["fourrier_data"] = fourrier_data
            reuseSol["circPts0"] = circPts0
            reuseSol["circPts1"] = circPts1


    if objType == "ngon" and mergeOuterShells:
        mixF_merge = np.zeros(points.shape[0])
        seq_dist = laF.distCartesian(points[:-1,:], points[1:,:])
        mixF_merge[1:] = np.cumsum(seq_dist)
        merge_end = int(round(flareStart*2/3))
        dNorm = 1 / mixF_merge[merge_end]
        mixF_merge *= dNorm
        mixF_merge = 0.5*(1.0 - np.cos(np.pi*mixF_merge))
        mixF_merge[merge_end:] = 1

    # if debug:
    #     print("Duct generation parameters:")
    #     print("  Number of segments : %d" % numSgm)
    #     print("Merge segment index: %d" % merge_end)
    #     print("Flare start segment: %d" % flareStart)
    #     print("Flare end   segment: %d" % flareEnd)

    if objType == "ngon" and endCircular:
        mixF_circ = np.zeros(points.shape[0])
        seq_dist = laF.distCartesian(points[:-1,:], points[1:,:])
        if mergeOuterShells:
            seq_dist[:(merge_end-1)] = 0
        mixF_circ[1:] = np.cumsum(seq_dist)

        dNorm = 1 / mixF_circ[flareStart]
        mixF_circ *= dNorm
        mixF_circ = 0.5*(1.0 - np.cos(np.pi*mixF_circ))
        mixF_circ[flareStart:] = 1
        # mixF_circ = np.sqrt(mixF_circ)
        # mixF_circ = mixF_circ**2

    if layerNames is None and isinstance(name, str):
        if thickness.size>1:
            layerNames = []
            for ii in range(thickness.size):
                layerNames.append("%s_l%02d" % (name, ii))
        else:
            layerNames = [name, ]

    #
    ringObjects = {}
    ringVertPts = {}
    debugObjecs = {}

    for lI, (lT, lN) in enumerate(zip(thickness, layerNames)):
        for sI in range(numSgm):
            if sI not in trimRange:
                continue

            # Calculate the ring diameter including thickness
            diamL = segmDiam[sI]*diamMult[sI] + 2*lT*thicknessMult[sI]
            # Target ring area
            areaL = np.pi*(0.25*diamL*diamL)
            if debug:
                print("\nGenerating ring for layer %d, segment %d" % (lI, sI))
                print("  Base diameter   : %.6f" % segmDiam[sI])
                print("  Diameter mult.  : %.6f" % diamMult[sI])
                print("  Thickness       : %.6f" % lT)
                print("  Thickness mult. : %.6f" % thicknessMult[sI])
                print("  Target diameter : %.6f" % diamL)
                print("  Target area     : %.6f" % areaL)
            if objType == "ngon":
                if lI not in ringVertPts:
                    ringVertPts[lI] = {}

                if not mergeOuterShells or sI == 0:
                # if debug or sI == 0:
                    lPtsFinal = d0pts[lI] * diamL
                elif mergeOuterShells and sI <= merge_end:
                    # Retrieve Fourier data for this layer
                    fData1 = fourrier_data[lI]
                    new_num_coeffs = int(round(fData1["minCoeffs"] + fData1["maxCoeffs"]*(merge_end - sI + 1)/(merge_end)))
                    # new_num_coeffs = fData1["n_coef"]
                    # Recalculate points for layer lI
                    lPts1 = np.zeros((fData1["numVertices"], 3))
                    if fData1["distanceBased"]:
                        tFour1 = np.linspace(0, 1, fData1["numVertices"], endpoint=True)
                    else:
                        tFour1 = np.arange(fData1["numVertices"])
                    tFour1 = fData1["orig_t"]*(1 - mixF_merge[sI]) + mixF_merge[sI]*tFour1
                    # if debug:
                    #     tFour1 = fData1["orig_t"]
                    for ptI, tF  in enumerate(tFour1):
                        lPts1[ptI, :2] = fU.calculatePoints(
                            coeff=fData1["coeff"],
                            circlesParams=fData1["circlesParams"],
                            time=tF,
                            numCoeff=new_num_coeffs
                        )
                    meanPt = np.mean(lPts1, axis=0)
                    lPts1[:,0:2] -= meanPt[0:2]
                    lPts1[:,0:2] += fData1["cP"][:2] #*(1 - mixF_merge[sI])
                    lPts1 *= diamL
                    # if debug: # and lI==0:
                    #     print("\nMerging layer %d at segment %d using factor %.4f with %d coefficients" % (
                    #         lI, sI, mixF_merge[sI], new_num_coeffs
                    #     ))
                    #     print("Original center point : %.6f, %.6f, %.6f" % (fData1["cP"][0], fData1["cP"][1], fData1["cP"][2]))
                    #     meanPt = np.mean(lPts1, axis=0)
                    #     print("     Recalculated mean : %.6f, %.6f, %.6f" % (meanPt[0], meanPt[1], meanPt[2]))
                    # meanPt = np.mean(lPts1, axis=0)
                    # lPts1[:,0:2] -= meanPt[0:2]
                    # lPts1[:,0:2] += fData1["cP"][:2]*(1 - mixF_merge[sI])
                    # if debug:
                    #     meanPt = np.mean(lPts1, axis=0)
                    #     print("  Corrected mean point : %.6f, %.6f, %.6f" % tuple(meanPt))


                    # if not debug and lI>0:
                    if lI>0:
                        # Retrieve diameter for layer 0
                        diam0 = segmDiam[sI]*diamMult[sI]
                        # If merging outer shells, retrieve layer 0 Fourier data
                        fData0 = fourrier_data[0]
                        new_num_coeffs = int(round(fData0["minCoeffs"] + fData0["maxCoeffs"]*(merge_end - sI + 1)/(merge_end)))
                        # new_num_coeffs = fData0["n_coef"]
                        # Recalculate points for layer lI using layer 0 Fourier data
                        lPts0 = np.zeros((fData1["numVertices"], 3))
                        # A time array for layer 0, adjusted for offset and vertex ratio
                        if fData1["distanceBased"]:
                            tFour0 = np.linspace(0, 1, fData1["numVertices"], endpoint=True)
                            offset_val = fData1["tFour_offset"]
                            max_val = 1.0
                        else:
                            tFour0 = np.arange(fData1["numVertices"]) * fData1["vertex_ratio"]
                            offset_val = fData1["offset_index"]
                            max_val = fData0["numVertices"]
                        tFour0 = fData1["orig_t"]*(1 - mixF_merge[sI]) + mixF_merge[sI]*tFour0
                        # if debug:
                        #     tFour0 = fData1["orig_t"]*1.0
                        #     if not fData1["distanceBased"]:
                        #         tFour0 *= fData1["vertex_ratio"]
                        # Reverse if needed
                        if fData0["isClockwise"]^fData1["isClockwise"]:
                            # Clockwise vs counter-clockwise
                            tFour0 = np.flip(tFour0)
                        # Apply offset
                        tFour0 += offset_val
                        # Wrap around and convert to integer indices if needed
                        tFour0 %= max_val
                        # if not fData1["distanceBased"]:
                        #     tFour0 = np.round(tFour0).astype(int)
                        # Compute points
                        for ptI, tF  in enumerate(tFour0):
                            lPts0[ptI, :2] = fU.calculatePoints(
                                coeff=fData0["coeff"],
                                circlesParams=fData0["circlesParams"],
                                time=tF,
                                numCoeff=new_num_coeffs
                            )
                        meanPt = np.mean(lPts0, axis=0)
                        lPts0[:,0:2] -= meanPt[0:2]
                        # lPts0[:,0:2] += fData0["cP"][:2]*(1 - mixF_merge[sI])
                        lPts0[:,0:2] += fData0["cP"][:2]
                        lPts0 *= diam0 #/diamL
                        lPts1 = lPts1*(1 - mixF_merge[sI]) + mixF_merge[sI]*lPts0

                    if debug and lI==0:
                        print("Merging layer %d at segment %d using factor %.4f with %d coefficients" % (
                            lI, sI, mixF_merge[sI], new_num_coeffs
                        ))

                    lPtsFinal = diamL*d0pts[lI]*(1 - mixF_merge[sI]) + mixF_merge[sI]*lPts1

                    lPtsFinal = laF.scalePolygonToArea(
                        points=lPtsFinal,
                        target_area=areaL,
                        radius_based=False, vectorBased=True, displace=False,
                        return_scale=False, debug=debug
                    )

                # if debug:
                #     endCircular = False
                if endCircular and sI >= flareStart:
                    ringVertPts[lI][sI] = circPts1[lI]*diamL
                elif endCircular and mergeOuterShells:
                    # lCir = circPts0[lI]*(1 - mixF_circ[sI]) + circPts1[lI]*mixF_circ[sI]
                    lCir = circPts1[lI]*diamL
                    ringVertPts[lI][sI] = lPtsFinal*(1 - mixF_circ[sI]) + mixF_circ[sI]*lCir
                elif endCircular:
                # elif endCircular and mergeOuterShells and sI>merge_end:
                    lCir = circPts0[lI]*diamL
                    ringVertPts[lI][sI] = lPtsFinal*(1 - mixF_circ[sI]) + mixF_circ[sI]*lCir
                else:
                    ringVertPts[lI][sI] = lPtsFinal
                # if mergeOuterShells and sI>0:
                #     ringVertPts[lI][sI][:,:2], newScale = laF.scalePolygonToArea(
                #         points=ringVertPts[lI][sI][:,:2]*diamL,
                #         target_area=areaL,
                #         radius_based=False, vectorBased=True, displace=False,
                #         return_scale=False, debug=debug
                #     )
                #     ringVertPts[lI][sI][:,:2] *= 1/diamL
                diamL = 1.0 # To avoid scaling again below

            # Initialise dictionary for ring objects
            if lI not in ringObjects:
                ringObjects[lI] = {}

            # Create ring object
            if not superCyl:
                ringObjects[lI][sI] = cutterObject(
                    name=str(sI), objType=objType, typing="Circ"+lN,
                    scale=tuple(diamL*np.ones(3)),
                    tMat=tMatrices[sI, :, :],
                )
                if objType == "ngon":
                    ringObjects[lI][sI].initialise(ngonVert=ringVertPts[lI][sI], numVertices=numVertices)
                else:
                    ringObjects[lI][sI].initialise(numVertices=numVertices)

            elif sI > 0:
                ringObjects[lI][sI] = cutterObject(
                    name=str(sI), objType="double_circle", typing="DoubleCirc"+lN,
                    scale=tuple(np.ones(3)),
                    tMat=np.eye(4),
                )
                ringPtsCurr = laF.applyTransformation(
                    points=ringVertPts[lI][sI]*diamL,
                    tMatrix=tMatrices[sI, :, :],
                    sepOut=False,
                    merOut=True
                )
                ringObjects[lI][sI].initialise(ngonVert=(ringPtsPrev, ringPtsCurr), z3d=True)
                ringPtsPrev = ringPtsCurr
            else:
                ringPtsPrev = laF.applyTransformation(
                    points=ringVertPts[lI][sI]*diamL,
                    tMatrix=tMatrices[sI, :, :],
                    sepOut=False,
                    merOut=True
                )
            # if debug and sI==0:
            #     debugObjecs[(lI, sI)] = cutterObject(
            #         name="debug_%s_%04d" % (lN, sI), objType=objType, typing="",
            #         scale=tuple(diamL*np.ones(3)),
            #         tMat=tMatrices[sI, :, :],
            #     )

            if not returnRings:
                continue

            diamL = segmDiam[sI]*diamMult[sI] + 2*lT*thicknessMult[sI]
            if objType == "ngon":
                ngonVert = np.copy(ringVertPts[lI][sI])
            else:
                ngonVert = np.copy(genCircPts)*diamL

            tM = tMatrices[sI, :, :]
            label = "tM_%04d_In" % sI

            # # Scale the ngon vertices
            # ngonVert[:,0] = ngonVert[:,0] * diamL
            # ngonVert[:,1] = ngonVert[:,1] * diamL

            label = "ring_%04d_%s" % (sI, lN)
            transfPts = laF.applyTransformation(
                points=ngonVert,
                tMatrix=tM,
                sepOut=False,
                merOut=True
            )
            if sI not in inOutGeom:
                inOutGeom[sI] = {}
            inOutGeom[sI][label] = {}
            inOutGeom[sI][label]["rngInd"] = sI
            inOutGeom[sI][label]["tM"] = tM
            inOutGeom[sI][label]["diam"] = diamL
            inOutGeom[sI][label]["orignPts"] = ngonVert
            inOutGeom[sI][label]["transfPts"] = transfPts

    for lI, (lT, lN) in enumerate(zip(thickness, layerNames)):

        lObjs = ringObjects[lI]
        lVert = ringVertPts[lI]
        objNames = []

        for sI, mO in enumerate(lObjs):
            # if objType == "ngon" and superCyl:
            #     pass
            # elif objType == "ngon":
            #     ngonVert = lVert[mO]
            # else:
            #     ngonVert = None

            # lObjs[mO].initialise(ngonVert=ngonVert, numVertices=numVertices)

            if (lI, mO) in debugObjecs:
                debugObjecs[(lI, mO)].initialise(ngonVert=ngonVert, numVertices=numVertices)

            objNames.append(lObjs[mO].name)

            if returnInOut and lI==0:
                if mO==0:
                    inOutGeom[mO]["bndA_In"] = getPerimeter(objNames[-1], edges=False)
                elif mO==(numSgm-1):
                    inOutGeom[mO]["bndB_In"] = getPerimeter(objNames[-1], edges=False)
            elif returnInOut and lI==(thickness.size-1):
                if mO==0:
                    inOutGeom[mO]["bndA_Out"] = getPerimeter(objNames[-1], edges=False)
                elif mO==(numSgm-1):
                    inOutGeom[mO]["bndB_Out"] = getPerimeter(objNames[-1], edges=False)

        ops.object.select_all(action='DESELECT')
        context.view_layer.objects.active = data.objects[objNames[-1]]
        for oN in objNames:
            data.objects[oN].select_set(True)
        ops.object.join()

        ops.object.mode_set(mode='EDIT')
        ops.mesh.bridge_edge_loops(
            type='SINGLE', use_merge=False,
            merge_factor=0.5, twist_offset=0, number_cuts=0,
            interpolation='LINEAR', smoothness=5.0,
            profile_shape_factor=0.0, profile_shape='INVERSE_SQUARE'
        )
        ops.object.mode_set(mode='OBJECT')
        ops.object.origin_set(type='ORIGIN_CENTER_OF_MASS', center='MEDIAN')
        ops.object.transform_apply(location=False, rotation=True, scale=True)

        # Name the single surface
        ops.object.select_all(action='DESELECT')
        data.objects[objNames[-1]].select_set(True)
        context.selected_objects[0].name = lN

        if addCaps and lI==0:
            inGeomName = lN
        elif addCaps and lI==(thickness.size-1):
            ouGeomName = lN

    if not addCaps:
        if returnInOut or returnRings:
            return inOutGeom
        else:
            return 0

    endInfo = {
        "_BndA":   [points[trimRange[0],:],    -norms[trimRange[0],:]],
        "_BndB":   [points[trimRange[-1],:],   norms[trimRange[-1],:]],
    }

    for layerName in (inGeomName, ouGeomName):
    # for loc in ( "_In", "_Out"):
        # Get the perimeters of the openings
        createCaps(targetObjectName=layerName, justPerimeters=True)

        ops.object.select_all(action='DESELECT')
        # maxVert = 0
        labelTempList = []
        for obj in data.objects:
            if obj.name.startswith(layerName +'_Cap'):
                labelTempList.append(obj.name)

        for bI, objName in enumerate(labelTempList):
            shapePts = getPerimeter(objName, edges=False)
            meanPt = np.mean(shapePts, axis=0)
            minDist = 1e6
            for bnd in endInfo:
                ptDist = np.linalg.norm(endInfo[bnd][0]-meanPt)
                if ptDist<minDist:
                    minDist = ptDist
                    newName = bnd
            data.objects[objName].name = "Per" + layerName + newName

    for bnd in endInfo:
        ops.object.select_all(action='DESELECT')
        context.view_layer.objects.active = data.objects["Per" + inGeomName + bnd]
        data.objects["Per" + inGeomName + bnd].select_set(True)
        data.objects["Per" + ouGeomName + bnd].select_set(True)
        ops.object.join()
        ops.object.mode_set(mode='EDIT')
        ops.mesh.bridge_edge_loops(
            type='SINGLE', use_merge=False,
            merge_factor=0.5, twist_offset=0, number_cuts=0,
            interpolation='LINEAR', smoothness=5.0,
            profile_shape_factor=0.0, profile_shape='INVERSE_SQUARE'
        )
        ops.mesh.select_all(action='DESELECT')
        ops.mesh.select_mode(use_extend=False, use_expand=False, type='FACE')
        ops.mesh.select_all(action='SELECT')
        ops.mesh.normals_make_consistent(inside=False)
        ops.object.mode_set(mode='OBJECT')
        ops.object.origin_set(type='ORIGIN_CENTER_OF_MASS', center='MEDIAN')
        ops.object.transform_apply(location=False, rotation=True, scale=True)
        # Rename
        data.objects["Per" + inGeomName + bnd].name = name + bnd
        # Check orientation and flip if needed
        correctFaceNormals(name + bnd, laF.normVector(endInfo[bnd][1]))


    if returnInOut:
        return inOutGeom
    else:
        return 0

# =============================================================================
# FORCE EDGE CORRESPONDENCE IN DUCTS
# =============================================================================
def forceEdgeCorrespondence(obj, edge1, edge2):
    """
    Placeholder: enforce correspondence between two edges (for duct stitching).

    Parameters
    - obj: Blender object or name
    - edge1, edge2: edge definitions or indices

    Returns nothing. Currently unimplemented.
    """
    pass
# =============================================================================
# FIX EDGES MAKING THEM COPLANAR
# =============================================================================
def fixEdges(objName, P0, N0, R0=None, thresholdDist=1e-4,):
    """
    Move vertices whose positions lie within thresholdDist of the plane defined
    by (P0,N0) and within radius R0 so that they become coplanar with the plane.

    Parameters
    - objName (str): mesh object name
    - P0 (iterable): point on plane
    - N0 (iterable): plane normal
    - R0 (float|None): in-plane radius filter (None -> no radial filtering)
    - thresholdDist (float): max perpendicular distance to snap to plane

    Side effects: edits mesh vertex coordinates in EDIT mode.
    """
    # Retrieve the target object from name
    splitObj = data.objects[objName]
    # Make sure P0 and N0 are arrays in the right format
    #   (this allows for multiple plane definitions)
    P0 = np.array(P0).reshape(-1,3)
    N0 = np.array(N0).reshape(-1,3)
    if R0 is None:
        R0 = [None for _ in P0]
    else:
        R0 = np.array(R0).reshape(-1,1)

    # Select the object
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = splitObj
    splitObj.select_set(True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.select_mode(use_extend=False, use_expand=False, type='EDGE')
    ops.mesh.select_all(action='DESELECT')
    msh = splitObj.data

    # Transformation matrices
    tM = splitObj.matrix_world
    tMI = tM.copy()
    tMI.invert()

    # Make a bmesh object,
    bm = bmesh.from_edit_mesh(msh)

    # Retrieve faces and vertices information
    verts = bm.verts
    verts.ensure_lookup_table()
    vertsArray = np.empty((len(verts), 3))
    for vI, vrt in enumerate(verts):
        vertsArray[vI, :] = np.array(tM @ vrt.co)

    for ii, (pp, nn, rr) in enumerate(zip(P0, N0, R0)):
        # Let's just make sure nn has norm 1
        nn = np.dot((1/np.linalg.norm(nn)),nn).reshape(1,3)
        pp = pp.reshape(1,3)

        # The face vectors from the cap centre
        pToP0Vecs = vertsArray - pp
        # The projection of these vectors on the normal
        nProjVecs = np.dot(nn, pToP0Vecs.T).T*nn
        # The rejection vector (in-plane)
        nRejcVecs = pToP0Vecs - nProjVecs

        # The distances
        distInPlane = np.linalg.norm(nRejcVecs, axis=1)
        distToPlane = np.linalg.norm(nProjVecs, axis=1)

        # Filter the faces
        if rr is None:
            boolInPlane = np.bool_(np.ones_like(distInPlane))
        else:
            boolInPlane = distInPlane < rr
        boolToPlane = distToPlane<thresholdDist

        vertexToFix = np.where(np.logical_and(boolInPlane, boolToPlane))[0]

        # Fix points to make sure faces are really flat with plane
        pp = pp.flatten()
        nn = nn.flatten()
        for vI in vertexToFix:
            # The point original coordinates
            Pg = vertsArray[vI,:]

            # A vector from the opening centre to the point
            PgTpP0 = Pg - pp
            # Its projection on the normal
            proj = np.dot(PgTpP0, nn)*nn
            # The point projected on the plane
            Pg_prime = Pg - proj

            # Assign new value to point, considering the transformation matrix
            verts[vI].co  = tMI @ Vector(Pg_prime)

    ops.object.mode_set(mode='OBJECT')

# =============================================================================
# CUT OBJECT USING A DISC
# =============================================================================
def cutWithDisc(targetObjectName:str, discProperties:dict, verboseLevel:int=None,
                deleteCutter=True, ngonVert=None, ngon_fourier=None,
                attempt:int=1, max_attempts:int=10,
                growth_len:float=0.0, scale_factor:float=1.1,
                normal_growth:bool=True, grow_on_radius:bool=False,
                crash_on_fail=True, debug=False):
    """
    Cut a mesh with a disc-shaped (or custom-ngon) cutter and keep the largest piece.

    This routine constructs a cutter (cylinder or custom ngon), performs a boolean
    difference (target - cutter), separates loose pieces, and preserves the largest
    remaining fragment (by vertex count). If the cut produces an undesired number
    of fragments (not exactly two), the function will retry with an enlarged cutter
    up to `max_attempts`, scaling the cutter size by `scale_factor` each retry.
    Optionally a Fourier-smoothed ngon boundary may be used via `ngonVert`/`ngon_fourier`.

    Parameters
    - targetObjectName (str): name of the mesh to cut (must exist in Blender).
    - discProperties (dict): cutter properties. Required keys:
        - "cutPoint" (3-tuple): a point on the cutting plane.
        - "cutNormal" (3-tuple): plane normal (world space).
        - "cutW" (float): cutter width (diameter) in Blender units.
        - "cutH" (float): cutter half-height (depth) in Blender units.
        - "max_dimn" (float): maximum dimension used for perimeter snapping.
      Optional keys:
        - "rMat" (3x3 array): full rotation+translation matrix (if provided, overrides rotation/location).
        - "v1_0" (3-tuple): reference direction used when orienting custom ngon.
    - verboseLevel (int|None): verbosity override (falls back to module global).
    - deleteCutter (bool): remove the cutter object after a successful cut.
    - ngonVert (np.ndarray|None): custom boundary points (Nx3) for an ngon cutter.
    - ngon_fourier (dict|None): precomputed Fourier data for progressive refinement.
    - attempt (int): current attempt number (used internally for recursion).
    - max_attempts (int): maximum retry attempts before giving up.
    - growth_len (float): additive growth to cutter radius when refining.
    - scale_factor (float): multiplicative scale applied to cutter width on each retry.
    - crash_on_fail (bool): when True raise RuntimeError if all attempts fail.
    - debug (bool): enable additional debug prints.

    Returns
    - (bool, int): tuple (success, attempts_used).
        - success (bool): True if a final piece was accepted, False otherwise.
        - attempts_used (int): number of attempts performed.

    Side effects
    - Creates temporary objects (backup, cutter), may call meshLabFix, separateFacesAt and fixEdges,
      applies and removes modifiers, renames and may delete Blender objects.
    - Leaves target object replaced by the chosen largest fragment on success.

    Exceptions
    - RuntimeError: raised when `crash_on_fail` is True and the operation fails after all attempts.

    Notes
    - The algorithm picks the largest fragment by vertex count as the "kept" piece.
    - The function is designed for robust cutting of anatomical/complex meshes where a single
      boolean operation may fragment the target; automatic retries attempt to produce the
      expected two-piece outcome.
    """
    if debug:
        verboseLevel = 10
    elif verboseLevel is None:
        verboseLevel = verboseLevel_global
    randomStr = "".join(random.choices(
                string.ascii_uppercase+string.digits, k=12))

    # Backup original object so we can restore in case of retry
    targetObject = data.objects[targetObjectName]
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = targetObject
    targetObject.select_set(True)
    ops.object.duplicate()
    # duplicated object becomes active/selected
    backup_obj = context.selected_objects[0]
    backup_name = "backup_cut_%s__%s" % (targetObjectName, randomStr)
    backup_obj.name = backup_name

    # - The plane normal
    discNrm = np.array(discProperties["cutNormal"])
    # Disc location
    discLoc = np.array(discProperties["cutPoint"]) + 0.5*discProperties["cutH"]*discNrm
    if "rMat" in discProperties:
        tMat = np.eye(4)
        tMat[:3,:3] = discProperties["rMat"]
        tMat[:3,3] = discLoc
    else:
        tMat = None
    current_scale_factor = scale_factor**(attempt - 1)
    # - The cutting disc
    if ngonVert is None:
        if tMat is None:
            rotation, _ = laF.rotationAnglesFromV3(
                discNrm, degrees=True, flip=True
            )

            cuttingCyl = cutterObject(
                name=randomStr, objType="cylinder", typing="",
                scale=(
                    discProperties["cutW"]*current_scale_factor,
                    discProperties["cutW"]*current_scale_factor,
                    discProperties["cutH"]
                ),
                location=discLoc,
                rotation=rotation
            )
        else:
            cuttingCyl = cutterObject(
                name=randomStr, objType="cylinder", typing="",
                scale=(
                    discProperties["cutW"]*current_scale_factor,
                    discProperties["cutW"]*current_scale_factor,
                    discProperties["cutH"]
                ),
                tMat=tMat
            )
        cuttingCyl.initialise()
    else:
        if attempt == 1:
            ngonVert[:, :2] *= discProperties["cutW"]

        if ngon_fourier is None:
            n_coef = ngonVert.shape[0]//2 + 1
            coeff = fU.dftOnVerts(verts=ngonVert[:,0:2], nCoeff=n_coef)
            circ_part = fU.coeffToCircleParams(coeff=coeff)
            ngon_fourier = {
                "coeff": coeff,
                "circlesParams": circ_part,
                "n_coef": n_coef
            }

        if normal_growth:
            cp = np.mean(ngonVert, axis=0)
            growth_dir = np.zeros_like(ngonVert)
            closed_loop = np.allclose(ngonVert[0,:], ngonVert[-1,:])
            if debug:
                print(ngonVert.shape[0], ngonVert.shape[0]-closed_loop)
                print(ngonVert.shape[0]-1*closed_loop)
            mean_mult = 0.0
            for vv in range(ngonVert.shape[0]-closed_loop):
                # if vv == 0:
                #     if closed_loop:
                #         iPrev = ngonVert.shape[0]-2
                #     else:
                #         iPrev = ngonVert.shape[0]-1
                # else:
                #     iPrev = vv-1
                if vv == (ngonVert.shape[0]-1):
                    if debug:
                        print("  Setting iNext for last point in open loop (%d)" % vv)
                    iNext = 0
                else:
                    iNext = vv+1
                    if vv == (ngonVert.shape[0]-2) and closed_loop and debug:
                        print("  Setting iNext for last point in closed loop (%d)" % vv)
                # A vector along the edge
                edge_vec = ngonVert[iNext,:] - ngonVert[vv,:]
                edge_vec[2] = 0
                # A vector from centre to edge mid-point
                edge_mean = 0.5*(ngonVert[iNext,:] + ngonVert[vv,:]) - cp
                edge_mean[2] = 0
                # Compute edge normal
                edge_norm = np.cross(discNrm, edge_vec)
                # Ensure normal points outward
                if np.dot(edge_norm, edge_mean)<0:
                    # edge_norm = -edge_norm
                    mean_mult -= 1.0
                else:
                    mean_mult += 1.0
                # Normalize
                edge_norm *= 1/np.linalg.norm(edge_norm)
                growth_dir[vv,:] = 0.5*edge_norm
                growth_dir[iNext,:] = 0.5*edge_norm
            if closed_loop:
                growth_dir[0, :] += growth_dir[-1, :]
                growth_dir[-1, :] = growth_dir[0, :]
            if mean_mult<0:
                growth_dir = -growth_dir

            ngonVert += growth_len*current_scale_factor*growth_dir
        elif grow_on_radius:
            if debug:
                print("  Growing cutter ngon for attempt %d with scale factor %.4f and growth length %.4f" % (
                    attempt, current_scale_factor, growth_len
                ))
            alpha = np.arctan2(ngonVert[:,1], ngonVert[:,0])
            radius = np.linalg.norm(ngonVert[:,0:2], axis=1)
            radius += growth_len*current_scale_factor
            ngonVert[:,0] = radius*np.cos(alpha)
            ngonVert[:,1] = radius*np.sin(alpha)
        elif attempt > 1:
            if debug:
                print("  Refining cutter ngon for attempt %d with scale factor %.4f and growth length %.4f" % (
                    attempt, current_scale_factor, growth_len
                ))
            if growth_len>0:
                tgtArea = np.pi*((0.5*discProperties["cutW"]+growth_len*current_scale_factor)**2)
            else:
                tgtArea = np.pi*((0.5*discProperties["cutW"]*current_scale_factor)**2)
            ngonVert[:,:2]= laF.scalePolygonToArea(
                points=ngonVert[:, :2],
                target_area=tgtArea,
                displace=True, debug=debug
            )

        if tMat is None:
            rotation, _ = laF.rotationAnglesFromV3(
                discNrm, v1_0=discProperties["v1_0"], degrees=True, flip=True
            )
            cuttingCyl = cutterObject(
                name=randomStr, objType="ngon3d", typing="",
                scale=(
                    1.0,
                    1.0,
                    discProperties["cutH"]
                ),
                location=discLoc,
                rotation=rotation
            )
        else:
            cuttingCyl = cutterObject(
                name=randomStr, objType="ngon3d", typing="",
                scale=(
                    1.0,
                    1.0,
                    discProperties["cutH"]
                ),
                tMat=tMat
            )
        #
        refineRate = 2
        theNgon = np.zeros(((refineRate)*ngonVert.shape[0], 3))
        multArr = np.linspace(0,1,refineRate, endpoint=False).reshape(refineRate, 1)
        for ii in range(ngonVert.shape[0]):
            if ii == (ngonVert.shape[0]-1):
                iNext = 0
            else:
                iNext = ii+1

            rangeSt = ii*(refineRate)
            rangeEn = rangeSt + refineRate
            theNgon[rangeSt:rangeEn, :2] = ngonVert[ii,:2]*(1-multArr) + multArr*ngonVert[iNext,:2]

        cuttingCyl.initialise(ngonVert=theNgon, fill_type = "TRIFAN", numVertices=theNgon.shape[0])

    cuttingCyl.obj = meshLabFix(cuttingCyl.obj.name)

    # - Cut geometry with a boolean operation
    boolObj = targetObject.modifiers.new("Cut"+randomStr, "BOOLEAN")
    boolObj.object = cuttingCyl.obj
    boolObj.solver = "EXACT"
    boolObj.operation = "DIFFERENCE"
    context.view_layer.objects.active = targetObject
    ops.object.modifier_apply(modifier="Cut"+randomStr)

    # # - Remove faces of target object that lie inside cuttingCyl
    # selectFacesInside(
    #     targetName=targetObjectName,
    #     cutterName=cuttingCyl.obj.name,
    #     delete=True,
    # )

    # # remove faces of target object whose centres lie inside cuttingCyl
    # # Select target object and enter edit mode
    # ops.object.select_all(action='DESELECT')
    # context.view_layer.objects.active = targetObject
    # targetObject.select_set(True)
    # ops.object.mode_set(mode='EDIT')

    # # Work with bmesh to test face-centres
    # bm = bmesh.from_edit_mesh(targetObject.data)
    # bm.faces.ensure_lookup_table()
    # tM_target = targetObject.matrix_world
    # inv_world_cutter = cuttingCyl.obj.matrix_world.inverted()

    # faces_to_select = []
    # for f in bm.faces:
    #     # compute face centre in world coords
    #     fc_local = f.calc_center_median_weighted()
    #     fc_world = tM_target @ fc_local

    #     # transform into cutter local coords (cutter primitives are created around origin,
    #     # unit dimensions: cylinder radius 0.5, height 1)
    #     fc_cutter_local = inv_world_cutter @ fc_world

    #     # Test membership for a cylinder aligned with local Z:
    #     r = (fc_cutter_local.x ** 2 + fc_cutter_local.y ** 2) ** 0.5
    #     z = fc_cutter_local.z

    #     # inside test: within radius 0.5 and within half-height 0.5
    #     if abs(z) <= 0.5 + 1e-12 and r <= 0.5 + 1e-12:
    #         f.select = True
    #         faces_to_select.append(f)
    #     else:
    #         f.select = False

    # # push selection to mesh and delete selected faces
    # bmesh.update_edit_mesh(targetObject.data)
    # if len(faces_to_select) > 0:
    #     ops.mesh.delete(type='FACE')

    # # return to object mode
    # ops.object.mode_set(mode='OBJECT')

    if growth_len>0:
        sep_r0 = (discProperties["max_dimn"]*0.5) + growth_len*current_scale_factor
    else:
        sep_r0 = (discProperties["max_dimn"]*0.5)*current_scale_factor
    separateFacesAt(targetObjectName,
                     P0=discProperties["cutPoint"],
                     N0=discNrm,
                     R0=sep_r0,
                     thresholdDist=2.5e-6,
                     delete=True, fix=True, debug=debug)

    # - Separate the two "chunks" (if there are more than one)
    ops.object.select_all(action='DESELECT')
    targetObject.select_set(True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.separate(type='LOOSE')
    ops.object.mode_set(mode='OBJECT')

    # - Identify largest (more vertices)
    maxVert = 0
    labelTempList = []
    maxVertName = None
    for obj in data.objects:
        if obj.name.startswith(targetObjectName):
            labelTempList.append(obj.name)
            try:
                vcount = len(obj.data.vertices)
            except:
                vcount = 0
            if maxVert < vcount:
                maxVert = vcount
                maxVertName = obj.name

    # Desired outcome: exactly 2 objects after cut. If we have 2, accept and clean up.
    if len(labelTempList) == 2:
        if verboseLevel>1:
            print("- cutWithDisc: Successful cut into 2 pieces on attempt %d." % attempt)

        if deleteCutter and not debug:
            if verboseLevel>1:
                print("- cutWithDisc: Removing cutting object '%s'." % cuttingCyl.obj.name)
            data.objects.remove(cuttingCyl.obj)
        else:
            cuttingCyl.obj.name = "cutter_%s_%s_attempt%02d" % (
                targetObjectName, randomStr, attempt
            )

        for name in labelTempList:
            if name != maxVertName:
                if verboseLevel>1:
                    print("- cutWithDisc: Removing smaller object '%s'." % name)
                data.objects.remove(data.objects[name])

        # Ensure remaining object has the original target name
        if verboseLevel>1:
            print("- cutWithDisc: Renaming larger object from '%s' to '%s'." % (maxVertName, targetObjectName))
        if maxVertName in data.objects:
            data.objects[maxVertName].name = targetObjectName

        # remove backup if present
        # if debug:
        #     if backup_name in data.objects:
        #         data.objects[backup_name].name = targetObjectName + "_backup"
        # else:
        if backup_name in data.objects:
            data.objects.remove(data.objects[backup_name])

        fixEdges(
            objName=targetObjectName,
            P0=discProperties["cutPoint"],
            N0=discProperties["cutNormal"],
            R0=(discProperties["max_dimn"]*0.5)*current_scale_factor,
        )
        return True, attempt

    # If result is not exactly two pieces, attempt to retry with larger cutter (if attempts remain)
    if attempt < max_attempts:
        if verboseLevel>0 and attempt==1:
            print("- cutWithDisc: attempt %d produced %d pieces; retrying with larger cutW (x%.2f)" %
                  (attempt, len(labelTempList), scale_factor))

        # Remove cutting object
        data.objects.remove(cuttingCyl.obj)

        # Remove all parts produced by this cut
        for nI, name in enumerate(labelTempList):
            if name in data.objects:
                data.objects.remove(data.objects[name])

        # Restore backup to original name (if present)
        if backup_name in data.objects:
            data.objects[backup_name].name = targetObjectName

        if ngon_fourier is not None:
            ngonVertNew = np.empty_like(ngonVert)
            ratio = 3
            new_num_coeffs = int(ngon_fourier["n_coef"]*((ratio*max_attempts - attempt)/(ratio*max_attempts))**2)
            for ii in range(ngonVert.shape[0]):
                ngonVertNew[ii, :2] = fU.calculatePoints(
                    coeff=ngon_fourier["coeff"],
                    circlesParams=ngon_fourier["circlesParams"],
                    time=ii,
                    numCoeff=new_num_coeffs
                )
            ngonVertNew[:, 2] = ngonVert[:, 2]
        else:
            ngonVertNew = None

        if debug and ngon_fourier is not None:
            print("- cutWithDisc: Going into attempt %d with ngon vertices with fewer Fourier coeffs." % (attempt+1))
            print("  Original number of coeffs: %d" % ngon_fourier["n_coef"])
            print("  Utilised number of coeffs: %d" % new_num_coeffs)
            print("  Multiply cutW by %.2f" % (scale_factor**(attempt+1)))
        # ngonVertNew = np.copy(ngonVert)
        # for ii in range(1, ngonVertNew.shape[0], 2):
        #     if ii == (ngonVertNew.shape[0]-1):
        #         iNext = 0
        #     else:
        #         iNext = ii+1
        #     ngonVertNew[ii, :] = 0.5*(ngonVert[ii-1, :] + ngonVert[iNext, :])
        success_bool, final_attempt = cutWithDisc(
            targetObjectName=targetObjectName,
            discProperties=discProperties,
            deleteCutter=deleteCutter,
            ngonVert=ngonVertNew,
            ngon_fourier=ngon_fourier,
            attempt=attempt+1,
            growth_len=growth_len,
            max_attempts=max_attempts,
            scale_factor=scale_factor,
            verboseLevel=verboseLevel,
            crash_on_fail=crash_on_fail,
            debug=debug
        )

        if attempt==1 and verboseLevel>1 and ngon_fourier is not None:
            new_num_coeffs = int(ngon_fourier["n_coef"]*((ratio*max_attempts - final_attempt-1)/(ratio*max_attempts))**2)
            print("- cutWithDisc: Final attempt ngon vertices with fewer Fourier coeffs.")
            print("  Original number of coeffs: %d" % ngon_fourier["n_coef"])
            print("  Utilised number of coeffs: %d" % new_num_coeffs)
            print("  Multiply cutW by %.2f" % (scale_factor**(final_attempt)))
        if attempt==1 and crash_on_fail and not success_bool:
            raise RuntimeError("cutWithDisc: Failed to cut object '%s' into two pieces after %d attempts." %
                               (targetObjectName, final_attempt))

        return success_bool, final_attempt
    else:
        # No attempts left: keep largest piece and remove others, then remove backup if any
        if verboseLevel>1:
            print("- cutWithDisc: reached max attempts (%d). Keeping largest piece '%s'." % (max_attempts, maxVertName))
        # for name in labelTempList:
        #     if name != maxVertName and name in data.objects:
        #         data.objects.remove(data.objects[name])
        # Rename largest to original target name
        if maxVertName is not None and maxVertName != targetObjectName:
            data.objects[maxVertName].name = targetObjectName
        # remove backup if present
        # if backup_name in data.objects:
        #     data.objects.remove(data.objects[backup_name])
        # else:
        #     print("backup '%s' not found for removal." % backup_name)
        return False, attempt

def selectFacesInside(targetName: str,
                      cutterName: str,
                      delete: bool = False,
                      direction=None,
                      tol: float = 1e-6,
                      invert: bool = False,
                      max_iter: int = 200):
    """
    Select all faces of `targetName` whose face-centres lie inside the closed
    mesh `cutterName`. Selection is applied in EDIT mode on the target object.

    Parameters
    - targetName, cutterName: Blender object names (must be mesh objects)
    - direction: optional 3-tuple or Vector for ray-cast direction; if None a
                 non-axis-aligned default is used to avoid degenerate rays
    - tol: small offset used to step the ray origin past intersections
    - invert: if True select faces outside cutter instead of inside
    - max_iter: protection against infinite loops when counting intersections
    Returns:
    - n_selected: number of faces selected
    """
    from mathutils import Vector
    import math

    if targetName not in data.objects:
        raise ValueError("Target object '%s' not found" % targetName)
    if cutterName not in data.objects:
        raise ValueError("Cutter object '%s' not found" % cutterName)

    tgt = data.objects[targetName]
    cut = data.objects[cutterName]

    if tgt.type != 'MESH' or cut.type != 'MESH':
        raise TypeError("Both target and cutter must be mesh objects")

    # choose ray direction
    if direction is None:
        dir_vec = Vector((1.0, 0.123, 0.321)).normalized()
    else:
        dir_vec = Vector(direction).normalized()

    # Build BVH for cutter in world coordinates
    bm_cut = bmesh.new()
    bm_cut.from_mesh(cut.data)
    # transform cutter verts to world coords for BVH
    mw = cut.matrix_world
    for v in bm_cut.verts:
        v.co = mw @ v.co
    bvh = mathutils.bvhtree.BVHTree.FromBMesh(bm_cut, epsilon=1e-6)

    # prepare target bmesh (edit mode)
    prev_mode = context.mode
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = tgt
    tgt.select_set(True)
    ops.object.mode_set(mode='EDIT')
    bm_tgt = bmesh.from_edit_mesh(tgt.data)
    bm_tgt.faces.ensure_lookup_table()

    n_selected = 0
    eps = max(tol, 1e-8)
    big_dist = 1e6

    for f in bm_tgt.faces:
        # world-space face centre
        fc_local = f.calc_center_median_weighted()
        fc_world = tgt.matrix_world @ fc_local

        # Ray-cast iterative counting from point outward along dir_vec
        origin = Vector(fc_world) + dir_vec * (eps * 10.0)  # tiny offset to avoid starting exactly on surface
        count = 0
        it = 0
        while it < max_iter:
            hit = bvh.ray_cast(origin, dir_vec, big_dist)
            if hit[0] is None:
                break
            hit_loc, hit_norm, hit_index, hit_dist = hit
            count += 1
            # advance origin slightly past hit point to find further intersections
            origin = Vector(hit_loc) + dir_vec * (eps * 10.0)
            it += 1

        # odd -> inside, even -> outside (classic ray casting rule)
        is_inside = (count % 2 == 1)
        select_flag = is_inside if not invert else (not is_inside)
        f.select = bool(select_flag)
        if f.select:
            n_selected += 1

    # push selection and restore mode
    bmesh.update_edit_mesh(tgt.data)
    if delete and n_selected > 0:
        ops.mesh.delete(type='FACE')
    ops.object.mode_set(mode=prev_mode)

    # free temporary bmesh
    bm_cut.free()

    return n_selected


# =============================================================================
# CREATE CAPS ON OPEN SURFACES
# =============================================================================
def detectCutPerimeter(objName, P0, N0, tol=1e-6, tolD=5e-4, sortMode='graph', pick_closest=True, edges=False, return_area=False, debug=False):
    """
    Detect perimeter(s) created by slicing object `objName` with the plane defined by
    point P0 and normal N0. Returns one or more ordered rings of points (numpy arrays).
    Robust for loops that intersect openings (handles branching nodes).

    New parameter:
      - return_area (bool): when pick_closest is True and return_area is True,
        the function returns a tuple (loop_pts, area) where area is the internal
        planar polygon area of the chosen perimeter. For other cases behaviour is unchanged.
    """
    # import math
    P0 = np.asarray(P0, dtype=float).reshape(3)
    N0 = np.asarray(N0, dtype=float).reshape(3)
    N0 = N0 / np.linalg.norm(N0)

    if objName not in data.objects:
        raise ValueError("Object '%s' not found" % objName)
    obj = data.objects[objName]

    prev_mode = context.mode
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = obj
    obj.select_set(True)
    ops.object.mode_set(mode='EDIT')

    mesh = obj.data
    tM = obj.matrix_world
    bm = bmesh.from_edit_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    def key_for_pt(pt):
        return tuple((np.round(pt / tol)).astype(int))

    segments = []
    # build segments from face-edge intersections
    for f in bm.faces:
        coords_world = [np.array(tM @ v.co) for v in f.verts]
        nv = len(coords_world)
        dists = [np.dot(N0, (c - P0)) for c in coords_world]
        pts = []
        for i in range(nv):
            j = (i + 1) % nv
            d_i = dists[i]; d_j = dists[j]
            ci = coords_world[i]; cj = coords_world[j]
            if abs(d_i) <= tol and abs(d_j) <= tol:
                pts.append(ci); pts.append(cj)
            elif d_i * d_j < -tol*tol:
                t = d_i / (d_i - d_j)
                p = ci + t * (cj - ci)
                pts.append(p)
            else:
                if abs(d_i) <= tol:
                    pts.append(ci)
                if abs(d_j) <= tol:
                    pts.append(cj)
        if len(pts) >= 2:
            # unique for this face
            uniq = {}
            for p in pts:
                uniq[key_for_pt(p)] = p
            ptsU = list(uniq.values())
            if len(ptsU) >= 2:
                ptsU = np.array(ptsU)
                # reduce to a 2-point segment (extrema along a local axis in plane)
                vtmp = np.array([1.0, 0.0, 0.0])
                if abs(np.dot(vtmp, N0)) > 0.9:
                    vtmp = np.array([0.0, 1.0, 0.0])
                v1 = np.cross(N0, vtmp); v1 /= np.linalg.norm(v1)
                proj = np.dot(ptsU - P0, v1)
                i_min = int(np.argmin(proj)); i_max = int(np.argmax(proj))
                a = ptsU[i_min]; b = ptsU[i_max]
                segments.append((a, b))

    # Build node map and adjacency using rounded keys
    pt_map = {}
    adj = {}
    edge_set = set()
    for a, b in segments:
        ka = key_for_pt(a); kb = key_for_pt(b)
        if ka not in pt_map:
            pt_map[ka] = np.array(a)
        if kb not in pt_map:
            pt_map[kb] = np.array(b)
        adj.setdefault(ka, set()).add(kb)
        adj.setdefault(kb, set()).add(ka)
        edge_set.add((ka, kb) if ka <= kb else (kb, ka))

    if len(edge_set) == 0:
        ops.object.mode_set(mode=prev_mode)
        return np.empty((0, 3)) if pick_closest else []

    # Edge-driven traversal: consume edges until none remain
    remaining_edges = set(edge_set)
    loops = []
    while remaining_edges:
        e = next(iter(remaining_edges))
        a, b = e
        seq = [a, b]
        remaining_edges.remove(e)

        # extend forward
        while True:
            cur = seq[-1]; prev = seq[-2]
            found = False
            for n in adj.get(cur, []):
                ekey = (cur, n) if cur <= n else (n, cur)
                if ekey in remaining_edges:
                    seq.append(n)
                    remaining_edges.remove(ekey)
                    found = True
                    break
            if not found:
                break

        # extend backward
        while True:
            cur = seq[0]; nxt = seq[1]
            found = False
            for n in adj.get(cur, []):
                ekey = (cur, n) if cur <= n else (n, cur)
                if ekey in remaining_edges:
                    seq.insert(0, n)
                    remaining_edges.remove(ekey)
                    found = True
                    break
            if not found:
                break

        loops.append(seq)

    # Convert key-loops to coordinate arrays and optionally to edge midpoints
    coord_loops = []
    for seq in loops:
        coords = np.array([pt_map[k] for k in seq])
        closed = seq[0] in adj.get(seq[-1], [])
        if closed:
            # make it a proper loop without duplicate endpoint
            if np.allclose(coords[0], coords[-1], atol=tol):
                coords = coords[:-1]
        if edges:
            # convert vertices sequence to edge midpoints
            midpts = []
            L = len(coords)
            for i in range(L - (0 if closed else 1)):
                a = coords[i]
                b = coords[(i + 1) % L] if closed else coords[i + 1]
                midpts.append(0.5 * (a + b))
            coords = np.array(midpts)
        coord_loops.append(coords)

    ops.object.mode_set(mode=prev_mode)

    if not coord_loops:
        return np.empty((0,3)) if pick_closest else []

    verified_loops = []
    while coord_loops:
        loop = coord_loops.pop()
        to_remove = []
        for lI, loopI in enumerate(coord_loops):
            firstToFirst = np.linalg.norm(loop[0] - loopI[0])
            firstToLast = np.linalg.norm(loop[0] - loopI[-1])
            lastToFirst = np.linalg.norm(loop[-1] - loopI[0])
            lastToLast = np.linalg.norm(loop[-1] - loopI[-1])
            # merge loops
            if firstToFirst < tolD:
                # loopI_rev = loopI[::-1]
                # merged = np.vstack((loop, loopI[::-1]))
                loop = np.vstack((loop, loopI[::-1]))
            elif firstToLast < tolD:
            #     merged = np.vstack((loop, loopI[:-1]))
                loop = np.vstack((loop, loopI))
            elif lastToFirst < tolD:
            #     merged = np.vstack((loopI, loop[:-1]))
                loop = np.vstack((loopI, loop))
            elif lastToLast < tolD:  # lastToLast
            # else:  # lastToLast
                # loopI_rev = loopI[::-1]
                # merged = np.vstack((loopI_rev, loop[:-1]))
                loop = np.vstack((loopI[::-1], loop))
            else: # no match
                continue
            to_remove.append(lI)

        for index in sorted(to_remove, reverse=True):
            del coord_loops[index]

        verified_loops.append(loop)

    def compute_polygon_area(pts):
        if pts.shape[0] < 3:
            return 0.0
        cP, v1, v2, v3, _ = laF.svdOnPoints(pts, makeCartesian=True)
        tMatB = np.linalg.inv(laF.createTransformationMatrix(v1, v2, v3, cP))
        local = laF.applyTransformation(xx=pts[:,0], yy=pts[:,1], zz=pts[:,2], tMatrix=tMatB, merOut=True)
        x = local[:,0]; y = local[:,1]
        area2 = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
        return 0.5 * abs(area2)

    # select closest loop if requested
    if pick_closest:
        dists = [np.linalg.norm(np.mean(loop, axis=0) - P0) for loop in verified_loops]
        chosen = verified_loops[int(np.argmin(dists))]
        # apply requested sorting / orientation
        if sortMode is None or sortMode == 'none':
            if return_area:
                return chosen, compute_polygon_area(chosen)
            return chosen
        if sortMode == 'graph':
            cP, v1, v2, v3, _ = laF.svdOnPoints(chosen, makeCartesian=True)
            tMatB = np.linalg.inv(laF.createTransformationMatrix(v1, v2, v3, cP))
            local = laF.applyTransformation(xx=chosen[:,0], yy=chosen[:,1], zz=chosen[:,2], tMatrix=tMatB, merOut=True)
            area2 = np.dot(local[:,0], np.roll(local[:,1], -1)) - np.dot(local[:,1], np.roll(local[:,0], -1))
            if area2 < 0:
                chosen = chosen[::-1]
            if return_area:
                return chosen, compute_polygon_area(chosen)
            return chosen
        # angle sort
        cP, v1, v2, v3, _ = laF.svdOnPoints(chosen, makeCartesian=True)
        tMatB = np.linalg.inv(laF.createTransformationMatrix(v1, v2, v3, cP))
        local = laF.applyTransformation(xx=chosen[:,0], yy=chosen[:,1], zz=chosen[:,2], tMatrix=tMatB, merOut=True)
        angles = np.arctan2(local[:,1], local[:,0])
        order = angles.argsort()
        chosen = chosen[order]
        x = local[order,0]; y = local[order,1]
        area2 = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
        if area2 < 0:
            chosen = chosen[::-1]
        if return_area:
            return chosen, compute_polygon_area(chosen)
        return chosen

    # return all loops, sorted per requested sortMode
    out_loops = []
    for loop in verified_loops:
        if sortMode is None or sortMode == 'none':
            out_loops.append(loop)
            continue
        if sortMode == 'graph':
            cP, v1, v2, v3, _ = laF.svdOnPoints(loop, makeCartesian=True)
            tMatB = np.linalg.inv(laF.createTransformationMatrix(v1, v2, v3, cP))
            local = laF.applyTransformation(xx=loop[:,0], yy=loop[:,1], zz=loop[:,2], tMatrix=tMatB, merOut=True)
            area2 = np.dot(local[:,0], np.roll(local[:,1], -1)) - np.dot(local[:,1], np.roll(local[:,0], -1))
            if area2 < 0:
                loop = loop[::-1]
            out_loops.append(loop)
            continue
        # angle
        cP, v1, v2, v3, _ = laF.svdOnPoints(loop, makeCartesian=True)
        tMatB = np.linalg.inv(laF.createTransformationMatrix(v1, v2, v3, cP))
        local = laF.applyTransformation(xx=loop[:,0], yy=loop[:,1], zz=loop[:,2], tMatrix=tMatB, merOut=True)
        angles = np.arctan2(local[:,1], local[:,0])
        order = angles.argsort()
        loop = loop[order]
        x = local[order,0]; y = local[order,1]
        area2 = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
        if area2 < 0:
            loop = loop[::-1]
        out_loops.append(loop)

    out_areas = []
    if return_area:
        for loop in out_loops:
            out_areas.append(compute_polygon_area(loop))
        return out_loops, out_areas
    return out_loops

# =============================================================================
# CREATE CAPS ON OPEN SURFACES
# =============================================================================
def createCaps(targetObjectName:str, justPerimeters=False, verboseLevel:int=None,
               separate=True, merge_main=False,
               smooth=False, min_area=-1, max_area=None):
    """
    Add caps to open ends of a mesh object by selecting boundary edges, duplicating
    geometry and bridging edge loops. Optionally creates only perimeter objects.

    Parameters
    - targetObjectName (str): name of the target object
    - justPerimeters (bool): if True, only perimeter objects are created
    - verboseLevel (int|None): verbosity override
    - separate (bool): if True, separate caps into individual objects
    - merge_main (bool): if True, merge cap objects with the main object
    - smooth (bool): if True, apply smoothing to the caps
    - min_area, max_area (float): area constraints for created caps

    Returns
    - list of str: names of created objects (if justPerimeters=True and separate=True)
    """
    if verboseLevel is None:
        verboseLevel = verboseLevel_global
    # Add caps to all the openings
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = data.objects[targetObjectName]
    data.objects[targetObjectName].select_set(True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.select_all(action='DESELECT')
    ops.mesh.select_mode(use_extend=False, use_expand=False, type='VERT')
    ops.mesh.select_all(action='SELECT')
    ops.mesh.remove_doubles()
    ops.mesh.select_all(action='DESELECT')

    ops.mesh.select_mode(use_extend=False, use_expand=False, type='EDGE')
    ops.mesh.select_non_manifold()
    bpy.ops.mesh.select_non_manifold(extend=False, use_wire=False, use_multi_face=False, use_non_contiguous=False, use_verts=False)


    if smooth:
        ops.mesh.vertices_smooth(factor=0.5, repeat=3)
    # if not justPerimeters and not separate:
    #     ops.mesh.mark_seam(clear=False)
    #     ops.mesh.normals_make_consistent(inside=False)
    #     ops.mesh.edge_face_add()
    #     ops.object.mode_set(mode='OBJECT')
    #     return 0

    ops.mesh.duplicate_move(
        MESH_OT_duplicate={"mode":1},
        TRANSFORM_OT_translate={
            "value":(0, 0, 0), "orient_type":'GLOBAL',
            "orient_matrix":((0, 0, 0), (0, 0, 0), (0, 0, 0)),
            "orient_matrix_type":'GLOBAL',
            "constraint_axis":(False, False, False), "mirror":False,
            "use_proportional_edit":False,
            "proportional_edit_falloff":'SMOOTH', "proportional_size":1,
            "use_proportional_connected":False,
            "use_proportional_projected":False,
            "snap":False, "snap_elements":{'INCREMENT'},
            "use_snap_project":False, "snap_target":'CLOSEST',
            "use_snap_self":True, "use_snap_edit":True,
            "use_snap_nonedit":True, "use_snap_selectable":False,
            "snap_point":(0, 0, 0), "snap_align":False,
            "snap_normal":(0, 0, 0), "gpencil_strokes":False,
            "cursor_transform":False, "texture_space":False,
            "remove_on_cancel":False, "use_duplicated_keyframes":False,
            "view2d_edge_pan":False, "release_confirm":False,
            "use_accurate":False, "use_automerge_and_split":False
        }
    )

    # if justPerimeters:
    #     ops.mesh.duplicate_move(
    #         MESH_OT_duplicate={"mode":1},
    #         TRANSFORM_OT_translate={
    #             "value":(0, 0, 0), "orient_type":'GLOBAL',
    #             "orient_matrix":((0, 0, 0), (0, 0, 0), (0, 0, 0)),
    #             "orient_matrix_type":'GLOBAL',
    #             "constraint_axis":(False, False, False), "mirror":False,
    #             "use_proportional_edit":False,
    #             "proportional_edit_falloff":'SMOOTH', "proportional_size":1,
    #             "use_proportional_connected":False,
    #             "use_proportional_projected":False,
    #             "snap":False, "snap_elements":{'INCREMENT'},
    #             "use_snap_project":False, "snap_target":'CLOSEST',
    #             "use_snap_self":True, "use_snap_edit":True,
    #             "use_snap_nonedit":True, "use_snap_selectable":False,
    #             "snap_point":(0, 0, 0), "snap_align":False,
    #             "snap_normal":(0, 0, 0), "gpencil_strokes":False,
    #             "cursor_transform":False, "texture_space":False,
    #             "remove_on_cancel":False, "use_duplicated_keyframes":False,
    #             "view2d_edge_pan":False, "release_confirm":False,
    #             "use_accurate":False, "use_automerge_and_split":False
    #         }
    #     )
    # else:
    #     ops.mesh.mark_seam(clear=False)
    #     ops.mesh.normals_make_consistent(inside=False)
    #     ops.mesh.edge_face_add()
    ops.mesh.separate(type='SELECTED')
    ops.object.mode_set(mode='OBJECT')

    # ops.object.select_all(action='DESELECT')
    # context.view_layer.objects.active = data.objects[targetObjectName]
    # data.objects[targetObjectName].select_set(True)
    # ops.object.mode_set(mode='EDIT')
    # ops.mesh.select_all(action='DESELECT')
    # ops.mesh.select_mode(use_extend=False, use_expand=False, type='EDGE')
    # ops.mesh.select_non_manifold()
    # ops.mesh.mark_seam(clear=True)
    # ops.mesh.normals_make_consistent(inside=False)
    # ops.object.mode_set(mode='OBJECT')

    # Rename the new object
    ops.object.select_all(action='DESELECT')
    data.objects[targetObjectName+'.001'].select_set(True)
    for obj in context.selected_objects:
        obj.name = "TemporaryCaps"

    if justPerimeters and not separate:
        return 0

    # Break it into separate surfaces
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = data.objects['TemporaryCaps']
    data.objects['TemporaryCaps'].select_set(True)
    ops.object.mode_set(mode='EDIT')
    ops.mesh.separate(type='LOOSE')
    ops.object.mode_set(mode='OBJECT')

    # Rename the caps
    countCaps = -1
    toMerge = []
    for obj in data.objects:
        if obj.name.startswith('TemporaryCaps'):
            countCaps += 1
            capName = targetObjectName + "_Cap_%03d" % countCaps
            toMerge.append(capName)

            if justPerimeters:
                obj.name = capName
                if verboseLevel>1:
                    print("Created opening perimeter object %s" % obj.name)
                continue

            obj.name = targetObjectName + "_Per_%03d" % countCaps
            prmPts = getPerimeter(objName=obj.name, sort=True, edges=False)
            cP = np.mean(prmPts, axis=0)

            data.objects.remove(obj)

            surfObj = cutterObject(
                name=capName, objType="ngon", typing="",
                scale=tuple(np.ones(3)),
                location=cP,
                rotation=tuple(np.zeros(3)), verbose=False,
            )

            surfObj.initialise(ngonVert=prmPts-cP, fill_type = "TRIFAN")

            if max_area is not None:
                shapeArea =  getSurfaceArea(capName)
                if shapeArea>max_area or shapeArea<min_area:
                    data.objects.remove(data.objects[capName])
                    continue

            if verboseLevel>1:
                print("Created cap object %s" % capName)

    # I separated caps are desired, end here
    if separate:
        return toMerge
    elif merge_main:
        toMerge.append(targetObjectName)

    # Otherwise merge everything
    # return mergeObjects(toMerge, mergedName=targetObjectName)
    # mergedFromCopies(toMerge, mergedName=targetObjectName+"_test")
    mergeObjects(toMerge, mergedName=targetObjectName, weld=False)


# =============================================================================
# MERGED OBJECTS
# =============================================================================
def mergeObjects(objectNames, mergedName="mergedObject", weld=True):
    """
    Join a list of objects into a single object named mergedName.

    Parameters
    - objectNames (list[str]): names of objects to join (first will be active)
    - mergedName (str): name for resulting object
    - weld (bool): if True apply a small weld modifier to merge close vertices

    Returns:
    - bpy.types.Object: the merged object (or existing single object) or None if nothing to do
    """
    # filter to existing mesh objects
    valid = [n for n in objectNames if n in data.objects and getattr(data.objects[n], "type", "") == "MESH"]
    if len(valid) == 0:
        # nothing to join -> avoid Blender warning
        return None
    if len(valid) == 1:
        # only one mesh: just rename and return it
        obj = data.objects[valid[0]]
        obj.name = mergedName
        obj.data.name = mergedName
        return obj

    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = data.objects[valid[0]]
    for name in valid:
        data.objects[name].select_set(True)
    ops.object.join()
    for obj in context.selected_objects:
        obj.name = mergedName
        obj.data.name = mergedName

    if weld:
        mod_weld = data.objects[mergedName].modifiers.new("WeldMerge", "WELD")
        mod_weld.mode = "CONNECTED"
        mod_weld.merge_threshold = 1e-5
        context.view_layer.objects.active = data.objects[mergedName]
        ops.object.modifier_apply(modifier="WeldMerge")

        ops.object.select_all(action='DESELECT')
        context.view_layer.objects.active = data.objects[mergedName]
        data.objects[mergedName].select_set(True)
        ops.object.mode_set(mode='EDIT')
        ops.mesh.select_all(action='DESELECT')
        ops.mesh.select_mode(use_extend=False, use_expand=False, type='FACE')
        ops.mesh.select_all(action='SELECT')
        ops.mesh.normals_make_consistent(inside=False)
        ops.mesh.select_all(action='DESELECT')
        ops.object.mode_set(mode='OBJECT')

    ops.object.select_all(action='DESELECT')
    return data.objects[mergedName]


# =============================================================================
# MERGED OBJECTS FROM COPIES
# =============================================================================
def mergedFromCopies(objectNames, mergedName="mergedObject"):
    """
    Duplicate a list of objects, merge the duplicates and return the merged copy.

    Parameters
    - objectNames (list[str]): names to copy
    - mergedName (str): name for merged result

    Returns:
    - bpy.types.Object: merged object
    """
    copiesList = []
    for name in objectNames:
        ops.object.select_all(action='DESELECT')
        context.view_layer.objects.active = data.objects[name]
        data.objects[name].select_set(True)
        ops.object.duplicate()
        context.object.name = name + "_tmp_copy"
        copiesList.append(name + "_tmp_copy")

    return mergeObjects(objectNames=copiesList, mergedName=mergedName)


# =============================================================================
# FORCE AN OBJECT TO BE MADE OF TRIANGLES
# =============================================================================
def forceTris(obj, verboseLevel:int=None):
    """
    Ensure a mesh object has only triangular faces by applying a triangulate modifier
    when ngons/quads are present.

    Parameters
    - obj (bpy.types.Object): mesh object
    - verboseLevel (int|None): verbosity override
    """
    if verboseLevel is None:
        verboseLevel = verboseLevel_global
    polygons = obj.data.polygons
    needsTriangulation = False
    for pI, poly in enumerate(polygons):
        if poly.loop_total>3:
            needsTriangulation = True
            break
    if needsTriangulation:
        if verboseLevel>1:
            print("Object %s has non-triangular faces. Applying triangulation." % obj.name)
        mod_tria = obj.modifiers.new("Triang_%s"%obj.name, "TRIANGULATE")
        mod_tria.quad_method = 'BEAUTY'
        mod_tria.ngon_method = 'BEAUTY'
        mod_tria.min_vertices = 4
        context.view_layer.objects.active = obj
        ops.object.modifier_apply(modifier="Triang_%s"%obj.name)
    elif verboseLevel>1:
        print("Object %s has  only triangular faces." % obj.name)

# =============================================================================
# OBJECT VERTICES TO ARRAY
# =============================================================================
def verticesToNumpy(obj):
    """
    Return world-space vertex coordinates of a Blender mesh object as an (N,3) numpy array.

    Parameters
    - obj (bpy.types.Object): mesh object

    Returns
    - numpy.ndarray shape (n_verts,3)
    """
    vertData = obj.data.vertices
    tM = obj.matrix_world
    verts = np.empty((len(vertData), 3))
    for vI, vv in enumerate(vertData):
        verts[vI, :] = np.array(tM @ vv.co)

    return verts

# =============================================================================
# OBJECT POLYGONS TO TRI INDICES
# =============================================================================
def poligonIndices(obj):
    """
    Convert Blender mesh polygon data to a (M,3) numpy array of triangle vertex indices.

    Parameters
    - obj (bpy.types.Object): mesh object (assumed triangulated or quads)

    Returns
    - numpy.ndarray dtype uint32 shape (n_tris, 3)
    """
    polygons = obj.data.polygons
    loops = obj.data.loops
    faces = np.empty((2*len(polygons), 3), dtype=np.uint32)
    countTris = 0
    for pI, poly in enumerate(polygons):
        if poly.loop_total == 4:
            faces[countTris, :] = [
                loops[lI].vertex_index for lI in range(
                    poly.loop_start, poly.loop_start + poly.loop_total
                )
            ]
            countTris += 1
            faces[countTris, :] = [
                loops[lI].vertex_index for lI in (poly.loop_start, poly.loop_start+2, poly.loop_start+3)
            ]
        else:
            faces[countTris, :] = [
                loops[lI].vertex_index for lI in range(
                    poly.loop_start, poly.loop_start + poly.loop_total
                )
            ]
        countTris += 1
    faces = faces[:countTris, :]
    return faces

# =============================================================================
# REPAIR MESH USING MESHLAB
# =============================================================================
def meshLabFix(targetObjectName, meshLabSave=None, verboseLevel:int=None,
               returnBlender=True, nameOut=None, replace=True,
               remesh=False, surfaceSizing=1e-3, fixSelfInt=False,
               close_holes=False, maxholes=30):
    """
    Export a Blender mesh to pymeshlab, optionally apply cleaning/remeshing steps,
    and re-import the result into Blender.

    Parameters
    - targetObjectName (str or list): source object name or list of names to merge
    - meshLabSave (str|None): path to save the meshlab file (optional)
    - returnBlender (bool): if True import the processed mesh back to Blender
    - nameOut (str|None): desired Blender object name for the import
    - replace (bool): remove original Blender objects when importing result
    - remesh, surfaceSizing, fixSelfInt, close_holes, maxholes: meshlab options

    Returns
    - bpy.types.Object or pymeshlab.MeshSet depending on returnBlender flag.
    """
    if verboseLevel is None:
        verboseLevel = verboseLevel_global
    tgCol = None
    if isinstance(targetObjectName, str):
        blenderObj = data.objects[targetObjectName]
        targetObjectName = [targetObjectName]
        isList = False
        if len(blenderObj.users_collection)>0:
            tgCol = blenderObj.users_collection[0]
    elif isinstance(targetObjectName, (tuple,list)):
        # blenderObj = mergedFromCopies(targetObjectName)
        isList = True
    else:
        raise Exception("Invalid input.")
    if verboseLevel>1:
        inObjNames = "".join(["'%s', "%n for n in targetObjectName])
        print("MeshLabFix: converting Blender object(s) %s to MeshLab." % inObjNames[:-2])
    meshlabMeshSet = blenderToMeshLab(targetObjectName=targetObjectName)
    if remesh:
        if verboseLevel>1:
            print("MeshLabFix: applying remeshing and cleaning.")
        # The target length parameter is a percentage of the bounding box main diagonal
        if surfaceSizing is not None:
            percVal = 100*surfaceSizing/meshlabMeshSet.current_mesh().bounding_box().diagonal()
        else:
            percVal = 1
        # Apply the remeshing
        meshlabMeshSet.meshing_isotropic_explicit_remeshing(
            iterations = 40,
            targetlen = pymeshlab.PercentageValue(percVal),
            maxsurfdist = pymeshlab.PercentageValue(percVal),
        )
        if fixSelfInt:
            meshlabMeshSet.compute_selection_by_self_intersections_per_face()
            meshlabMeshSet.meshing_remove_selected_faces()
        meshlabMeshSet.meshing_merge_close_vertices()
        meshlabMeshSet.meshing_remove_duplicate_vertices()
        meshlabMeshSet.meshing_remove_duplicate_faces()
        meshlabMeshSet.meshing_remove_folded_faces()
        meshlabMeshSet.meshing_repair_non_manifold_edges()
        meshlabMeshSet.meshing_repair_non_manifold_vertices()
        meshlabMeshSet.meshing_remove_unreferenced_vertices()
    if close_holes:
        meshlabMeshSet.meshing_close_holes(maxholesize=maxholes)

    if meshLabSave is not None:
        Path(meshLabSave).parent.mkdir(exist_ok=True, parents=True)
        meshlabMeshSet.save_current_mesh(file_name=meshLabSave)

    if returnBlender:
        if replace:
            for tgt in targetObjectName:
                data.objects.remove(data.objects[tgt])
        else:
            tgt = data.objects[targetObjectName[0]]
            new_name = tgt.name + "_old"
            tgt.name = new_name
        if nameOut is None and isList:
            nameOut = "meshFromMeshLab"
        elif nameOut is None:
            nameOut = targetObjectName[0]
        return importMeshFromMeshLab(meshlabMesh=meshlabMeshSet, nameOut=nameOut, tgCol=tgCol)

    return meshlabMeshSet


# =============================================================================
# SMOOTH SURFACE
# =============================================================================
def smoothSurface(targetObjectName, factor=5e-2, iterations=10):
    """
    Apply a corrective smooth modifier to a mesh object and bake the modifier.

    Parameters
    - targetObjectName (str): Blender object name
    - factor (float): smoothing factor
    - iterations (int): number of iterations
    """
    mod_smooth = data.objects[targetObjectName].modifiers.new("Smooth00", "CORRECTIVE_SMOOTH")
    mod_smooth.factor = factor
    mod_smooth.iterations = iterations
    mod_smooth.scale = 0
    mod_smooth.use_pin_boundary = True
    # mod_smooth.use_only_smooth = True
    context.view_layer.objects.active = data.objects[targetObjectName]
    ops.object.modifier_apply(modifier="Smooth00")


# =============================================================================
# BLENDER MESH TO PYMESHLAB
# =============================================================================
def blenderToMeshLab(targetObjectName:str):
    """
    Convert a Blender mesh (or merged copies) to a pymeshlab.MeshSet.

    The function ensures the mesh is triangulated, then transfers vertex and face
    arrays into a MeshSet for further processing by pymeshlab.

    Parameters
    - targetObjectName (str or list): Blender object name or list of names

    Returns
    - pymeshlab.MeshSet
    """
    if isinstance(targetObjectName, str):
        blenderObj = data.objects[targetObjectName]
    elif isinstance(targetObjectName, (tuple,list)):
        blenderObj = mergedFromCopies(targetObjectName)
        targetObjectName = "mergedObject"
    else:
        raise Exception("Invalid input.")

    # This only accepts triangular meshes
    forceTris(blenderObj)

    #
    verts = verticesToNumpy(blenderObj)
    faces = poligonIndices(blenderObj)
    # create a new Mesh with the two arrays
    meshlabMesh = pymeshlab.Mesh(verts, faces)

    # create a new MeshSet (a meshset can have multiple meshes each in a differnt layer - but that's not covered with this function)
    meshlabMeshSet = pymeshlab.MeshSet()

    # add the mesh to the MeshSet with the current name
    meshlabMeshSet.add_mesh(meshlabMesh, targetObjectName)

    meshlabMeshSet.meshing_merge_close_vertices()
    meshlabMeshSet.meshing_remove_duplicate_vertices()
    meshlabMeshSet.meshing_remove_duplicate_faces()
    meshlabMeshSet.meshing_remove_folded_faces()
    meshlabMeshSet.meshing_repair_non_manifold_edges()

    if targetObjectName == "mergedObject":
        data.objects.remove(data.objects[targetObjectName])

    return meshlabMeshSet

# =============================================================================
# PYMESHLAB TO BLENDER MESH
# =============================================================================
def importMeshFromMeshLab(meshlabMesh, nameOut="meshFromMeshLab", tgCol=None):
    """
    Import the current mesh from a pymeshlab.MeshSet into Blender as a new object.

    Parameters
    - meshlabMesh (pymeshlab.MeshSet): mesh set with a current mesh
    - nameOut (str): desired Blender object name
    - tgCol (bpy.types.Collection|None): optional collection to move new object into

    Returns
    - bpy.types.Object: created Blender object
    """
    # NB from_pydata in Blender is fussy
    # verts and faces have to be provided in a standard Python list (NOT a numpy array)

    verts = meshlabMesh.current_mesh().vertex_matrix().tolist()
    faces = meshlabMesh.current_mesh().face_matrix().tolist()
    #name = meshlabMesh.current_mesh().mesh_name()   # TODO: return this
    mesh = data.meshes.new(nameOut)  # add the new mesh
    mesh.from_pydata(verts, [], faces)   # this could also be done as a bmesh too...
    ob = data.objects.new(nameOut, mesh)
    context.collection.objects.link(ob)
    if tgCol is not None:
        changeCollection(data.objects[nameOut], tgCol)
    return data.objects[nameOut]

# =============================================================================
# FACE AREA STATISTICS
# =============================================================================
def faceAreaStatistics(objName: str = None,
                       areas: np.ndarray = None,
                       percentiles=(1,5,10,25,50,75,90,95,99),
                       return_areas: bool = False,
                       verboseLevel: int = None):
    """
    Compute statistics of face areas for the mesh object `objName`.

    Parameters
    - objName: name of the mesh object in Blender; if None, `areas` must be provided
    - areas: optional numpy array of face areas; if provided, objName is ignored
    - percentiles: iterable of percentiles to compute (0-100)
    - return_areas: if True, include per-face areas array in the returned dict
    - verboseLevel: verbosity (falls back to verboseLevel_global if None)

    Returns: dict with keys:
      - count, total_area, min, max, mean, median, std, percentile_{p} for each p,
        and optionally 'areas' (numpy array).
    """
    if verboseLevel is None:
        verboseLevel = verboseLevel_global

    if areas is not None:
        areas = np.asarray(areas, dtype=float).flatten()
    elif objName is not None:
        if objName not in data.objects:
            raise ValueError("Object '%s' not found" % objName)
        obj = data.objects[objName]
        if obj.type != 'MESH':
            raise TypeError("Object '%s' is not a mesh" % objName)

        prev_mode = context.mode
        # ensure we operate in EDIT mode to use bmesh.from_edit_mesh consistently
        ops.object.select_all(action='DESELECT')
        context.view_layer.objects.active = obj
        obj.select_set(True)
        ops.object.mode_set(mode='EDIT')

        bm = bmesh.from_edit_mesh(obj.data)
        bm.faces.ensure_lookup_table()

        areas = np.array([f.calc_area() for f in bm.faces], dtype=float)

        # restore previous mode
        ops.object.mode_set(mode=prev_mode)
    else:
        raise ValueError("Either objName or areas must be provided")

    stats = {}
    stats['count'] = int(areas.size)
    if areas.size == 0:
        stats.update({
            'total_area': 0.0, 'min': 0.0, 'max': 0.0,
            'mean': 0.0, 'median': 0.0, 'std': 0.0
        })
        for p in percentiles:
            stats[f'percentile_{p}'] = 0.0
    else:
        stats['total_area'] = float(areas.sum())
        stats['min'] = float(areas.min())
        stats['max'] = float(areas.max())
        stats['mean'] = float(areas.mean())
        stats['median'] = float(np.median(areas))
        stats['std'] = float(areas.std(ddof=0))
        perc_vals = np.percentile(areas, list(percentiles))
        for p, val in zip(percentiles, perc_vals):
            stats[f'percentile_{p}'] = float(val)

    if return_areas:
        stats['areas'] = areas

    if verboseLevel>0:
        if objName is None:
            objName = "<provided areas>"
        print("faceAreaStatistics: object '%s' faces=%d, total=%.6g, min=%.6g, max=%.6g, mean=%.6g, std=%.6g" %
              (objName, stats['count'], stats['total_area'], stats['min'], stats['max'], stats['mean'], stats['std']))

    return stats

# =============================================================================
# DELETE SMALL FACES
# =============================================================================
def deleteSmallFaces(objName: str, area_threshold: float, delete: bool = True,
                     verboseLevel: int = None) -> int:
    """
    Select faces of `objName` with area < area_threshold. If delete is True,
    remove those faces. Returns number of faces selected/deleted.
    """
    if verboseLevel is None:
        verboseLevel = verboseLevel_global

    if objName not in data.objects:
        raise ValueError("Object '%s' not found" % objName)
    obj = data.objects[objName]
    if obj.type != 'MESH':
        raise TypeError("Object '%s' is not a mesh" % objName)

    prev_mode = context.mode
    # Ensure we operate on the target in EDIT mode
    ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = obj
    obj.select_set(True)
    ops.object.mode_set(mode='EDIT')

    bm = bmesh.from_edit_mesh(obj.data)
    bm.faces.ensure_lookup_table()

    n_selected = 0
    for f in bm.faces:
        a = f.calc_area()
        if a < area_threshold:
            f.select = True
            n_selected += 1
        else:
            f.select = False

    # push selection to the mesh
    bmesh.update_edit_mesh(obj.data)
    if verboseLevel and n_selected > 0:
        print("deleteSmallFaces: %d faces with area < %g selected on '%s'." %
              (n_selected, area_threshold, objName))

    if delete and n_selected > 0:
        ops.mesh.delete(type='FACE')
        # update bmesh after deletion
        bmesh.update_edit_mesh(obj.data)

    # restore previous mode
    ops.object.mode_set(mode=prev_mode)

    return n_selected

# =============================================================================
# DELETE SELF INTERSECTING FACES
# =============================================================================
# checkAndEnableUtil(util_name="print3d_toolbox")
# import print3d_toolbox as tdpT

def del_self_intersections(surfName):
    """
    Detect and attempt to resolve self-intersections on a mesh surface.

    The routine finds overlapping faces via a BVH overlap query, separates
    intersecting parts and tries to re-pair and bridge openings to repair the
    surface. The function mutates Blender objects and may remove temporary parts.

    Parameters
    - surfName (str): input surface name

    Returns
    - 0 if no self intersection was found, otherwise may raise on error.
    """
    theObj = bpy.data.objects[surfName]

    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = theObj
    theObj.select_set(True)

    bpy.ops.object.mode_set(mode='EDIT')
    ops.mesh.select_mode(use_extend=False, use_expand=False, type='FACE')
    bpy.ops.mesh.select_all(action='DESELECT')

    # tdpT.report.clear()
    # bpy.ops.mesh.print3d_check_intersect()
    # theFaces = tdpT.report.info()[0][1][1]


    # Transformation matrices
    tM = theObj.matrix_world
    tMI = tM.copy()
    tMI.invert()

    # Make a bmesh object,
    msh = theObj.data
    bm = bmesh.from_edit_mesh(msh)

    tree = mathutils.bvhtree.BVHTree.FromBMesh(bm, epsilon=0.00001)
    overlap = tree.overlap(tree)
    faces_error = {i for i_pair in overlap for i in i_pair}

    if len(faces_error)==0:
        ops.object.mode_set(mode='OBJECT')
        print("No self intersection found!")
        return 0

    print(faces_error)
    # Retrieve faces and vertices information
    faces = bm.faces
    faces.ensure_lookup_table()


    for fI in faces_error:
        faces[fI].select = True
    for ii in range(3):
        ops.mesh.select_more()
    ops.mesh.separate(type='SELECTED')
    # ops.mesh.delete(type='FACE')
    bpy.ops.mesh.select_all(action='DESELECT')
    ops.mesh.separate(type='LOOSE')
    ops.object.mode_set(mode='OBJECT')


    maxArea = 0
    labelTempList = []
    maxAreaName = None
    for obj in data.objects:
        if obj.name.startswith(surfName):
            labelTempList.append(obj.name)
            try:
                shapeArea =  getSurfaceArea(obj.name)
            except:
                print("         WARNING: Problem getting shape area at %s" % obj.name)
                data.objects.remove(obj)

            if maxArea < shapeArea:
                maxArea = shapeArea
                maxAreaName = obj.name

    del_obj_info = {}
    for oI, name in enumerate(labelTempList):
        if name != maxAreaName:
            tmpName = "Intersect_temp_%03d" %oI
            tmpObj = data.objects[name]
            tmpObj.name = tmpName
            bpy.ops.object.select_all(action='DESELECT')
            bpy.context.view_layer.objects.active = tmpObj
            tmpObj.select_set(True)
            bpy.ops.object.mode_set(mode='EDIT')
            ops.mesh.separate(type='LOOSE')
            ops.object.mode_set(mode='OBJECT')
            del_obj_info[oI] = {
                "mean": {
                    "cM" :      np.zeros(3),
                    "xMin" :    np.zeros(3),
                    "xMax" :    np.zeros(3),
                },
                "pair" : []
            }
            sObjN = 0
            for obj in data.objects:
                if obj.name.startswith(tmpName):
                    perPts = getPerimeter(obj.name, sort=True, edges=True)
                    del_obj_info[oI][sObjN] = {
                        "cM" :      np.mean(perPts,axis=0),
                        "xMin" :    np.min(perPts,axis=0),
                        "xMax" :    np.max(perPts,axis=0),
                        "name":     obj.name
                    }
                    data.objects.remove(obj)
                    del_obj_info[oI]["mean"]["cM"] += del_obj_info[oI][sObjN]["cM"]
                    del_obj_info[oI]["mean"]["xMin"] += del_obj_info[oI][sObjN]["xMin"]
                    del_obj_info[oI]["mean"]["xMax"] += del_obj_info[oI][sObjN]["xMax"]
                    sObjN += 1

            del_obj_info[oI]["mean"]["cM"] *= (1/sObjN)
            del_obj_info[oI]["mean"]["xMin"] *= (1/sObjN)
            del_obj_info[oI]["mean"]["xMax"] *= (1/sObjN)
            del_obj_info[oI]["mean"]["xMin"] -= 2e-3
            del_obj_info[oI]["mean"]["xMax"] += 2e-3


    data.objects[maxAreaName].name = surfName

    capNames = createCaps(surfName, justPerimeters=True, smooth=True)

    capGeomInfo = {}
    for cap in capNames:
        obj = data.objects[cap]
        perPts = getPerimeter(obj.name, sort=True, edges=True)

        capGeomInfo[cap] = {
            "cM" :      np.mean(perPts,axis=0),
            "xMin" :    np.min(perPts,axis=0),
            "xMax" :    np.max(perPts,axis=0),
        }

    join_pairs = []
    for oI in del_obj_info:
        candidates = []
        distances = np.empty(len(capGeomInfo))
        for cI, cap in enumerate(capGeomInfo):
            if np.all(capGeomInfo[cap]["xMin"]>del_obj_info[oI]["mean"]["xMin"]) and np.all(capGeomInfo[cap]["xMax"]<del_obj_info[oI]["mean"]["xMax"]):
                dist = np.linalg.norm(
                    capGeomInfo[cap]["cM"]-del_obj_info[oI]["mean"]["cM"]
                )
            else:
                dist = 1e9
            candidates.append(cap)
            distances[cI] = dist

        sorted_indices = np.array(distances).argsort()

        if np.sum(distances<1e9)==2:
            join_pairs.append(
                [
                    candidates[sorted_indices[0]],
                    candidates[sorted_indices[1]]
                ]
            )
        elif np.sum(distances<1e9)==1:
            join_pairs.append([candidates[sorted_indices[0]],])
        else:
            raise Exception("Problem finding opening info")

    finalSurfaces = [surfName]
    for pI, pair in enumerate(join_pairs):
        ops.object.select_all(action='DESELECT')
        if len(pair)==2:
            setContext = True
            for ring in pair:
                obj = data.objects[ring]
                if setContext:
                    context.view_layer.objects.active = obj
                    setContext = False
                # else:
                capNames.remove(ring)
                obj.select_set(True)
            ops.object.join()
            ops.object.mode_set(mode='EDIT')
            ops.mesh.bridge_edge_loops(
                type='SINGLE', use_merge=False,
                merge_factor=0.5, twist_offset=0, number_cuts=0,
                interpolation='LINEAR', smoothness=5.0,
                profile_shape_factor=0.0, profile_shape='INVERSE_SQUARE'
            )
            patchName = surfName + "_patch%03d"%pI
            data.objects[pair[0]].name = patchName

            finalSurfaces.append(patchName)
            ops.object.mode_set(mode='OBJECT')
        else:
            obj = data.objects[pair[0]]
            capNames.remove(pair[0])
            context.view_layer.objects.active = obj
            shapePts = getPerimeter(obj.name, edges=False, sort=True, sortByAngle=False)
            cP, v1, v2, v3, _ = laF.svdOnPoints(shapePts, makeCartesian=True)

            # Transformation from a local C.S. to global
            tMatA = laF.createTransformationMatrix(v1, v2, v3, cP)
            # Transformation from global to a local C.S
            tMatB = np.linalg.inv(tMatA)

            # The extension will use the points as a polygon in local coordinates
            ptsLocal = laF.applyTransformation(
                xx=shapePts[:,0], yy=shapePts[:,1], zz=shapePts[:,2],
                tMatrix=tMatB, merOut=True
            )

            minDistRef = (1/3)*np.min(
                [
                    ptsLocal[:,0].max()-ptsLocal[:,0].min(),
                    ptsLocal[:,1].max()-ptsLocal[:,1].min(),
                    ptsLocal[:,2].max()-ptsLocal[:,2].min()
                ]
            )
            ringPts = [ptsLocal]
            minDist = 1e6
            print("minDistRef = ", minDistRef)
            while minDist>minDistRef:
                ringPts.append(ringPts[-1]*(2/3))
                minDist =np.min(
                    [
                        ringPts[-1][:,0].max()-ringPts[-1][:,0].min(),
                        ringPts[-1][:,1].max()-ringPts[-1][:,1].min(),
                        ringPts[-1][:,2].max()-ringPts[-1][:,2].min()
                    ]
                )
            ringNames = []
            for rI, ptSet in enumerate(ringPts):
                ringNames.append("Temp%02d_%02d"%(pI,rI))
                objA = cutterObject(
                    name="Temp%02d_%02d"%(pI,rI), objType="ngon", typing="",
                    scale=tuple(np.ones(3)),
                    location=tuple(np.zeros(3)),
                    rotation=tuple(np.zeros(3)), verbose=False,
                )
                ptSetT = laF.applyTransformation(
                    xx=ptSet[:,0], yy=ptSet[:,1], zz=ptSet[:,2],
                    tMatrix=tMatA, merOut=True
                )
                # ptSetT = ptSet
                objA.initialise(ngonVert=ptSetT, numVertices=ptSet.shape[0])


            lastObj = cutterObject(
                name="FilledRing", objType="ngon", typing="",
                scale=tuple(np.ones(3)),
                location=tuple(np.zeros(3)),
                rotation=tuple(np.zeros(3)), verbose=False,
            )
            lastObj.initialise(ngonVert=ptSetT, numVertices=ptSet.shape[0], fill_type="NGON", cP=cP)
            ops.object.select_all(action='DESELECT')

            context.view_layer.objects.active = data.objects[ringNames[0]]
            for ring in ringNames:
                data.objects[ring].select_set(True)

            ops.object.join()
            ops.object.mode_set(mode='EDIT')
            ops.mesh.bridge_edge_loops(
                type='SINGLE', use_merge=False,
                merge_factor=0.5, twist_offset=0, number_cuts=0,
                interpolation='LINEAR', smoothness=5.0,
                profile_shape_factor=0.0, profile_shape='INVERSE_SQUARE'
            )
            ops.mesh.select_all(action='DESELECT')
            ops.mesh.select_mode(use_extend=False, use_expand=False, type='FACE')
            ops.mesh.select_all(action='SELECT')
            ops.mesh.normals_make_consistent(inside=False)
            ops.object.mode_set(mode='OBJECT')

            patchName = surfName + "_patch%03d"%pI
            data.objects[ringNames[0]].name = patchName
            # finalSurfaces.append(patchName)

            patchName = surfName + ("_patch%03d"%pI) + "_F"
            data.objects["FilledRing"].name = patchName
            # finalSurfaces.append(patchName)


            # obj.select_set(True)
            # ops.object.mode_set(mode='EDIT')
            # ops.mesh.select_mode(use_extend=False, use_expand=False, type='EDGE')
            # ops.mesh.select_all(action='SELECT')
            # ops.mesh.fill(use_beauty=True)
            # ops.object.mode_set(mode='OBJECT')

    # print(capNames)
    for cap in capNames:
        data.objects.remove(data.objects[cap])

    mergeObjects(objectNames=finalSurfaces, mergedName=surfName)

    # tdpT.report.clear()

    # # Put these in the right coordinates as numpy arrays
    # faceCentres = np.empty((len(faces), 3))
    # faceNormals = np.empty_like(faceCentres)
    # faceAreaVal = np.empty(len(faces))
    # for fI, ff in enumerate(faces):
    #     faceCentres[fI, :] = np.array(tM @ ff.calc_center_median_weighted())
    #     faceNormals[fI, :] = np.array(ff.normal)
    #     faceAreaVal[fI] = ff.calc_area()

    # ops.object.mode_set(mode='OBJECT')


def splineCurve(points, name="splineCurve"):

    # make a new curve

    randomStr = "".join(random.choices(
                string.ascii_uppercase+string.digits, k=12))
    crv = bpy.data.curves.new(randomStr, 'CURVE')
    crv.dimensions = '3D'

    # make a new spline in that curve
    spline = crv.splines.new(type='NURBS')

    # a spline point for each point
    spline.points.add(points.shape[0]-1) # theres already one point by default

    # assign the point coordinates to the spline points
    for p, new_co in zip(spline.points, points):
        p.co = (list(new_co) + [1.0]) # (add nurbs weight)

    # make a new object with the curve
    obj = bpy.data.objects.new(name, crv)
    bpy.context.collection.objects.link(obj)

# =============================================================================
# CUTTING OBJECT
# =============================================================================

# Merge "../mesh/preop10_3D_200_noPM.stl"; //preop10_3D.stl";

# Surface Loop(1) = {Surface{:}};
# Volume(1) = 1;
# //Mesh.AngleToleranceFacetOverlap = 0.07
# //Mesh.OptimizeNetgen = 1; // Optimize using Netgen
# Mesh.MeshSizeMin = 0.60;//0.0010; //use min and max to get reasonable sizes.
# Mesh.MeshSizeMax = 0.75;
# Mesh.MeshSizeFactor = 1;   //use 1 since we control mesh size with min/max
# Mesh.Algorithm = 5; //1 = MeshAdapt, 2 = Automatic, 5 = Delauney, 6 = Frontal, 7 = BAMG, 8 = DelQuad
# //Mesh.RecombinationAlgorithm = 2; // not needed, creates quads from triangles.
# Mesh.ElementOrder = 2;
# Mesh 3;	            //mesh 3D
# Mesh.Smoothing = 5; // number of smoothing steps.


# // Highlight problematic elements
# //Physical Surface("Problematic Facet 1") = {112620,125101,125099};
# //Physical Surface("Problematic Facet 2") = {112620,125101,112619};


# ops.mesh.bisect(plane_co=(0.136697, 0.18463, -0.281022), plane_no=(-0.73018, 0.489983, -0.476188), clear_inner=False, clear_outer=False, threshold=0, xstart=1260, xend=2238, ystart=1489, yend=239, flip=False)
