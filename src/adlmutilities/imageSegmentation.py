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
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.patches import Polygon
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.axes._axes import Axes

# =============================================================================
# Mark a rectangular region of interest on an image
# =============================================================================
class ROI_rect(object):
    def __init__(self, axes : Axes):
        if isinstance(axes, np.ndarray):
            self.axes = axes
        else:
            self.axes = [axes]
        self.rect = Rectangle((0, 0), 1, 1, fc=(1, 0, 0, 0.5), ec=(0, 0, 1, 1))
        self.x0 = None
        self.y0 = None
        self.x1 = None
        self.y1 = None
        for ax in self.axes:
            ax.add_patch(self.rect)
            ax.figure.canvas.mpl_connect('button_press_event', self.on_press)
            ax.figure.canvas.mpl_connect(
            'button_release_event', self.on_release)

    def on_press(self, event):
        self.x0 = event.xdata
        self.y0 = event.ydata

    def on_release(self, event):
        self.x1 = event.xdata
        self.y1 = event.ydata
        self.rect.set_width(self.x1 - self.x0)
        self.rect.set_height(self.y1 - self.y0)
        self.rect.set_xy((self.x0, self.y0))
        for ax in self.axes:
            ax.figure.canvas.draw()

    def getCrop(self):
        return np.array([self.x0, self.x1, self.y0, self.y1], dtype=np.uint16)

# =============================================================================
# Mark a vector for image rotation/alignment
# =============================================================================
class ImageRotVector(object):
    def __init__(self, axes : Axes, x0=None, y0=None):
        if isinstance(axes, np.ndarray):
            self.axes = axes
        else:
            self.axes = [axes]
        self.x0 = x0
        self.y0 = y0
        self.x1 = None
        self.y1 = None
        self.dx = None
        self.dy = None
        if x0 is None and y0 is None:
            self.getOrigin = True
        else:
            self.getOrigin = False
            for ax in self.axes:
                ax.scatter(x0, y0, marker="x", s=40, c="g")
        self.setLine()
        for ax in self.axes:
            ax.figure.canvas.mpl_connect('button_press_event', self.on_press)
            ax.figure.canvas.mpl_connect('button_release_event', self.on_release)

    def setLine(self):
        self.lns = []
        for ax in self.axes:
            self.lns.append(ax.plot([self.x0, self.x1], [self.y0, self.y1]))

    def on_press(self, event):
        if self.getOrigin:
            self.x0 = event.xdata
            self.y0 = event.ydata

    def on_release(self, event):
        self.x1 = event.xdata
        self.y1 = event.ydata
        self.dx = self.x1 - self.x0
        self.dy = self.y1 - self.y0
        for ln in self.lns:
            ln[0].remove()
        self.setLine()
        for ax in self.axes:
            ax.figure.canvas.draw()

    def getAngle(self, fullOut=False):
        lineGrad = np.array([self.dx, self.dy])
        imgRotAngleRad = 0.5*np.pi - np.arctan2(-lineGrad[1], lineGrad[0])
        if fullOut:
            coords = np.array([[self.x0, self.y0], [self.x1, self.y1]])
            return imgRotAngleRad, coords
        return imgRotAngleRad

# =============================================================================
# Add a message to a figure as its title
# =============================================================================
def tellme(s, ax : Axes = None):
    if ax is None:
        ax = plt.gca()
    if isinstance(ax, np.ndarray):
        ax[0].set_title(s, fontsize=16)
        ax[0].figure.canvas.draw()
    else:
        ax.set_title(s, fontsize=16)
        ax.figure.canvas.draw()

# =============================================================================
# Create interactive figure
# =============================================================================
def createInteractiveFig(img=None, monProp=None, maximise=True, cmap='Greys_r', ax=None):
    if ax is None:
        cropFig, cropAx = fig, axs = plt.subplots(1, 1, num="Crop", figsize=(30, 10), squeeze=False)
        if monProp is not None:
            monX, monY, monW, monH = monProp
            cropFig.canvas.manager.window.setGeometry(monX, monY, monW, monH)

        if maximise:
            cropFig.canvas.manager.window.showMaximized()
        else:
            cropFig.canvas.manager.full_screen_toggle()
        cropAx = cropAx.flatten()
        cropAx[0].imshow(img, aspect="equal", cmap=cmap)
    else:
        cropAx = np.array([ax]).flatten()
        cropFig = cropAx[0].get_figure()

    return cropFig, cropAx


def destroyInteractiveFig(cropFig, cropAx, maximise=True):
    if cropFig is None:
        return False

    for ax in cropAx:
        ax.cla()
    if maximise:
        cropFig.canvas.manager.window.showMinimized()
    else:
        cropFig.canvas.manager.full_screen_toggle()
    cropFig.canvas.manager.window.setGeometry(0, 0, 1, 1)

    # This comes from https://github.com/matplotlib/matplotlib/issues/17109
    # felixchenier commented on May 22, 2020
    cropFig.canvas.mpl_connect('close_event', lambda _: cropFig.canvas.manager.window.destroy())
    plt.close(cropFig)

    return True

# =============================================================================
# Crop an image
# =============================================================================
def cropImage(img=None, monProp=None, maximise=True, cmap='Greys_r', ax=None, msg="", closeFig=True):
    cropFig, cropAx = createInteractiveFig(
        ax=ax, img=img, monProp=monProp, maximise=maximise, cmap=cmap
    )

    # Define the ROI
    a = ROI_rect(axes=cropAx)
    roiMessage = "Select a region of interest.\n"
    roiMessage += msg + "\n"
    roiMessage += "Happy? Key click for yes, mouse click for no."
    while True:
        tellme(roiMessage, cropAx)
        if plt.waitforbuttonpress():
            break
    cpPix = a.getCrop()

    del a

    # Close the figure object
    if closeFig:
        destroyInteractiveFig(cropFig, cropAx, maximise=maximise)

    print("     Crop region:", cpPix)

    return cpPix

# =============================================================================
# Align an image
# =============================================================================
def alignImage(img=None, monProp=None, maximise=True, cmap='Greys_r', ax=None, fromCentre=False, msg=("ptA", "ptB"), closeFig=True):
    cropFig, cropAx = createInteractiveFig(
        ax=ax, img=img, monProp=monProp, maximise=maximise, cmap=cmap
    )

    # Define the alignment angle
    if fromCentre:
        vecMessage = "Mark a second point for the line.\n"
        xLim = cropAx[0].get_xlim()
        yLim = cropAx[0].get_ylim()

        x0 = 0.5*(xLim[0]+xLim[1])
        y0 = 0.5*(yLim[0]+yLim[1])
    else:
        vecMessage = "Draw a line from %s to %s.\n" % msg
        x0 = None
        y0 = None
    vecMessage += "Happy? Key click for yes, mouse click for no."

    a = ImageRotVector(axes=cropAx, x0=x0, y0=y0)
    while True:
        tellme(vecMessage, cropAx)
        if plt.waitforbuttonpress():
            break

    imgRotAngleRad, coords = a.getAngle(fullOut=True)

    del a

    # Close the figure object
    if closeFig:
        destroyInteractiveFig(cropFig, cropAx, maximise=maximise)

    print("     Image rotation: %f [deg]" % (imgRotAngleRad*180/np.pi))

    return imgRotAngleRad, coords

# =============================================================================
# Crop and align an image
# =============================================================================
def cropAndAlign(img=None, monProp=None, maximise=True, cmap='Greys_r', ax=None):
    cropFig, cropAx = createInteractiveFig(
        ax=ax, img=img, monProp=monProp, maximise=maximise, cmap=cmap
    )

    # Do the cropping part
    cpPix = cropImage(ax=cropAx, closeFig=False)

    # Do the alignment part
    imgRotAngleRad, _ = alignImage(ax=cropAx, closeFig=False)

    # Close the figure object
    destroyInteractiveFig(cropFig, cropAx, maximise=maximise)

    return cpPix, imgRotAngleRad

# =============================================================================
#
# =============================================================================
def dist_point_to_segment(p, s0, s1):
    """
    Get the distance from the point *p* to the segment (*s0*, *s1*), where
    *p*, *s0*, *s1* are ``[x, y]`` arrays.
    """
    s01 = s1 - s0
    s0p = p - s0
    if (s01 == 0).all():
        return np.hypot(*s0p)
    # Project onto segment, without going past segment ends.
    p1 = s0 + np.clip((s0p @ s01) / (s01 @ s01), 0, 1) * s01
    return np.hypot(*(p - p1))

# =============================================================================
# Track leaflets on images
# =============================================================================
class leafletTracker:
    """
    heavily based on the polygon editor from the Matplotlib examples.

    https://matplotlib.org/stable/gallery/event_handling/poly_editor.html

    Key-bindings

      't' toggle vertex markers on and off.  When vertex markers are on,
          you can move them, delete them

      'd' delete the vertex under point

      'i' insert a vertex at point.  You must be within epsilon of the
          line connecting two existing vertices

    """

    showverts = True
    epsilon = 5         # max pixel distance to count as a vertex hit
    numPoints = 25
    baseTitle = ""

    def __init__(self, ax: Axes):
        self.ax = ax
        self.full_reset()

    def get_points(self, numPoints=None):
        if numPoints is not None:
            if numPoints < self.numPoints:
                raise ValueError("Desired number of points must not be less than available points.")
        if not self.finish:
            self.track()
        if numPoints is not None:
            if numPoints < self.points.shape[0]:
                raise ValueError("Desired number of points must not be less than available points.")
            self.numPoints = numPoints


        return self.fill_points()

    def fill_points(self, numPoints=25):
        if self.points.shape[0] < 2:
            self.finish = False
            return self.get_points(numPoints=numPoints)

        filledPoints = np.copy(self.points)

        while filledPoints.shape[0] < numPoints:
            dists = np.hypot(filledPoints[0:-1, 0]-filledPoints[1:, 0],
                             filledPoints[0:-1, 1]-filledPoints[1:, 1],)
            indMax = np.where(dists==dists.max())[0][0]
            newPt = 0.5*(filledPoints[indMax,:]+filledPoints[indMax+1,:])
            filledPoints = np.insert(filledPoints, indMax+1, newPt, axis=0)
            # break

        return filledPoints

    def full_reset(self):
        self.reset = False
        self.finish = False
        self.abort = False
        self.initialised = False # boolean for initialisation
        self.countE = 0          # count number of times enter has been hit
        self.points = None       # variable containing tracked points
        self.cids = None
        self.poly = None
        self.line = None
        self.canvas = None
        self.background = None

    def track(self):
        # Initialise if needed
        if not self.initialised or self.reset:
            self.initialise()
            self.reset = False

        # Connect
        self.connect()

        # Track points
        while not self.finish or not self.abort:
            if plt.waitforbuttonpress():
                if self.finish or self.reset or self.abort:
                    break

        # Something bad happened
        if self.abort:
            self.disconnect(full=True)
            raise ValueError("Tracking aborted!!")

        # Disconnect
        self.disconnect(full=self.reset)

        if self.finish:
            self.finish = False
            return True
        else:
            return self.track()

    def initialise(self, points=None, viewPolygon=False):
        if points is None:
            self.ax.set_title(self.baseTitle+"Click on the leaflet points.\nStart from  annulus.",
                            color="k", fontsize=16, x=0, y=1, pad=-14, fontweight="bold", ha="left", va="top")
            self.ax.figure.canvas.draw()
            points = np.asarray(plt.ginput(50, timeout=-1))

        # Adjust if no points marked
        if points.shape[0] == 0:
            # xMin, xMax = self.ax.get_xlim()
            # yMin, yMax = self.ax.get_ylim()
            # ptsTrack = 0.5*np.array([[xMin+xMax, yMin+yMax]])
            # Set points variable
            self.points = np.nan*np.empty(shape=[1,2])
            self.finish = True
            return False
        else:
            # Set points variable
            self.points = points
            # Create polygon
            self.viewPolygon = viewPolygon
            self.poly = Polygon(self.points,
                                closed=False, animated=True)
            # self.ax.add_patch(self.poly)
            # self.poly.set_alpha(0.3)
            # self.poly.set_visible(self.viewPolygon)
            # Line
            self.line = Line2D(self.points[:, 0], self.points[:, 1],
                            marker='o', markerfacecolor='r',
                            animated=True)
            # self.line.set_color('tab:green')
            # self.line.set_marker('o')
            # self.line.set_markerfacecolor('tab:red')
            # self.line.set_alpha(0.5)
            # self.line.set_linewidth(2)
            # self.ax.add_line(self.line)

            # self.canvas = self.poly.figure.canvas

            # This updates the line whenever the poly is changed
            self.cid = self.poly.add_callback(self.poly_changed)
            # Index of active vert
            self._ind = None

            # This goes to True once the tracking is done
            self.finish = False

            self.add_to_figure()


            self.initialised = True

            return True

    def add_to_figure(self):
        self.ax.add_patch(self.poly)
        self.ax.add_line(self.line)
        self.canvas = self.poly.figure.canvas

    def remove_from_figure(self):
        self.poly.remove()
        self.line.remove()
        self.canvas.draw_idle()


    def finalise(self):
        self.poly.set_visible(False)
        self.line.set_visible(True)
        self.line.set_color('tab:cyan')
        self.line.set_alpha(0.7)
        self.finish = False
        # Disconnect
        # self.disconnect()
        return True

    def connect(self):
        self.poly.set_alpha(0.3)
        self.poly.set_visible(self.viewPolygon)
        self.line.set_color('tab:green')
        self.line.set_marker('o')
        self.line.set_markerfacecolor('tab:red')
        self.line.set_alpha(0.5)
        self.line.set_linewidth(5)
        self.cids = [None, None, None, None, None]
        self.cids[0] = self.canvas.mpl_connect('draw_event', self.on_draw)
        self.cids[1] = self.canvas.mpl_connect('button_press_event', self.on_button_press)
        self.cids[2] = self.canvas.mpl_connect('key_press_event', self.on_key_press)
        self.cids[3] = self.canvas.mpl_connect('button_release_event', self.on_button_release)
        self.cids[4] = self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        # Update plot
        self.ax.set_title(self.baseTitle +
                          "Press 'i' or '3' to insert a new point.\n" +
                          "Press 'd' or '2' to delete a point.\n" +
                          "Press 'a' or '1' to restart. \n" +
                          "Drag points at will. Hit 'enter' or '4' to finish.",
                          color="k", fontsize=16, x=0, y=1, pad=-14, fontweight="bold", ha="left", va="top")
        self.on_draw(None)
        self.canvas.draw_idle()

    def disconnect(self, full=False):
        self.ax.set_title("")
        self.poly.set_visible(False)
        self.line.set_visible(True)
        self.line.set_color('tab:cyan')
        self.line.set_alpha(0.3)
        self.on_draw(None)
        self.canvas.draw_idle()
        # DO NOT DISCONNECT THE DRAW EVENT
        for cidI in range(1,5):
            self.canvas.mpl_disconnect(self.cids[cidI])
        # ... UNLESS IT'S A FULL DISCONNECT
        if full:
            self.canvas.mpl_disconnect(self.cids[0])
        self.cids = None


    def on_draw(self, event):
        self.background = self.canvas.copy_from_bbox(self.ax.bbox)
        self.ax.draw_artist(self.poly)
        self.ax.draw_artist(self.line)
        # do not need to blit here, this will fire before the screen is
        # updated

    def poly_changed(self, poly):
        """This method is called whenever the pathpatch object is called."""
        # only copy the artist props to the line (except visibility)
        vis = self.line.get_visible()
        Artist.update_from(self.line, poly)
        self.line.set_visible(vis)  # don't use the poly visibility state

    def get_ind_under_point(self, event):
        """
        Return the index of the point closest to the event position or *None*
        if no point is within ``self.epsilon`` to the event position.
        """
        # display coords
        # xy = np.asarray(self.poly.xy)
        xy = self.points
        xyt = self.poly.get_transform().transform(xy)
        xt, yt = xyt[:, 0], xyt[:, 1]
        d = np.hypot(xt - event.x, yt - event.y)
        indseq, = np.nonzero(d == d.min())
        ind = indseq[0]

        if d[ind] >= self.epsilon:
            ind = None

        return ind

    def on_button_press(self, event):
        """Callback for mouse button presses."""
        if not self.showverts:
            return
        if event.inaxes is None:
            return
        if event.button != 1:
            return
        self._ind = self.get_ind_under_point(event)

    def on_button_release(self, event):
        """Callback for mouse button releases."""
        if not self.showverts:
            return
        if event.button != 1:
            return
        self._ind = None

    def on_key_press(self, event):
        """Callback for key presses."""
        if not event.inaxes:
            return

        if event.key == 'enter' or event.key == '4':
            self.countE += 1
            # if self.countE > 1:
            self.finish = True
        elif event.key == "6":
            self.abort = True
        elif event.key == 'r' or event.key == "5":
            # Reset points
            self.reset = True
        elif event.key == 'a' or event.key == "1":
            ind = self.get_ind_under_point(event)
            # Keep only annulus or following points
            if ind is not None:
                self.points = self.points[0:ind+1, :].reshape(-1,2)
            else:
                self.points = self.points[0, :].reshape(1,2)

            self.poly.xy = self.points
            self.line.set_data(zip(*self.poly.xy))
        elif event.key == 'u':
            self.viewPolygon = not self.viewPolygon
            self.poly.set_visible(self.viewPolygon)
        elif event.key == 't':
            self.showverts = not self.showverts
            self.line.set_visible(self.showverts)
            if not self.showverts:
                self._ind = None
        elif event.key == 'd' or event.key == "2":
            ind = self.get_ind_under_point(event)
            if ind is not None:
                self.points = np.delete(self.points,
                                         ind, axis=0)
                self.poly.xy = self.points
                self.line.set_data(zip(*self.poly.xy))
        elif event.key == 'i' or event.key == "3":
            self.add_point(np.array([[event.xdata, event.ydata]]))
        if self.line.stale:
            self.canvas.draw_idle()

    def on_mouse_move(self, event):
        """Callback for mouse movements."""
        if not self.showverts:
            return
        if self._ind is None:
            return
        if event.inaxes is None:
            return
        if event.button != 1:
            return
        x, y = event.xdata, event.ydata

        self.poly.xy[self._ind] = x, y
        # (ADLM) The lines below were commented because they consider a
        # closed polygon, which is not my case
        # if self._ind == 0:
        #     self.poly.xy[-1] = x, y
        # elif self._ind == len(self.poly.xy) - 1:
        #     self.poly.xy[0] = x, y
        self.line.set_data(zip(*self.poly.xy))

        self.canvas.restore_region(self.background)
        self.ax.draw_artist(self.poly)
        self.ax.draw_artist(self.line)
        self.canvas.blit(self.ax.bbox)


    def add_point(self, newPt):
        # Append
        points = np.append(self.points, newPt, axis=0)
        # Create output variable
        pointsSorted = np.empty_like(points)
        pointsSorted[0, :] = points[0, :]
        # Sort
        pRef = points[0, :]
        tempPts = points[1:, :]
        seqN = 0

        while len(tempPts) > 0:
            # Find point closest to referenc
            distV = np.linalg.norm(tempPts-pRef,axis=1)
            distI = np.where(distV == distV.min())[0]
            # Store it
            seqN += 1
            pointsSorted[seqN, :] = tempPts[distI, :]
            # Update ref
            pRef = tempPts[distI, :]
            # Remove it from temp
            tempPts = np.delete(tempPts, obj=distI, axis=0)

        self.points = pointsSorted

        self.poly.xy = self.points
        self.line.set_data(zip(*self.poly.xy))

    def replace_points(self, points, onlyFirst=False):
        if onlyFirst:
            points = points[0, :].reshape(1,2)
        if self.initialised:
            if onlyFirst:
                self.points[0, :] = points
            else:
                self.points = points
            self.poly.xy = self.points
            self.line.set_data(zip(*self.poly.xy))
        else:
            self.initialise(points=points)



# =============================================================================
# Track leaflets v2.0
# =============================================================================
class leafletTrackerB:

    showverts = True
    epsilon = 5         # max pixel distance to count as a vertex hit
    numPoints = 25
    baseTitle = ""

    def __init__(self, ax: Axes):
        self.ax = ax
        self.full_reset()

    def full_reset(self):
        self.reset = False
        self.finish = False
        self.abort = False
        self.initialised = False # boolean for initialisation
        self.countE = 0          # count number of times enter has been hit
        self.points = None       # variable containing tracked points
        self.cids = None
        self.poly = None
        self.line = None
        self.canvas = None
        self.background = None

    def get_points(self, numPoints=None):
        if numPoints is not None:
            if numPoints < self.numPoints:
                raise ValueError("Desired number of points must not be less than available points.")
        if not self.finish:
            self.track()
        if numPoints is not None:
            if numPoints < self.points.shape[0]:
                raise ValueError("Desired number of points must not be less than available points.")
            self.numPoints = numPoints

        return self.fill_points()

    def track(self):
        # Initialise if needed
        if not self.initialised or self.reset:
            self.initialise()
            self.reset = False

        # Connect
        self.connect()

        # Track points
        while not self.finish or not self.abort:
            if plt.waitforbuttonpress():
                if self.finish or self.reset or self.abort:
                    break

        # Something bad happened
        if self.abort:
            self.disconnect(full=True)
            raise ValueError("Tracking aborted!!")

        # Disconnect
        self.disconnect(full=self.reset)

        if self.finish:
            self.finish = False
            return True
        else:
            return self.track()