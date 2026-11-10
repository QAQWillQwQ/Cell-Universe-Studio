import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import math
from PyQt5 import QtCore, QtGui, QtWidgets
from celluniverse_napari_app.editor.lineage_tree import TreeView


def setup_view():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    scene = QtWidgets.QGraphicsScene()
    scene.setSceneRect(-1000,-1000,2000,2000)
    view = TreeView(scene); view.resize(600,500); view.show(); app.processEvents()
    return app, scene, view


def wheel(view, pixels=0, ticks=0):
    point=QtCore.QPointF(300,250)
    event=QtGui.QWheelEvent(point,point,QtCore.QPoint(0,pixels),QtCore.QPoint(0,ticks),
                           QtCore.Qt.NoButton,QtCore.Qt.NoModifier,QtCore.Qt.NoScrollPhase,False)
    view.wheelEvent(event)


def test_pixel_and_angle_zoom_are_reversible_and_zero_is_noop():
    app, scene, view=setup_view()
    try:
        for _ in range(8): wheel(view,pixels=-20)
        small=view.transform().m11(); assert small < 1
        for _ in range(8): wheel(view,pixels=20)
        assert math.isclose(view.transform().m11(),1)
        wheel(view,ticks=-120); wheel(view,ticks=120)
        assert math.isclose(view.transform().m11(),1)
        wheel(view)
        assert math.isclose(view.transform().m11(),1)
        view.zoom_at(.0001,QtCore.QPoint(300,250));wheel(view,ticks=120)
        assert view.transform().m11() > .05
        view.zoom_at(10000,QtCore.QPoint(300,250));wheel(view,ticks=-120)
        assert view.transform().m11() < 8
    finally: view.close()


def test_native_pinch_and_drag_over_node_do_not_trigger_selection():
    app, scene, view=setup_view()
    try:
        for value in (-.4,.4):
            p=QtCore.QPointF(300,250)
            event=QtGui.QNativeGestureEvent(QtCore.Qt.ZoomNativeGesture,p,p,p,value,0,0)
            app.sendEvent(view.viewport(),event)
        assert math.isclose(view.transform().m11(),1)
        view.zoom_at(2,QtCore.QPoint(300,250))
        item=scene.addRect(-40,-40,80,80);item.setFlag(item.ItemIsSelectable);item.setData(0,'node')
        view.centerOn(0,0);app.processEvents()
        point=view.mapFromScene(QtCore.QPointF(0,0))
        def mouse(kind, pos, button, buttons):
            app.sendEvent(view.viewport(),QtGui.QMouseEvent(kind,QtCore.QPointF(pos),button,buttons,QtCore.Qt.NoModifier))
        old=view.horizontalScrollBar().value()
        mouse(QtCore.QEvent.MouseButtonPress,point,QtCore.Qt.LeftButton,QtCore.Qt.LeftButton)
        mouse(QtCore.QEvent.MouseMove,point+QtCore.QPoint(80,50),QtCore.Qt.NoButton,QtCore.Qt.LeftButton)
        mouse(QtCore.QEvent.MouseButtonRelease,point+QtCore.QPoint(80,50),QtCore.Qt.LeftButton,QtCore.Qt.NoButton)
        assert not scene.selectedItems()
        assert view.horizontalScrollBar().value() != old
        point=view.mapFromScene(QtCore.QPointF(0,0))
        mouse(QtCore.QEvent.MouseButtonPress,point,QtCore.Qt.LeftButton,QtCore.Qt.LeftButton)
        mouse(QtCore.QEvent.MouseButtonRelease,point,QtCore.Qt.LeftButton,QtCore.Qt.NoButton)
        assert scene.selectedItems() == [item]
    finally:view.close()


def test_large_frame_tree_fit_can_zoom_out_and_back_without_floor_jump():
    app, scene, view = setup_view()
    try:
        scene.setSceneRect(-16000,-16000,32000,32000)
        view.fitInView(scene.sceneRect(),QtCore.Qt.KeepAspectRatio)
        fitted = view.transform().m11()
        assert 0 < fitted < .05
        wheel(view,ticks=-120)
        assert view.transform().m11() < fitted
        wheel(view,ticks=120)
        assert math.isclose(view.transform().m11(),fitted)
        wheel(view,pixels=-20)
        assert view.transform().m11() < fitted
        wheel(view,pixels=20)
        assert math.isclose(view.transform().m11(),fitted)
    finally:
        view.close()
