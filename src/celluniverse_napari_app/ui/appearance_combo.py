"""Small appearance selectors with a full sized, independently laid out menu."""
from PyQt5 import QtCore, QtWidgets


class AppearanceComboBox(QtWidgets.QComboBox):
    def showPopup(self):
        # QComboBox's private menu inherits the compact toolbar constraints.
        # A real QMenu sizes every row before showing and uses Studio's native
        # popup material without changing the combo's data or signals.
        menu = QtWidgets.QMenu(self)
        menu.setMinimumWidth(max(self.width(), 130))
        group = QtWidgets.QActionGroup(menu)
        group.setExclusive(True)
        for index in range(self.count()):
            action = menu.addAction(self.itemText(index))
            action.setCheckable(True)
            action.setChecked(index == self.currentIndex())
            action.setEnabled(bool(self.model().flags(self.model().index(index, self.modelColumn())) & QtCore.Qt.ItemIsEnabled))
            group.addAction(action)
            action.triggered.connect(lambda checked=False, row=index: self.setCurrentIndex(row))
            if index == self.currentIndex():
                menu.setActiveAction(action)
        self._appearance_menu = menu
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.mapToGlobal(QtCore.QPoint(0, self.height() + 4)))

    def hidePopup(self):
        menu = getattr(self, '_appearance_menu', None)
        if menu is not None:
            from PyQt5 import sip
            if not sip.isdeleted(menu):
                menu.close()
        super().hidePopup()
