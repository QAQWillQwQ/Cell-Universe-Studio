from __future__ import annotations

from .._locations import RESOURCE_ROOT

from dataclasses import dataclass
from pathlib import Path

from PyQt5 import QtCore, QtGui, QtWidgets


class ThemeNotifier(QtCore.QObject):
    changed = QtCore.pyqtSignal(str)


def theme_notifier():
    app = QtWidgets.QApplication.instance()
    notifier = getattr(app, "_studio_theme_notifier", None)
    if notifier is None:
        notifier = ThemeNotifier(app)
        app._studio_theme_notifier = notifier
    return notifier


def current_theme():
    app = QtWidgets.QApplication.instance()
    return LIGHT_THEME if app is not None and app.property("cellGenesisTheme") == "light" else DARK_THEME


@dataclass(frozen=True)
class Theme:
    name: str
    window: str
    panel: str
    panel_alt: str
    input_bg: str
    input_alt: str
    text: str
    muted: str
    faint: str
    border: str
    border_strong: str
    accent: str
    accent_hover: str
    accent_soft: str
    button: str
    button_hover: str
    danger: str
    log_bg: str
    canvas_bg: str


DARK_THEME = Theme(
    name="dark",
    window="#0b0b0c",
    panel="#171718",
    panel_alt="#202123",
    input_bg="#09090a",
    input_alt="#111113",
    text="#f2f2f3",
    muted="#b8b9bd",
    faint="#777a80",
    border="#2d2e31",
    border_strong="#494b50",
    accent="#73767d",
    accent_hover="#8c8f96",
    accent_soft="rgba(255, 255, 255, 0.12)",
    button="#242529",
    button_hover="#313238",
    danger="#ff6b6b",
    log_bg="#050506",
    canvas_bg="#030304",
)


LIGHT_THEME = Theme(
    name="light",
    window="#eef2f8",
    panel="#ffffff",
    panel_alt="#f6f8fc",
    input_bg="#ffffff",
    input_alt="#f3f6fb",
    text="#182033",
    muted="#5c6678",
    faint="#8993a5",
    border="#d3dbea",
    border_strong="#b8c4d8",
    accent="#1778ff",
    accent_hover="#005ee6",
    accent_soft="rgba(23, 120, 255, 0.13)",
    button="#f7f9fd",
    button_hover="#edf3ff",
    danger="#c93535",
    log_bg="#f7f9fd",
    canvas_bg="#e8edf6",
)


def _palette(theme: Theme) -> QtGui.QPalette:
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor(theme.window))
    palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(theme.text))
    palette.setColor(QtGui.QPalette.Base, QtGui.QColor(theme.input_bg))
    palette.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor(theme.input_alt))
    palette.setColor(QtGui.QPalette.ToolTipBase, QtGui.QColor(theme.panel))
    palette.setColor(QtGui.QPalette.ToolTipText, QtGui.QColor(theme.text))
    palette.setColor(QtGui.QPalette.Text, QtGui.QColor(theme.text))
    palette.setColor(QtGui.QPalette.Button, QtGui.QColor(theme.button))
    palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(theme.text))
    palette.setColor(QtGui.QPalette.BrightText, QtGui.QColor(theme.danger))
    palette.setColor(QtGui.QPalette.Highlight, QtGui.QColor(theme.accent))
    palette.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor("#ffffff"))
    palette.setColor(QtGui.QPalette.PlaceholderText, QtGui.QColor(theme.muted))
    palette.setColor(QtGui.QPalette.Mid, QtGui.QColor(theme.border_strong))
    palette.setColor(QtGui.QPalette.Midlight, QtGui.QColor(theme.border))
    palette.setColor(QtGui.QPalette.Light, QtGui.QColor(theme.panel_alt))
    palette.setColor(QtGui.QPalette.Dark, QtGui.QColor(theme.border_strong))
    for role in (QtGui.QPalette.WindowText, QtGui.QPalette.Text, QtGui.QPalette.ButtonText):
        palette.setColor(QtGui.QPalette.Disabled, role, QtGui.QColor(theme.muted))
    return palette


def stylesheet(theme: Theme) -> str:
    from .visual_style import fancy_effects_enabled
    if not fancy_effects_enabled():
        return minimal_stylesheet(theme) + popup_stylesheet(theme)
    if theme.name == "light":
        workspace_wash = (
            "qlineargradient(x1:0, y1:0, x2:1, y2:1, "
            "stop:0 rgba(249, 247, 255, 224), "
            "stop:0.48 rgba(237, 246, 255, 218), "
            "stop:1 rgba(239, 251, 247, 224))"
        )
        glass_panel = "rgba(238, 233, 252, 210)"
        glass_panel_active = "rgba(235, 227, 252, 92)"
        glass_border = "rgba(72, 91, 123, 82)"
        glass_border_active = "rgba(255, 255, 255, 178)"
        native_control_bg = "rgba(250, 252, 255, 38)"
        native_control_hover = "rgba(255, 255, 255, 82)"
        native_control_border = "rgba(52, 68, 92, 105)"
        native_control_hover_border = "rgba(31, 53, 86, 165)"
        voxel_panel = "rgba(224, 211, 248, 218)"
        voxel_panel_active = "rgba(220, 204, 248, 92)"
        dataset_panel = "rgba(209, 229, 251, 218)"
        dataset_panel_active = "rgba(199, 222, 250, 86)"
        sequence_panel = "rgba(224, 216, 247, 150)"
        sequence_panel_active = "rgba(218, 207, 246, 40)"
        overlay_border = "rgba(77, 91, 121, 112)"
        overlay_border_active = "rgba(255, 255, 255, 205)"
        overlay_button = "rgba(236, 241, 250, 185)"
        overlay_button_active = "rgba(247, 249, 255, 72)"
        overlay_button_hover = "rgba(255, 255, 255, 205)"
        advanced_panel = "rgba(239, 242, 250, 138)"
        control_input = "rgba(255, 255, 255, 158)"
        control_input_focus = "rgba(255, 255, 255, 218)"
        button_top = "rgba(255, 255, 255, 172)"
        button_bottom = "rgba(226, 235, 247, 136)"
        section_top = "rgba(255, 255, 255, 116)"
        section_bottom = "rgba(221, 232, 249, 56)"
    else:
        workspace_wash = (
            "qlineargradient(x1:0, y1:0, x2:1, y2:1, "
            "stop:0 rgba(4, 6, 12, 84), "
            "stop:0.52 rgba(8, 7, 18, 78), "
            "stop:1 rgba(3, 10, 14, 88))"
        )
        glass_panel = "rgba(15, 20, 34, 142)"
        glass_panel_active = "rgba(15, 20, 34, 38)"
        glass_border = "rgba(235, 242, 255, 78)"
        glass_border_active = "rgba(245, 249, 255, 118)"
        native_control_bg = "rgba(28, 35, 48, 30)"
        native_control_hover = "rgba(72, 88, 112, 65)"
        native_control_border = "rgba(244, 248, 255, 118)"
        native_control_hover_border = "rgba(255, 255, 255, 170)"
        voxel_panel = "rgba(31, 24, 48, 196)"
        voxel_panel_active = "rgba(20, 24, 34, 28)"
        dataset_panel = "rgba(25, 31, 52, 196)"
        dataset_panel_active = "rgba(20, 25, 39, 26)"
        sequence_panel = "rgba(24, 25, 48, 120)"
        sequence_panel_active = "rgba(17, 22, 35, 12)"
        overlay_border = "rgba(232, 239, 248, 108)"
        overlay_border_active = "rgba(244, 248, 255, 126)"
        overlay_button = "rgba(76, 86, 103, 122)"
        overlay_button_active = "rgba(29, 37, 50, 34)"
        overlay_button_hover = "rgba(93, 112, 140, 160)"
        advanced_panel = "rgba(8, 13, 21, 88)"
        control_input = "rgba(9, 14, 24, 142)"
        control_input_focus = "rgba(20, 30, 46, 190)"
        button_top = "rgba(180, 203, 233, 56)"
        button_bottom = "rgba(74, 98, 132, 40)"
        section_top = "rgba(191, 212, 242, 28)"
        section_bottom = "rgba(41, 63, 92, 22)"
    return f"""
    QMainWindow, QDialog {{
        background: {theme.window};
        color: {theme.text};
    }}

    QWidget#SharedWorkspaceSurface {{
        background: {theme.window};
    }}

    QWidget {{
        color: {theme.text};
        font-family: "Helvetica Neue", Arial, sans-serif;
        font-size: 13px;
        selection-background-color: {theme.accent};
        selection-color: #ffffff;
    }}

    QScrollArea#ControlsScroll,
    QScrollArea[glassControlsScroll="true"] {{
        background: transparent;
        border: 0;
    }}

    QScrollArea#ControlsScroll > QWidget > QWidget,
    QScrollArea[glassControlsScroll="true"] > QWidget > QWidget {{
        background: transparent;
    }}

    QFrame#ControlPanel {{
        background: {glass_panel};
        border: 0;
        border-right: 1px solid {glass_border};
    }}

    QFrame#ControlPanel[nativeGlassActive="true"] {{
        background: {glass_panel_active};
        border-right-color: {glass_border_active};
    }}

    QWidget#ControlPanelContents {{
        background: transparent;
    }}

    QFrame#ControlsHeader {{
        background: {section_top};
        border: 0;
        border-bottom: 1px solid {glass_border};
    }}

    QLabel#ControlsTitle {{
        color: {theme.text};
        font-size: 14px;
        font-weight: 700;
    }}

    QToolButton#ControlPanelToggleButton {{
        background: {overlay_button};
        color: {theme.text};
        border: 1px solid {glass_border};
        border-radius: 10px;
        padding: 0;
    }}

    QToolButton#ControlPanelToggleButton:hover {{
        background: {theme.button_hover};
        color: {theme.text};
        border-color: {theme.accent};
    }}

    QFrame#CollapsibleSection {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                    stop:0 {section_top}, stop:1 {section_bottom});
        border: 1px solid {glass_border};
        border-radius: 14px;
    }}

    QFrame#CollapsibleSection[expanded="true"] {{
        border-color: {overlay_border};
    }}

    QFrame#SectionHeader, QWidget#SectionBody {{
        background: transparent;
        border: 0;
    }}

    QLabel#SectionTitle {{
        color: {theme.text};
        font-weight: 700;
    }}

    QToolButton#SectionToggleButton,
    QToolButton#AllSectionsToggleButton {{
        background: transparent;
        color: {theme.muted};
        border: 0;
        border-radius: 6px;
        padding: 0;
    }}

    QToolButton#SectionToggleButton:hover,
    QToolButton#AllSectionsToggleButton:hover {{
        background: {theme.button_hover};
        color: {theme.text};
    }}

    QWidget#FullWidthControl {{
        background: transparent;
    }}

    QToolBar#AppearanceBar {{
        background: {glass_panel};
        border: 1px solid {glass_border};
        border-radius: 18px;
        spacing: 0;
        padding: 4px 8px;
    }}

    QToolBar#AppearanceBar[nativeGlassActive="true"] {{
        background: transparent;
        border-color: {glass_border_active};
    }}

    QToolBar#AppearanceBar QComboBox {{
        min-height: 18px;
        padding: 4px 7px;
    }}

    QToolBar#AppearanceBar QComboBox::drop-down {{
        width: 20px;
    }}

    QMenuBar {{
        background: {theme.window};
        color: {theme.text};
        border-bottom: 1px solid {theme.border};
    }}

    QMenuBar::item:selected {{
        background: {theme.accent_soft};
        border-radius: 5px;
    }}

    QMenu {{
        background: {theme.panel};
        color: {theme.text};
        border: 1px solid {theme.border};
        border-radius: 8px;
        padding: 6px;
    }}

    QMenu[appLiquidGlass="true"] {{
        background: {glass_panel};
        border: 1px solid {glass_border};
        border-radius: 12px;
        padding: 7px;
    }}

    QMenu[appLiquidGlass="true"][nativeGlassActive="true"] {{
        background: {glass_panel_active};
        border-color: {glass_border_active};
    }}

    QMenu::item {{
        padding: 6px 20px;
        border-radius: 6px;
    }}

    QMenu[appLiquidGlass="true"]::item {{
        padding: 7px 22px;
        border-radius: 8px;
        background: transparent;
    }}

    QMenu::item:selected {{
        background: {theme.accent_soft};
        color: {theme.text};
    }}

    QMenu[appLiquidGlass="true"]::item:selected {{
        background: {overlay_button_hover};
        color: {theme.text};
    }}

    QMenu[appLiquidGlass="true"]::separator {{
        height: 1px;
        margin: 6px 10px;
        background: {glass_border};
    }}

    QLabel#AppTitle {{
        color: {theme.text};
        font-size: 15px;
        font-weight: 700;
        letter-spacing: 0px;
    }}

    QLabel#HomeTitle {{
        color: {theme.text};
        font-size: 34px;
        font-weight: 800;
        letter-spacing: 0px;
    }}

    QLabel#HomeSubtitle {{
        color: {theme.muted};
        font-size: 15px;
        font-weight: 600;
    }}

    QScrollArea#HomeScrollArea,
    QScrollArea#HomeScrollArea > QWidget > QWidget,
    QWidget#HomeContents {{
        background: transparent;
        border: 0;
    }}

    QFrame#HomeCard,
    QFrame#StorageManagerCard {{
        background: {glass_panel};
        border: 1px solid {glass_border};
        border-radius: 14px;
    }}

    QFrame#HomeCard[nativeGlassActive="true"],
    QFrame#StorageManagerCard[nativeGlassActive="true"] {{
        background: {glass_panel_active};
        border-color: {glass_border_active};
    }}

    QLabel#HomeCardTitle {{
        color: {theme.text};
        font-size: 20px;
        font-weight: 800;
    }}

    QLabel#HomeCardBody {{
        color: {theme.muted};
        font-size: 13px;
        line-height: 1.35em;
    }}

    QLabel#StorageSummary {{
        color: {theme.accent};
        font-size: 13px;
        font-weight: 700;
    }}

    QLabel#StorageFieldLabel {{
        color: {theme.text};
        font-weight: 700;
    }}

    QLabel#StorageNote {{
        color: {theme.muted};
        font-size: 12px;
    }}

    QLineEdit#StoragePath {{
        background: {theme.input_bg};
        color: {theme.text};
        border: 1px solid {theme.border_strong};
        border-radius: 7px;
        padding: 7px 10px;
    }}

    QTreeWidget#StorageOutputTable {{
        background: {theme.input_bg};
        alternate-background-color: {theme.panel_alt};
        border: 1px solid {theme.border};
        border-radius: 9px;
    }}

    QTreeWidget#StorageOutputTable::item {{
        padding: 6px;
    }}

    QPushButton#DestructiveButton {{
        background: rgba(176, 49, 58, 175);
        border-color: rgba(255, 151, 157, 130);
        color: white;
    }}

    QPushButton#DestructiveButton:hover {{
        background: rgba(205, 54, 65, 220);
        border-color: rgba(255, 180, 185, 190);
    }}

    QScrollArea#DatasetGalleryPage,
    QScrollArea#DatasetGalleryPage > QWidget > QWidget,
    QWidget#DatasetGalleryContents {{
        background: transparent;
        border: 0;
    }}

    QLabel#DatasetGalleryTitle {{
        background: transparent;
        color: {theme.text};
        border: 0;
        padding: 2px 2px 6px 2px;
        font-family: "Helvetica Neue", Arial, sans-serif;
        font-size: 29px;
        font-weight: 700;
        letter-spacing: 0.2px;
    }}

    QFrame#DatasetCard {{
        background: transparent;
        border: 0;
    }}

    QFrame#DatasetCard:hover {{
        background: transparent;
    }}

    QFrame#CreateDatasetCard {{
        background: {glass_panel};
        border: 1px dashed {glass_border};
        border-radius: 14px;
    }}

    QFrame#CreateDatasetCard[nativeGlassActive="true"] {{
        background: {glass_panel_active};
        border-color: {glass_border_active};
    }}

    QFrame#DatasetPreviewHost,
    QLabel#DatasetPreview {{
        background: #05070b;
        border: 0;
        border-radius: 7px;
        color: {theme.muted};
        font-size: 14px;
        font-weight: 600;
    }}

    QFrame#DatasetGlassTitle {{
        background: rgba(15, 18, 23, 122);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 58);
        border-radius: 8px;
    }}

    QFrame#DatasetGlassTitle[nativeGlassActive="true"] {{
        background: rgba(15, 20, 29, 44);
        border: 1px solid rgba(255, 255, 255, 108);
    }}

    QLabel#DatasetCardTitle {{
        background: transparent;
        color: #ffffff;
        border: 0;
        padding: 0;
        font-family: "Helvetica Neue", Arial, sans-serif;
        font-size: 17px;
        font-weight: 600;
        letter-spacing: 0.1px;
    }}

    QLabel#DatasetSequenceBadge {{
        background: rgba(15, 18, 23, 150);
        color: #ffffff;
        border: 0;
        border-top: 1px solid rgba(255, 255, 255, 38);
        padding: 5px;
        font-size: 15px;
        font-weight: 700;
    }}

    QPushButton#DatasetGalleryBackButton {{
        min-height: 34px;
        padding: 4px 13px;
    }}

    QLabel#DatasetSequenceHint {{
        color: {theme.muted};
        font-size: 15px;
        font-weight: 600;
    }}

    QLabel#DatasetPathLost {{
        color: {theme.danger};
        font-size: 17px;
        font-weight: 700;
    }}

    QFrame#CreateDatasetCard {{
        background: {glass_panel};
        border: 1px dashed {glass_border};
        border-radius: 14px;
    }}

    QFrame#CreateDatasetCard:hover {{
        background: {theme.accent_soft};
        border: 1px solid {theme.accent};
    }}

    QLabel#CreateDatasetPlus {{
        background: {theme.accent_soft};
        color: {theme.text};
        border: 1px solid {theme.border_strong};
        border-radius: 27px;
        min-width: 54px;
        max-width: 54px;
        min-height: 54px;
        max-height: 54px;
        font-size: 34px;
        font-weight: 300;
    }}

    QLabel#CreateDatasetTitle {{
        color: {theme.text};
        font-size: 19px;
        font-weight: 700;
    }}

    QLabel#CreateDatasetHint {{
        color: {theme.muted};
        font-size: 13px;
        font-weight: 500;
    }}

    QPushButton#DatasetChoosePath {{
        min-width: 150px;
    }}

    QLabel#MutedLabel, QLabel#WorkflowLabel {{
        color: {theme.muted};
        font-weight: 600;
    }}

    QWidget#NavigationBarContents, QWidget#NavigationArea, QWidget#NavigationButtons,
    QWidget#AppearanceControls, QPushButton#NavButton, QPushButton#NavButton:checked,
    QPushButton#NavButton:hover, QPushButton#NavButton:pressed {{
        background: transparent;
        border: none;
    }}

    QPushButton#NavButton {{
        min-height: 18px;
        padding: 4px 9px;
        border-radius: 6px;
        /* Matches the app's base text. The tab paints its own label, so this
           is what its font metrics start from. */
        font-size: 13px;
    }}

    QTabWidget::pane {{
        background: {theme.window};
        border: 0;
        padding: 8px;
    }}

    QTabBar::tab {{
        background: {theme.panel};
        color: {theme.muted};
        border: 1px solid {theme.border};
        border-bottom-color: {theme.border};
        padding: 7px 18px;
        min-width: 140px;
    }}

    QTabBar::tab:first {{
        border-top-left-radius: 9px;
        border-bottom-left-radius: 9px;
    }}

    QTabBar::tab:last {{
        border-top-right-radius: 9px;
        border-bottom-right-radius: 9px;
    }}

    QTabBar::tab:selected {{
        background: {theme.accent};
        color: #ffffff;
        border-color: {theme.accent};
        font-weight: 700;
    }}

    QGroupBox {{
        background: {glass_panel};
        border: 1px solid {glass_border};
        border-radius: 12px;
        margin-top: 18px;
        padding: 12px;
        font-weight: 700;
    }}

    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 14px;
        padding: 0 7px;
        color: {theme.muted};
        background: transparent;
    }}

    QWidget[pageGlassSurface="true"] {{
        background: {glass_panel};
        border: 1px solid {glass_border};
        border-radius: 14px;
    }}

    QWidget[pageGlassSurface="true"][nativeGlassActive="true"] {{
        background: {glass_panel_active};
        border-color: {glass_border_active};
    }}

    QFrame#SharedBackdropWash {{
        background: {workspace_wash};
        border: 0;
    }}

    QScrollArea#RecentFilesScroll, QWidget#RecentFilesViewport,
    QWidget#RecentFilesContent {{
        background: transparent;
        border: 0;
    }}

    QScrollArea#RecentFilesScroll QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 0;
        border: 0;
    }}

    QScrollArea#RecentFilesScroll QScrollBar::handle:vertical {{
        background: {overlay_border_active};
        border-radius: 4px;
        min-height: 36px;
        margin: 1px 2px;
    }}

    QScrollArea#RecentFilesScroll QScrollBar::add-line:vertical,
    QScrollArea#RecentFilesScroll QScrollBar::sub-line:vertical {{
        height: 0;
        border: 0;
        background: transparent;
    }}

    QScrollArea#RecentFilesScroll QScrollBar::add-page:vertical,
    QScrollArea#RecentFilesScroll QScrollBar::sub-page:vertical {{
        background: transparent;
    }}

    QFrame#RecentTiffPanel {{
        background: {glass_panel};
        border: 1px solid {glass_border};
        border-radius: 18px;
    }}

    QFrame#RecentTiffPanel[nativeGlassActive="true"] {{
        background: transparent;
        border-color: {glass_border_active};
    }}

    QLabel#RecentTiffTitle {{
        color: {theme.text};
        font-size: 24px;
        font-weight: 700;
        background: transparent;
        border: 0;
    }}

    QLabel#RecentTiffHint {{
        color: {theme.muted};
        font-size: 13px;
        background: transparent;
        border: 0;
    }}

    QToolButton#RecentTiffExpandButton {{
        color: {theme.text};
        background: {overlay_button};
        border: 1px solid {overlay_border};
        border-radius: 8px;
        padding: 0;
    }}

    QToolButton#RecentTiffExpandButton[nativeGlassActive="true"] {{
        background: transparent;
    }}

    QPushButton#RecentTiffButton {{
        text-align: left;
        padding: 10px 16px;
        background: {overlay_button};
        border: 1px solid {overlay_border};
        border-radius: 10px;
        color: {theme.text};
        font-weight: 600;
    }}

    QPushButton#RecentTiffButton[nativeGlassActive="true"] {{
        background: transparent;
        border-color: {overlay_border_active};
    }}

    QPushButton#RecentTiffButton:hover {{
        background: {overlay_button_hover};
        border-color: {theme.accent};
    }}

    QFrame#VoxelDisplayPanel {{
        background: {voxel_panel};
        border: 1px solid {overlay_border};
        border-radius: 12px;
    }}

    QFrame#VoxelDisplayPanel[nativeGlassActive="true"] {{
        background: transparent;
        border-color: {overlay_border_active};
    }}

    QFrame#DatasetDisplayPanel {{
        background: {dataset_panel};
        border: 1px solid {overlay_border};
        border-radius: 11px;
    }}

    QFrame#DatasetDisplayPanel[nativeGlassActive="true"] {{
        background: {dataset_panel_active};
        border-color: {overlay_border_active};
    }}

    QWidget#SequenceControls,
    QWidget#SequenceNavigation {{
        background: transparent;
        border: 0;
    }}

    QFrame#VoxelDisplayPanel QLabel,
    QFrame#VoxelDisplayPanel QCheckBox,
    QFrame#DatasetDisplayPanel QLabel {{
        color: {theme.text};
        background: transparent;
    }}

    QWidget#CompactDisplayControls {{
        background: transparent;
        border: 0;
    }}

    QLabel#CompactDisplayRowLabel {{
        color: {theme.text};
        font-size: 13px;
        font-weight: 600;
    }}

    QLabel#DisplayOpacityHint {{
        color: {theme.muted};
        font-size: 10px;
        font-style: italic;
    }}

    QPushButton#LiquidDisplayToggle,
    QPushButton#LiquidDisplayToggle:hover,
    QPushButton#LiquidDisplayToggle:checked,
    QToolButton#DisplayColorSwatchButton,
    QToolButton#DisplayColorSwatchButton:hover {{
        background: transparent;
        border: 0;
        padding: 0;
    }}

    QToolButton#DisplayColorSwatchButton::menu-indicator {{
        image: none;
    }}

    QFrame#VoxelDisplayPanel QLineEdit {{
        color: {theme.text};
        background: {theme.input_bg};
        border: 1px solid {theme.border_strong};
        border-radius: 6px;
        padding: 4px 7px;
    }}

    QFrame#VoxelDisplayPanel QPushButton,
    QFrame#DatasetDisplayPanel QPushButton {{
        color: {theme.text};
        background: {overlay_button};
        border: 1px solid {overlay_border};
        border-radius: 6px;
        padding: 3px 9px;
        font-weight: 500;
    }}

    QFrame#VoxelDisplayPanel QPushButton[nativeGlassActive="true"],
    QFrame#DatasetDisplayPanel QPushButton[nativeGlassActive="true"] {{
        background: {overlay_button_active};
        border-color: {overlay_border_active};
    }}

    QFrame#VoxelDisplayPanel QPushButton:hover,
    QFrame#DatasetDisplayPanel QPushButton:hover {{
        background: {overlay_button_hover};
        border-color: {theme.accent};
    }}

    QFrame#VoxelAdvancedSection {{
        background: {advanced_panel};
        border: 1px solid {overlay_border};
        border-radius: 8px;
    }}

    QFrame#VoxelAdvancedSection QFrame#SectionHeader,
    QFrame#VoxelAdvancedSection QWidget#SectionBody,
    QScrollArea#VoxelDisplayScroll,
    QScrollArea#VoxelDisplayScroll > QWidget > QWidget {{
        background: transparent;
        border: none;
    }}

    QScrollArea#AlgorithmWorkspaceScroll, QScrollArea#LineageSetupScroll,
    QScrollArea#AlgorithmWorkspaceScroll > QWidget, QScrollArea#LineageSetupScroll > QWidget,
    QWidget#MonitorWorkspaceContents, QScrollArea#LineageSetupScroll > QWidget > QWidget,
    QDialog#EmbeddedReplayPage, QTabWidget#MonitorSourceTabs::pane,
    QTabWidget#ReplayInspectorPanel::pane, QTabWidget#MonitorSourceTabs QWidget#qt_tabwidget_stackedwidget,
    QTabWidget#ReplayInspectorPanel QWidget#qt_tabwidget_stackedwidget,
    QTabWidget#MonitorSourceTabs QStackedWidget > QWidget,
    QTabWidget#ReplayInspectorPanel QStackedWidget > QWidget,
    QStackedWidget#MainPageStack QFrame#ViewerHost {{
        background: transparent;
        border: 0;
    }}

    QStackedWidget#MainPageStack {{
        background: transparent;
        border: 0;
    }}

    QPushButton {{
        background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                    stop: 0 {button_top}, stop: 1 {button_bottom});
        color: {theme.text};
        border: 1px solid {theme.border_strong};
        border-radius: 8px;
        padding: 6px 12px;
        min-height: 24px;
        font-weight: 600;
    }}

    QPushButton#CompactStateToggle {{
        color: rgba(255, 238, 238, 248);
        background: rgba(181, 48, 57, 218);
        border-color: rgba(255, 145, 151, 180);
        border-radius: 12px;
        padding: 2px 7px;
        font-weight: 600;
    }}

    QPushButton#CompactStateToggle:checked {{
        color: rgba(238, 255, 241, 250);
        background: rgba(34, 152, 79, 225);
        border-color: rgba(122, 240, 160, 190);
    }}

    QPushButton#CompactStateToggle:disabled {{
        color: {theme.faint};
        background: {theme.input_alt};
        border-color: {theme.border};
    }}

    QToolButton#AutoDetectConfigMenu {{
        background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                   stop: 0 #2f2f32, stop: 1 #1d1d21);
        border: 1px solid #5f5f66;
        border-radius: 8px;
        min-width: 32px;
        min-height: 34px;
        font-size: 18px;
        color: {theme.text};
    }}

    QToolButton#AutoDetectConfigMenu::menu-indicator {{
        image: none;
    }}

    QPushButton:hover {{
        background: {overlay_button_hover};
        border-color: {theme.accent};
    }}

    QPushButton:pressed {{
        background: {theme.accent_soft};
        border-color: {theme.accent};
    }}

    QPushButton:checked {{
        background: {theme.accent};
        color: #ffffff;
        border-color: {theme.accent};
    }}

    QPushButton:disabled {{
        color: {theme.faint};
        background: {theme.input_alt};
        border-color: {theme.border};
    }}

    /* Keep action meaning above Voxel panel and generic button rules. */
    QPushButton#AutoDetectButton,
    QFrame#VoxelDisplayPanel QPushButton#AutoDetectButton {{
        background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                   stop: 0 #7a3edb, stop: 1 #5828b6);
        border-color: #9e66e5;
        min-height: 34px;
        color: #f8f3ff;
    }}

    QPushButton#AutoDetectButton:hover,
    QFrame#VoxelDisplayPanel QPushButton#AutoDetectButton:hover {{
        background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                   stop: 0 #894af0, stop: 1 #6641d4);
        border-color: #b48cfa;
        color: #ffffff;
    }}

    QPushButton#AutoDetectButton:pressed,
    QFrame#VoxelDisplayPanel QPushButton#AutoDetectButton:pressed {{
        background: #4b1f9d;
        border-color: #c4a5ff;
        color: #ffffff;
    }}

    QPushButton#CleanAutoButton,
    QFrame#VoxelDisplayPanel QPushButton#CleanAutoButton {{
        background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                   stop: 0 #ffb347, stop: 1 #de8200);
        border-color: #ffcb80;
        color: #3b2600;
        min-height: 34px;
        font-weight: 700;
    }}

    QPushButton#CleanAutoButton:hover,
    QFrame#VoxelDisplayPanel QPushButton#CleanAutoButton:hover {{
        background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                                   stop: 0 #ffc96d, stop: 1 #e48f17);
        border-color: #ffe0a6;
        color: #2f1d00;
    }}

    QPushButton#CleanAutoButton:pressed,
    QFrame#VoxelDisplayPanel QPushButton#CleanAutoButton:pressed {{
        background: #c56d00;
        border-color: #ffcc80;
        color: #2f1d00;
    }}

    QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background: {control_input};
        color: {theme.text};
        border: 1px solid {theme.border};
        border-radius: 8px;
        padding: 5px 8px;
        min-height: 24px;
    }}

    QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus,
    QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border-color: {theme.accent};
        background: {control_input_focus};
    }}

    QPlainTextEdit {{
        background: {theme.log_bg};
        font-family: "SF Mono", Menlo, Consolas, monospace;
        font-size: 12px;
        line-height: 1.35em;
    }}

    QListWidget {{
        background: {theme.input_bg};
        border: 1px solid {theme.border};
        border-radius: 8px;
        padding: 4px;
        outline: 0;
    }}

    QListWidget::item {{
        min-height: 22px;
        padding: 3px 6px;
        border-radius: 6px;
    }}

    QListWidget::item:selected {{
        background: {theme.accent_soft};
        color: {theme.text};
        border: 1px solid {theme.accent};
    }}

    QComboBox::drop-down {{
        border: 0;
        width: 24px;
    }}

    QComboBox QAbstractItemView {{
        background: {theme.panel};
        color: {theme.text};
        border: 1px solid {theme.border};
        border-radius: 8px;
        padding: 4px;
        selection-background-color: {theme.accent_soft};
        selection-color: {theme.text};
    }}

    QCheckBox {{
        color: {theme.text};
        spacing: 8px;
    }}

    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border-radius: 5px;
        border: 1px solid {theme.border_strong};
        background: {theme.input_bg};
    }}

    QCheckBox::indicator:hover {{
        border-color: {theme.accent};
    }}

    QCheckBox::indicator:checked {{
        background: {theme.accent};
        border-color: {theme.accent};
    }}

    QSlider::groove:horizontal {{
        height: 5px;
        background: {theme.border};
        border-radius: 3px;
    }}

    QSlider::sub-page:horizontal {{
        background: {theme.accent};
        border-radius: 3px;
    }}

    QSlider::handle:horizontal {{
        background: #ffffff;
        border: 2px solid {theme.accent};
        width: 16px;
        height: 16px;
        margin: -6px 0;
        border-radius: 8px;
    }}

    QProgressBar {{
        background: {theme.input_bg};
        color: {theme.text};
        border: 1px solid {theme.border};
        border-radius: 8px;
        text-align: center;
        min-height: 18px;
    }}

    QProgressBar::chunk {{
        background: {theme.accent};
        border-radius: 7px;
    }}

    QScrollBar:vertical, QScrollBar:horizontal {{
        background: transparent;
        border: 0;
        margin: 2px;
    }}

    QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
        background: {theme.border_strong};
        border-radius: 5px;
        min-height: 28px;
        min-width: 28px;
    }}

    QFrame#ViewerHost {{
        background: {theme.canvas_bg};
        border: 0;
        border-radius: 0;
    }}

    QGroupBox#WorkspacePanel {{
        background: transparent;
        border: 0;
        border-radius: 0;
        margin-top: 0;
        padding: 0;
    }}

    QGroupBox#WorkspacePanel[workspaceFullscreen="true"] {{
        border: 0;
        border-radius: 0;
        margin-top: 0;
        padding: 0;
    }}

    QToolButton#WorkspaceCameraButton,
    QToolButton#WorkspaceOverlayButton,
    QToolButton#WorkspaceNapariToolsButton,
    QToolButton#WorkspaceFullscreenButton,
    QToolButton#WorkspaceNewViewerButton,
    QToolButton#VoxelDisplayToggleButton,
    QToolButton#DatasetDisplayToggleButton,
    QToolButton#DimensionModeButton,
    QToolButton#SequenceOverlayToggle {{
        background: {theme.panel};
        color: {theme.text};
        border: 1px solid {theme.border_strong};
        border-radius: 7px;
        padding: 0;
    }}

    QToolButton[nativeGlassControl="true"][nativeGlassActive="true"] {{
        background: {native_control_bg};
        color: {theme.text};
        border: 1px solid {native_control_border};
        border-radius: 7px;
    }}

    QToolButton[nativeGlassControl="true"][nativeGlassActive="true"]:hover {{
        background: {native_control_hover};
        border-color: {native_control_hover_border};
    }}

    QToolButton#WorkspaceCameraButton:checked {{
        background: {theme.button_hover};
        border-color: {theme.accent};
    }}

    QToolButton#WorkspaceNapariToolsButton:checked {{
        background: {theme.button_hover};
        border-color: {theme.accent};
    }}

    QToolButton#VoxelDisplayToggleButton:checked {{
        background: {theme.button_hover};
        border-color: {theme.accent};
    }}

    QToolButton#WorkspaceCameraButton:hover,
    QToolButton#WorkspaceNapariToolsButton:hover,
    QToolButton#WorkspaceFullscreenButton:hover,
    QToolButton#VoxelDisplayToggleButton:hover {{
        background: {theme.button_hover};
        border-color: {theme.accent};
    }}

    QLabel#WorkspaceStatus {{
        background: {theme.log_bg};
        border: 1px solid {theme.border_strong};
        border-radius: 10px;
        color: {theme.muted};
        font-size: 14px;
        font-weight: 600;
        padding: 18px;
    }}

    QLabel#AutoDetectDialogTitle {{
        font-size: 16px;
        font-weight: 700;
        color: {theme.text};
    }}

    QPlainTextEdit#AutoDetectBusyLog {{
        background: {theme.log_bg};
        border: 1px solid {theme.border_strong};
        border-radius: 10px;
        color: {theme.text};
        font-size: 12px;
        min-height: 220px;
    }}

    QToolTip {{
        background: {theme.panel};
        color: {theme.text};
        border: 1px solid {theme.border};
        border-radius: 6px;
        padding: 6px;
    }}
    """ + popup_stylesheet(theme)


def popup_stylesheet(theme: Theme) -> str:
    """Opaque fallback; only a verified native material reveals the backdrop."""
    native_wash = "rgba(14, 20, 32, 28)" if theme.name == "dark" else "rgba(250, 252, 255, 45)"
    native_border = "rgba(244, 249, 255, 104)" if theme.name == "dark" else "rgba(255, 255, 255, 196)"
    return f"""
    QDialog, QMessageBox, QProgressDialog, QInputDialog {{
        background-color: {theme.panel}; color: {theme.text};
    }}
    QDialog QLabel, QDialog QCheckBox, QDialog QRadioButton {{ color: {theme.text}; }}
    QDialog QScrollArea, QDialog QScrollArea > QWidget > QWidget {{
        background-color: {theme.panel}; color: {theme.text};
    }}
    QDialog QTextEdit, QDialog QPlainTextEdit, QDialog QListWidget,
    QDialog QLineEdit, QDialog QComboBox {{
        background-color: {theme.input_bg}; color: {theme.text};
        selection-background-color: {theme.accent}; selection-color: #ffffff;
    }}
    QMenu, QMenu[appLiquidGlass="true"],
    QMenu[appLiquidGlass="true"][nativeGlassActive="true"],
    QComboBoxPrivateContainer, QComboBox QAbstractItemView {{
        background-color: {theme.panel}; color: {theme.text};
        border: 1px solid {theme.border_strong};
    }}
    QDialog[appLiquidGlass="true"][nativeGlassActive="true"],
    QMenu[appLiquidGlass="true"][nativeGlassActive="true"],
    QComboBoxPrivateContainer[appLiquidGlass="true"][nativeGlassActive="true"],
    QLabel[appLiquidGlass="true"][nativeGlassActive="true"] {{
        background-color: {native_wash}; color: {theme.text};
        border: 1px solid {native_border}; border-radius: 12px;
    }}
    QDialog[nativeGlassActive="true"] QScrollArea,
    QDialog[nativeGlassActive="true"] QScrollArea > QWidget > QWidget,
    QComboBoxPrivateContainer[nativeGlassActive="true"] QAbstractItemView,
    QComboBoxPrivateContainer[nativeGlassActive="true"] QAbstractItemView > QWidget {{
        background-color: transparent; color: {theme.text}; border: 0;
    }}
    QLabel[themeTextRole="warning"] {{ color: {theme.danger}; }}
    """


def busy_surface_stylesheet(theme: Theme, fancy: bool) -> str:
    active_bg = ("#7133ae" if theme.name == "dark" else "#e9dcf8") if fancy else theme.accent
    active_text = ("#ffffff" if theme.name == "dark" else "#38204e") if fancy else "#ffffff"
    native_panel = "rgba(20, 28, 44, 38)" if theme.name == "dark" else "rgba(250, 252, 255, 65)"
    return f"""
    QFrame#AutoDetectGlassPanel {{ background: {theme.panel}; color: {theme.text};
        border: 1px solid {theme.border_strong}; border-radius: {12 if fancy else 6}px; }}
    QDialog[nativeGlassActive="true"] QFrame#AutoDetectGlassPanel {{
        background: {native_panel}; border-color: rgba(210, 228, 255, 95); }}
    QLabel {{ background: transparent; color: {theme.text}; border: 0; }}
    QLabel#AutoDetectDialogTitle {{ font-size: {20 if fancy else 18}px; font-weight: 700; }}
    QLabel#AutoStageChip {{ background: {theme.panel_alt}; color: {theme.muted};
        padding: 5px 8px; border: 1px solid {theme.border}; border-radius: 5px; font-weight: 600; }}
    QLabel#AutoStageChip[active="true"] {{ background: {active_bg}; color: {active_text}; }}
    QPlainTextEdit#AutoDetectBusyLog, QPlainTextEdit#AutoDetectMLDetails {{
        background: {theme.log_bg}; color: {theme.text}; border: 1px solid {theme.border_strong};
        border-radius: 6px; selection-background-color: {theme.accent}; selection-color: #ffffff; }}
    QPushButton#CancelAutoDetection {{ background: {"#8f2945" if fancy else theme.button};
        color: {"#ffffff" if fancy else theme.text}; border: 1px solid {theme.border_strong};
        border-radius: 6px; padding: 8px 18px; font-weight: 700; }}
    QPushButton#CancelAutoDetection:disabled {{ color: {theme.faint}; }}
    """


def minimal_stylesheet(theme: Theme) -> str:
    """Opaque, quiet surfaces; color reserved for selection and real status."""
    icons = (RESOURCE_ROOT / "ui").as_posix()
    return f"""
    QWidget {{ color: {theme.text}; font-size: 13px; }}
    QMainWindow, QDialog, QMenu, QToolBar, QDockWidget,
    QWidget#SharedWorkspaceSurface, QFrame#SharedBackdropWash {{ background: {theme.window}; }}
    QToolBar#AppearanceBar {{ background: {theme.panel}; border: 1px solid {theme.border};
        border-radius: 12px; padding: 4px 8px; }}
    QLabel {{ background: transparent; border: 0; }}
    QLabel#AppTitle {{ font-size: 16px; font-weight: 600; }}
    QLabel#HomeTitle, QLabel#DatasetGalleryTitle {{ font-size: 24px; font-weight: 600; }}
    QLabel#MutedLabel, QLabel#DatasetGallerySetupHint, QLabel#CreateDatasetHint {{ color: {theme.muted}; }}
    QFrame#HomeCard, QFrame#CreateDatasetCard, QFrame#StorageManagerCard,
    QWidget[pageGlassSurface="true"], QWidget[qtCanvasOverlay="true"] {{
        background: {theme.panel}; border: 1px solid {theme.border}; border-radius: 5px;
    }}
    QWidget#SequenceControls, QWidget#SequenceNavigation {{
        background: transparent; border: 0;
    }}
    QFrame#DatasetCard {{ background: transparent; border: 0; }}
    QFrame#DatasetPreviewHost, QLabel#DatasetPreview {{ background: #05070b; border: 0; color: #d5d8de; }}
    QFrame#DatasetGlassTitle {{ background: {theme.panel}; border: 1px solid {theme.border}; border-radius: 4px; }}
    QLabel#DatasetCardTitle {{ color: {theme.text}; font-weight: 600; font-size: 15px; }}
    QLabel#DatasetSequenceBadge {{ background: {theme.panel_alt}; color: {theme.text}; padding: 5px; }}
    QLabel#CreateDatasetTitle {{ font-size: 17px; font-weight: 600; }}
    QLabel#CreateDatasetPlus {{ font-size: 28px; }}
    QPushButton, QToolButton {{ background: {theme.button}; border: 1px solid {theme.border_strong};
        border-radius: 4px; padding: 6px 10px; color: {theme.text}; }}
    QPushButton:hover, QToolButton:hover {{ background: {theme.button_hover}; }}
    QToolButton {{ padding: 2px; }}
    QPushButton:pressed, QToolButton:pressed {{ background: {theme.panel_alt}; }}
    QPushButton:checked, QToolButton:checked {{ background: {theme.accent}; color: #ffffff; }}
    QPushButton:focus, QToolButton:focus, QComboBox:focus, QLineEdit:focus {{ border: 1px solid {theme.accent}; }}
    QPushButton:disabled, QToolButton:disabled {{ color: {theme.faint}; border-color: {theme.border}; }}
    QPushButton#NavButton {{ border: 0; padding: 4px 9px; }}
    QPushButton#NavButton:checked {{ border-bottom: 2px solid {theme.accent}; background: {theme.panel_alt}; color: {theme.text}; }}
    QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{ background: {theme.input_bg}; color: {theme.text};
        border: 1px solid {theme.border_strong}; border-radius: 4px; padding: 5px 7px; }}
    QComboBox QAbstractItemView, QMenu {{ background: {theme.panel}; color: {theme.text};
        border: 1px solid {theme.border}; selection-background-color: {theme.accent}; }}
    QMenu::item {{ padding: 5px 20px; }}
    QMenu::item:selected {{ background: {theme.accent}; color: #ffffff; }}
    QMenu::separator {{ height: 1px; background: {theme.border}; margin: 4px; }}
    QTextEdit, QPlainTextEdit, QListView, QTreeView, QTableView {{ background: {theme.input_bg};
        color: {theme.text}; border: 1px solid {theme.border}; selection-background-color: {theme.accent}; }}
    QHeaderView::section {{ background: {theme.panel_alt}; color: {theme.text}; border: 0; padding: 5px; }}
    QGroupBox {{ background: {theme.panel}; border: 1px solid {theme.border}; border-radius: 4px;
        margin-top: 14px; padding-top: 8px; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}
    QCheckBox {{ spacing: 7px; }}
    QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {theme.border_strong};
        border-radius: 3px; background: {theme.input_bg}; }}
    QCheckBox::indicator:checked {{ background: {theme.accent}; border-color: {theme.accent}; image: url("{icons}/check.svg"); }}
    QCheckBox::indicator:indeterminate {{ background: {theme.accent}; border-color: {theme.accent}; image: url("{icons}/dash.svg"); }}
    QCheckBox::indicator:disabled {{ border-color: {theme.border}; }}
    QTabWidget::pane {{ border: 1px solid {theme.border}; }}
    QTabBar::tab {{ background: {theme.panel}; padding: 7px 12px; }}
    QTabBar::tab:selected {{ background: {theme.panel_alt}; border-bottom: 2px solid {theme.accent}; }}
    QProgressBar {{ background: {theme.panel_alt}; border: 1px solid {theme.border};
        border-radius: 3px; text-align: center; color: {theme.text}; }}
    QProgressBar::chunk {{ background: {theme.accent}; border-radius: 2px; }}
    QSlider::groove:horizontal {{ background: {theme.border}; height: 4px; }}
    QSlider::handle:horizontal {{ background: {theme.text}; width: 12px; margin: -5px 0; border-radius: 3px; }}
    QScrollArea {{ background: transparent; border: 0; }}
    QScrollBar:vertical {{ background: {theme.window}; width: 10px; }}
    QScrollBar:horizontal {{ background: {theme.window}; height: 10px; }}
    QScrollBar::handle {{ background: {theme.border_strong}; border-radius: 4px; min-height: 22px; min-width: 22px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
    QToolTip {{ background: {theme.panel}; color: {theme.text}; border: 1px solid {theme.border_strong}; padding: 5px; }}
    """


def apply_theme(app: QtWidgets.QApplication, theme_name: str) -> None:
    theme = DARK_THEME if theme_name.lower() == "dark" else LIGHT_THEME
    # Native Cocoa material reads this resolved value too. Setting it here keeps
    # main app, standalone workspaces, tests and manual overrides in one state.
    app.setProperty("cellGenesisTheme", theme.name)
    app.setStyle("Fusion")
    app.setPalette(_palette(theme))
    app.setStyleSheet(stylesheet(theme))
    theme_notifier().changed.emit(theme.name)
