"""Interactive dark-mode Qt GUI for RF Graffiti.

Features:
- Ultra-fast 30+ FPS native spectrum + waterfall renderer (QImage + LUT)
- Live text box (Enter = instant TX, Shift+Enter = newline)
- Native drag-and-drop photo support anywhere on the window + Ctrl+V paste + file picker
- Live spectrogram preview of the prepared text/photo payload
- Automatic SDR discovery, hardware attribute inspector, and 1-click auto-calibration
- Non-blocking background SDR worker thread so UI never freezes during TX updates or scans
"""
from __future__ import annotations

import collections
import io
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .dsp import (
    auto_duration,
    check_snr,
    compute_spectrum_db,
    get_colormap_lut,
    load_image,
    prepare,
    synthesize,
    text_to_image,
)
from .sdr import (
    BaseSource,
    CalibrationResult,
    SDRInfo,
    SimSource,
    discover_sdrs,
    open_source,
    sim_sdr_info,
)

# ---------------------------------------------------------------- Qt compatibility
QT_LIB = None
try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt

    QT_LIB = "PySide6"
    Signal = QtCore.Signal
except ImportError:
    try:
        from PyQt6 import QtCore, QtGui, QtWidgets
        from PyQt6.QtCore import Qt

        QT_LIB = "PyQt6"
        Signal = QtCore.pyqtSignal
    except ImportError:
        from PyQt5 import QtCore, QtGui, QtWidgets
        from PyQt5.QtCore import Qt

        QT_LIB = "PyQt5"
        Signal = QtCore.pyqtSignal


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def _qimage_to_pil(qimg: QtGui.QImage) -> Image.Image:
    """Convert a QImage (from clipboard or browser drag-drop) into a PIL Image."""
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly if hasattr(QtCore.QIODevice, "OpenModeFlag") else QtCore.QIODevice.WriteOnly)
    qimg.save(buf, "PNG")
    data = bytes(buf.data())
    buf.close()
    return Image.open(io.BytesIO(data))


def _array_to_qpixmap(pix: np.ndarray, lut: np.ndarray, max_w: int = 280, max_h: int = 120) -> QtGui.QPixmap:
    """Render a prepared (rows, cols) spectrogram preview array using the active colormap LUT."""
    if pix.size == 0:
        return QtGui.QPixmap()
    idx = np.clip(np.round(pix * 255.0), 0, 255).astype(np.uint8)
    rgb = np.ascontiguousarray(lut[idx])
    h, w, _ = rgb.shape
    fmt = (
        QtGui.QImage.Format.Format_RGB888
        if hasattr(QtGui.QImage, "Format")
        else QtGui.QImage.Format_RGB888
    )
    qimg = QtGui.QImage(rgb.data, w, h, 3 * w, fmt).copy()
    aspect = (
        Qt.AspectRatioMode.KeepAspectRatio
        if hasattr(Qt, "AspectRatioMode")
        else Qt.KeepAspectRatio
    )
    smooth = (
        Qt.TransformationMode.SmoothTransformation
        if hasattr(Qt, "TransformationMode")
        else Qt.SmoothTransformation
    )
    return QtGui.QPixmap.fromImage(qimg).scaled(max_w, max_h, aspect, smooth)


# ---------------------------------------------------------------- Dark stylesheet
DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0d1016;
    color: #e6ecf5;
    font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
    font-size: 12px;
}
QFrame#Card {
    background-color: #151a24;
    border: 1px solid #242d3d;
    border-radius: 10px;
}
QLabel#SectionTitle {
    color: #8ea4c8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.8px;
}
QLabel#StatusBadge {
    padding: 4px 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 11px;
}
QPlainTextEdit, QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {
    background-color: #0e131b;
    color: #f3f7ff;
    border: 1px solid #2b364a;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #ff8c1a;
    selection-color: #0b0d12;
}
QPlainTextEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {
    border: 1px solid #ff9d2e;
}
QPushButton {
    background-color: #1f2736;
    color: #e6ecf5;
    border: 1px solid #303c52;
    border-radius: 6px;
    padding: 6px 11px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #293448;
    border-color: #465775;
}
QPushButton:pressed {
    background-color: #161c28;
}
QPushButton#PrimaryBtn {
    background-color: #ff8c1a;
    color: #0d1016;
    border: none;
    font-weight: 700;
    padding: 8px 14px;
}
QPushButton#PrimaryBtn:hover {
    background-color: #ffa23d;
}
QPushButton#PrimaryBtn:pressed {
    background-color: #e0760c;
}
QPushButton#DangerBtn {
    background-color: #3a1d22;
    color: #ff808b;
    border: 1px solid #6b2b34;
}
QPushButton#DangerBtn:hover {
    background-color: #4d252b;
}
QPushButton#ActiveTxBtn {
    background-color: #173a2b;
    color: #5ef2a8;
    border: 1px solid #266b4c;
}
QCheckBox {
    spacing: 6px;
    color: #d6e0f0;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #273142;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 6px;
    background: #ff9d2e;
}
QScrollArea {
    border: none;
    background: transparent;
}
QScrollBar:vertical {
    background: #0d1016;
    width: 8px;
    margin: 2px 0;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #2b364a;
    min-height: 24px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #445573;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QStatusBar {
    background-color: #111620;
    color: #9fb0cc;
    border-top: 1px solid #202838;
}
"""


# ---------------------------------------------------------------- Custom Widgets
class LiveTextEdit(QtWidgets.QPlainTextEdit):
    """Text box where Enter submits live and Shift+Enter inserts a newline."""

    submitted = Signal(str)
    fileDropped = Signal(str)
    imagePasted = Signal(object)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if _mime_has_image(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        path, pil_img = _extract_mime_image(event.mimeData())
        if path:
            self.fileDropped.emit(path)
            event.acceptProposedAction()
            return
        if pil_img is not None:
            self.imagePasted.emit(pil_img)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        key = event.key()
        mods = event.modifiers()
        key_ret = Qt.Key.Key_Return if hasattr(Qt, "Key") else Qt.Key_Return
        key_ent = Qt.Key.Key_Enter if hasattr(Qt, "Key") else Qt.Key_Enter
        shift_mod = Qt.KeyboardModifier.ShiftModifier if hasattr(Qt, "KeyboardModifier") else Qt.ShiftModifier
        ctrl_mod = Qt.KeyboardModifier.ControlModifier if hasattr(Qt, "KeyboardModifier") else Qt.ControlModifier
        key_v = Qt.Key.Key_V if hasattr(Qt, "Key") else Qt.Key_V

        if key == key_v and (mods & ctrl_mod):
            cb = QtWidgets.QApplication.clipboard()
            md = cb.mimeData()
            if md is not None and md.hasImage() and not md.hasText():
                qimg = cb.image()
                if not qimg.isNull():
                    self.imagePasted.emit(_qimage_to_pil(qimg))
                    return

        if key in (key_ret, key_ent):
            if mods & shift_mod:
                super().keyPressEvent(event)
                return
            self.submitted.emit(self.toPlainText())
            return

        super().keyPressEvent(event)


class PhotoDropZone(QtWidgets.QFrame):
    """Clickable + drag-and-drop photo zone with live spectrogram preview."""

    fileDropped = Signal(str)
    imageDropped = Signal(object)
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if hasattr(Qt, "CursorShape")
            else Qt.PointingHandCursor
        )
        self.setMinimumHeight(112)
        self._dragging = False
        self._update_style(False)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(4)

        self.preview_lbl = QtWidgets.QLabel("Drag & drop any photo here\nor click to browse  (Ctrl+V pastes)")
        align_center = Qt.AlignmentFlag.AlignCenter if hasattr(Qt, "AlignmentFlag") else Qt.AlignCenter
        self.preview_lbl.setAlignment(align_center)
        self.preview_lbl.setStyleSheet("color: #93a6c6; font-size: 11px; border: none; background: transparent;")
        self.preview_lbl.setWordWrap(True)
        lay.addWidget(self.preview_lbl, 1)

        self.meta_lbl = QtWidgets.QLabel("")
        self.meta_lbl.setAlignment(align_center)
        self.meta_lbl.setWordWrap(True)
        self.meta_lbl.setStyleSheet("color: #6d7f9e; font-size: 10px; border: none; background: transparent;")
        lay.addWidget(self.meta_lbl)

    def _update_style(self, active: bool) -> None:
        if active:
            self.setStyleSheet(
                "PhotoDropZone { background-color: #241e16; border: 2px dashed #ff9d2e; border-radius: 8px; }"
            )
        else:
            self.setStyleSheet(
                "PhotoDropZone { background-color: #10151e; border: 1.5px dashed #33425c; border-radius: 8px; }"
                "PhotoDropZone:hover { border-color: #ff9d2e; background-color: #141b27; }"
            )

    def set_preview(self, pixmap: QtGui.QPixmap, caption: str) -> None:
        if not pixmap.isNull():
            self.preview_lbl.setPixmap(pixmap)
        self.meta_lbl.setText(caption)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        self.clicked.emit()
        super().mousePressEvent(event)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if _mime_has_image(event.mimeData()):
            self._update_style(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:
        self._update_style(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        self._update_style(False)
        path, pil_img = _extract_mime_image(event.mimeData())
        if path:
            self.fileDropped.emit(path)
            event.acceptProposedAction()
        elif pil_img is not None:
            self.imageDropped.emit(pil_img)
            event.acceptProposedAction()
        else:
            event.ignore()


def _mime_has_image(md: Optional[QtCore.QMimeData]) -> bool:
    if md is None:
        return False
    if md.hasImage():
        return True
    if md.hasUrls():
        for url in md.urls():
            if url.isLocalFile():
                ext = Path(url.toLocalFile()).suffix.lower()
                if ext in IMAGE_EXTENSIONS:
                    return True
    return False


def _extract_mime_image(md: Optional[QtCore.QMimeData]) -> tuple[Optional[str], Optional[Image.Image]]:
    if md is None:
        return None, None
    if md.hasUrls():
        for url in md.urls():
            if url.isLocalFile():
                p = url.toLocalFile()
                if Path(p).suffix.lower() in IMAGE_EXTENSIONS:
                    return p, None
    if md.hasImage():
        img_data = md.imageData()
        if isinstance(img_data, QtGui.QImage) and not img_data.isNull():
            return None, _qimage_to_pil(img_data)
    return None, None


class SpectrumWaterfallWidget(QtWidgets.QWidget):
    """High-speed native Qt live spectrum + waterfall display with axes & hover readout."""

    def __init__(self, nfft: int = 256, history: int = 240, fs: float = 1e6, fc: float = 1e9, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 480)
        self.setMouseTracking(True)

        self.nfft = int(nfft)
        self.history = int(history)
        self.fs = float(fs)
        self.fc = float(fc)
        self.rows_per_s = 30.0
        self.title = "RF Graffiti"
        self.subtitle = ""
        self.dc_notch = True
        self.dc_gap = 2
        self.drop_highlight = False

        self.data = np.full((self.history, self.nfft), np.nan, dtype=np.float32)
        self.peak_hold = np.full(self.nfft, np.nan, dtype=np.float32)
        self.lut = get_colormap_lut("inferno")
        self._wf_rgb: Optional[np.ndarray] = None
        self._wf_qimg: Optional[QtGui.QImage] = None
        self._lo_db = -80.0
        self._hi_db = -20.0
        self._hover_pos: Optional[QtCore.QPoint] = None

        # Cached plot geometry
        self._sp_rect = QtCore.QRectF()
        self._wf_rect = QtCore.QRectF()

    def set_colormap(self, name: str) -> None:
        self.lut = get_colormap_lut(name)
        self._rebuild_image()
        self.update()

    def set_rf_params(self, fc: float, fs: float, title: Optional[str] = None, subtitle: Optional[str] = None) -> None:
        self.fc = float(fc)
        self.fs = float(fs)
        if title is not None:
            self.title = title
        if subtitle is not None:
            self.subtitle = subtitle
        self.update()

    def set_rows_per_s(self, rps: float) -> None:
        if rps > 0.5:
            self.rows_per_s = float(rps)

    def clear(self) -> None:
        self.data[:] = np.nan
        self.peak_hold[:] = np.nan
        self._wf_qimg = None
        self.update()

    def push_row(self, row_db: np.ndarray) -> None:
        if len(row_db) != self.nfft:
            return
        self.data = np.roll(self.data, 1, axis=0)
        self.data[0] = row_db
        with np.errstate(invalid="ignore"):
            if np.all(np.isnan(self.peak_hold)):
                self.peak_hold = row_db.copy()
            else:
                # Slowly decaying peak hold
                self.peak_hold = np.maximum(row_db, self.peak_hold - 0.35)

    def refresh_display(self) -> None:
        self._rebuild_image()
        self.update()

    def waterfall_aspect(self) -> float:
        """Current width/height aspect ratio of the waterfall plot area."""
        if self._wf_rect.height() > 10 and self._wf_rect.width() > 10:
            return float(self._wf_rect.width() / self._wf_rect.height())
        w = max(100, self.width() - 80)
        h = max(100, int((self.height() - 100) * 0.74))
        return float(w / h)

    def _masked_data_for_display(self) -> np.ndarray:
        arr = self.data
        if self.dc_notch and self.nfft >= 16:
            c = self.nfft // 2
            g = max(1, min(4, self.dc_gap))
            if c - g - 1 >= 0 and c + g + 1 < self.nfft:
                arr = arr.copy()
                # Smoothly bridge the LO leakage DC spike from neighboring bins
                left = arr[:, c - g - 1 : c - g]
                right = arr[:, c + g + 1 : c + g + 2]
                fill = 0.5 * (left + right)
                arr[:, c - g : c + g + 1] = fill
        return arr

    def _rebuild_image(self) -> None:
        disp = self._masked_data_for_display()
        finite = np.isfinite(disp)
        if not np.any(finite):
            self._wf_qimg = None
            return

        vals = disp[finite]
        lo, hi = np.percentile(vals, [25.0, 99.6])
        if hi - lo < 6.0:
            hi = lo + 6.0
        # Fast upward tracking, smooth downward decay so bright new signals never clip
        if self._wf_qimg is None:
            self._lo_db, self._hi_db = float(lo), float(hi)
        else:
            a_lo = 0.25
            a_hi = 0.65 if float(hi) > self._hi_db else 0.18
            self._lo_db = (1.0 - a_lo) * self._lo_db + a_lo * float(lo)
            self._hi_db = (1.0 - a_hi) * self._hi_db + a_hi * float(hi)

        span = max(6.0, self._hi_db - self._lo_db)
        norm = (disp - self._lo_db) / span
        norm = np.where(finite, np.clip(norm, 0.0, 1.0), 0.0)
        idx = np.round(norm * 255.0).astype(np.uint8)
        rgb = np.ascontiguousarray(self.lut[idx])
        self._wf_rgb = rgb
        h, w, _ = rgb.shape
        fmt = (
            QtGui.QImage.Format.Format_RGB888
            if hasattr(QtGui.QImage, "Format")
            else QtGui.QImage.Format_RGB888
        )
        self._wf_qimg = QtGui.QImage(rgb.data, w, h, 3 * w, fmt)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        self._hover_pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
        self.update()

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._hover_pos = None
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        aa = QtGui.QPainter.RenderHint.Antialiasing if hasattr(QtGui.QPainter, "RenderHint") else QtGui.QPainter.Antialiasing
        smooth = QtGui.QPainter.RenderHint.SmoothPixmapTransform if hasattr(QtGui.QPainter, "RenderHint") else QtGui.QPainter.SmoothPixmapTransform
        p.setRenderHint(aa, True)
        p.setRenderHint(smooth, True)

        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, QtGui.QColor("#0a0d13"))

        left_m = 62.0
        right_m = 18.0
        top_m = 46.0
        bottom_m = 38.0
        gap_m = 12.0

        plot_w = max(80.0, W - left_m - right_m)
        avail_h = max(120.0, H - top_m - bottom_m - gap_m)
        sp_h = max(65.0, avail_h * 0.21)
        wf_h = max(80.0, avail_h - sp_h)

        sp_rect = QtCore.QRectF(left_m, top_m, plot_w, sp_h)
        wf_rect = QtCore.QRectF(left_m, top_m + sp_h + gap_m, plot_w, wf_h)
        self._sp_rect = sp_rect
        self._wf_rect = wf_rect

        # Header title & subtitle
        title_font = QtGui.QFont("Segoe UI", 11, QtGui.QFont.Weight.Bold if hasattr(QtGui.QFont, "Weight") else QtGui.QFont.Bold)
        sub_font = QtGui.QFont("Segoe UI", 9)
        p.setFont(title_font)
        p.setPen(QtGui.QColor("#f0f5ff"))
        p.drawText(QtCore.QRectF(left_m, 6, plot_w, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter if hasattr(Qt, "AlignmentFlag") else (Qt.AlignLeft | Qt.AlignVCenter), self.title)
        p.setFont(sub_font)
        p.setPen(QtGui.QColor("#8ea4c8"))
        p.drawText(QtCore.QRectF(left_m, 24, plot_w, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter if hasattr(Qt, "AlignmentFlag") else (Qt.AlignLeft | Qt.AlignVCenter), self.subtitle)

        # Panel backgrounds
        p.fillRect(sp_rect, QtGui.QColor("#10151f"))
        p.fillRect(wf_rect, QtGui.QColor("#06080c"))

        # Spectrum grid & Y axis (dB)
        disp = self._masked_data_for_display()
        recent = disp[:3]
        sp = None
        sp_max = self._hi_db
        if np.any(np.isfinite(recent)):
            with np.errstate(invalid="ignore"):
                sp = np.nanmean(recent, axis=0)
            if np.any(np.isfinite(sp)):
                sp_max = float(np.nanmax(sp))

        y_lo = self._lo_db - 6.0
        y_hi = max(self._hi_db + 8.0, sp_max + 5.0)
        y_span = max(12.0, y_hi - y_lo)

        axis_font = QtGui.QFont("Consolas", 8)
        p.setFont(axis_font)
        grid_pen = QtGui.QPen(QtGui.QColor(255, 255, 255, 28), 1)
        text_pen = QtGui.QPen(QtGui.QColor("#92a4c2"))

        for frac in (0.0, 0.5, 1.0):
            yy = sp_rect.bottom() - frac * sp_rect.height()
            val_db = y_lo + frac * y_span
            p.setPen(grid_pen)
            p.drawLine(QtCore.QPointF(sp_rect.left(), yy), QtCore.QPointF(sp_rect.right(), yy))
            p.setPen(text_pen)
            p.drawText(
                QtCore.QRectF(4, yy - 8, left_m - 10, 16),
                (Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if hasattr(Qt, "AlignmentFlag")
                else (Qt.AlignRight | Qt.AlignVCenter),
                f"{val_db:.0f}",
            )

        # Draw spectrum trace (average of newest 3 rows)
        if sp is not None and np.any(np.isfinite(sp)):
            xs = sp_rect.left() + np.linspace(0.0, sp_rect.width(), self.nfft)
            ys = sp_rect.bottom() - np.clip((sp - y_lo) / y_span, 0.0, 1.0) * sp_rect.height()

            # Peak hold trace (subtle)
            if np.any(np.isfinite(self.peak_hold)):
                pk_disp = self.peak_hold.copy()
                if self.dc_notch and self.nfft >= 16:
                    c = self.nfft // 2
                    g = max(1, min(4, self.dc_gap))
                    if c - g - 1 >= 0 and c + g + 1 < self.nfft:
                        pk_disp[c - g : c + g + 1] = 0.5 * (pk_disp[c - g - 1] + pk_disp[c + g + 1])
                ys_pk = sp_rect.bottom() - np.clip((pk_disp - y_lo) / y_span, 0.0, 1.0) * sp_rect.height()
                pk_path = QtGui.QPainterPath()
                started = False
                for i in range(self.nfft):
                    if np.isfinite(ys_pk[i]):
                        pt = QtCore.QPointF(float(xs[i]), float(ys_pk[i]))
                        if not started:
                            pk_path.moveTo(pt)
                            started = True
                        else:
                            pk_path.lineTo(pt)
                p.setPen(QtGui.QPen(QtGui.QColor(255, 176, 0, 70), 1.0))
                p.drawPath(pk_path)

            # Live amber spectrum line + soft fill
            path = QtGui.QPainterPath()
            fill_path = QtGui.QPainterPath()
            started = False
            first_x = float(xs[0])
            last_x = float(xs[-1])
            for i in range(self.nfft):
                if np.isfinite(ys[i]):
                    pt = QtCore.QPointF(float(xs[i]), float(ys[i]))
                    if not started:
                        path.moveTo(pt)
                        fill_path.moveTo(QtCore.QPointF(pt.x(), sp_rect.bottom()))
                        fill_path.lineTo(pt)
                        first_x = pt.x()
                        started = True
                    else:
                        path.lineTo(pt)
                        fill_path.lineTo(pt)
                        last_x = pt.x()
            if started:
                fill_path.lineTo(QtCore.QPointF(last_x, sp_rect.bottom()))
                fill_path.closeSubpath()
                grad = QtGui.QLinearGradient(0, sp_rect.top(), 0, sp_rect.bottom())
                grad.setColorAt(0.0, QtGui.QColor(255, 165, 30, 85))
                grad.setColorAt(1.0, QtGui.QColor(255, 165, 30, 6))
                p.fillPath(fill_path, grad)
                p.setPen(QtGui.QPen(QtGui.QColor("#ffb020"), 1.5))
                p.drawPath(path)

        # Draw waterfall QImage
        if self._wf_qimg is not None:
            p.drawImage(wf_rect, self._wf_qimg)

        # Vertical frequency ticks & grid lines
        n_ticks = 5
        f_start = (self.fc - self.fs / 2.0) / 1e6
        f_end = (self.fc + self.fs / 2.0) / 1e6
        for i in range(n_ticks):
            frac = i / float(n_ticks - 1)
            xx = wf_rect.left() + frac * wf_rect.width()
            fmhz = f_start + frac * (f_end - f_start)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 32), 1))
            p.drawLine(QtCore.QPointF(xx, sp_rect.top()), QtCore.QPointF(xx, sp_rect.bottom()))
            p.drawLine(QtCore.QPointF(xx, wf_rect.top()), QtCore.QPointF(xx, wf_rect.bottom()))
            p.setPen(text_pen)
            lbl = f"{fmhz:.3f}" if self.fs < 2e6 else f"{fmhz:.2f}"
            p.drawText(
                QtCore.QRectF(xx - 36, wf_rect.bottom() + 4, 72, 16),
                (Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
                if hasattr(Qt, "AlignmentFlag")
                else (Qt.AlignHCenter | Qt.AlignTop),
                lbl,
            )

        # X-axis label
        p.setFont(QtGui.QFont("Segoe UI", 8))
        p.setPen(QtGui.QColor("#8295b5"))
        p.drawText(
            QtCore.QRectF(wf_rect.left(), wf_rect.bottom() + 18, wf_rect.width(), 16),
            Qt.AlignmentFlag.AlignCenter if hasattr(Qt, "AlignmentFlag") else Qt.AlignCenter,
            "Frequency (MHz)",
        )

        # Time Y-axis ticks on waterfall
        p.setFont(axis_font)
        total_s = self.history / max(1.0, self.rows_per_s)
        for i in range(5):
            frac = i / 4.0
            yy = wf_rect.top() + frac * wf_rect.height()
            t_s = frac * total_s
            p.setPen(text_pen)
            p.drawText(
                QtCore.QRectF(4, yy - 8, left_m - 10, 16),
                (Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if hasattr(Qt, "AlignmentFlag")
                else (Qt.AlignRight | Qt.AlignVCenter),
                f"{t_s:.1f}s",
            )

        # Borders
        border_pen = QtGui.QPen(QtGui.QColor("#2c384d"), 1.0)
        p.setPen(border_pen)
        p.drawRect(sp_rect)
        p.drawRect(wf_rect)

        # Interactive crosshair readout
        if self._hover_pos is not None:
            hp = QtCore.QPointF(self._hover_pos)
            in_wf = wf_rect.contains(hp)
            in_sp = sp_rect.contains(hp)
            if in_wf or in_sp:
                dash = Qt.PenStyle.DashLine if hasattr(Qt, "PenStyle") else Qt.DashLine
                p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 110), 1, dash))
                p.drawLine(QtCore.QPointF(hp.x(), sp_rect.top()), QtCore.QPointF(hp.x(), wf_rect.bottom()))
                if in_wf:
                    p.drawLine(QtCore.QPointF(wf_rect.left(), hp.y()), QtCore.QPointF(wf_rect.right(), hp.y()))

                fx = (hp.x() - wf_rect.left()) / max(1.0, wf_rect.width())
                f_mhz = f_start + fx * (f_end - f_start)
                bin_i = int(np.clip(round(fx * (self.nfft - 1)), 0, self.nfft - 1))
                if in_wf:
                    fy = (hp.y() - wf_rect.top()) / max(1.0, wf_rect.height())
                    row_i = int(np.clip(round(fy * (self.history - 1)), 0, self.history - 1))
                    t_ago = fy * total_s
                    val = disp[row_i, bin_i]
                    txt = (
                        f"{f_mhz:.4f} MHz  |  {val:.1f} dB  |  -{t_ago:.2f} s"
                        if np.isfinite(val)
                        else f"{f_mhz:.4f} MHz  |  -{t_ago:.2f} s"
                    )
                else:
                    val = disp[0, bin_i]
                    txt = (
                        f"{f_mhz:.4f} MHz  |  {val:.1f} dB"
                        if np.isfinite(val)
                        else f"{f_mhz:.4f} MHz"
                    )

                hud_rect = QtCore.QRectF(wf_rect.right() - 255, sp_rect.top() + 6, 247, 22)
                p.fillRect(hud_rect, QtGui.QColor(13, 17, 24, 215))
                p.setPen(QtGui.QPen(QtGui.QColor("#3c4b66"), 1))
                p.drawRect(hud_rect)
                p.setPen(QtGui.QColor("#ffd280"))
                p.setFont(QtGui.QFont("Consolas", 8))
                p.drawText(hud_rect, Qt.AlignmentFlag.AlignCenter if hasattr(Qt, "AlignmentFlag") else Qt.AlignCenter, txt)

        # Drag-and-drop overlay highlight
        if self.drop_highlight:
            p.fillRect(self.rect(), QtGui.QColor(255, 140, 26, 36))
            pen = QtGui.QPen(QtGui.QColor("#ff9d2e"), 3, Qt.PenStyle.DashLine if hasattr(Qt, "PenStyle") else Qt.DashLine)
            p.setPen(pen)
            p.drawRoundedRect(self.rect().adjusted(6, 6, -6, -6), 10, 10)
            p.setFont(QtGui.QFont("Segoe UI", 16, QtGui.QFont.Weight.Bold if hasattr(QtGui.QFont, "Weight") else QtGui.QFont.Bold))
            p.setPen(QtGui.QColor("#fff3e0"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter if hasattr(Qt, "AlignmentFlag") else Qt.AlignCenter, "Drop photo to transmit into RF spectrum")

        p.end()


# ---------------------------------------------------------------- Background SDR Engine
class SDREngine:
    """Thread-safe background engine that runs SDR discovery, calibration, TX, and RX."""

    def __init__(
        self,
        nfft: int = 256,
        rx_buf: int = 8192,
        target_fps: float = 30.0,
    ):
        self.nfft = int(nfft)
        self.rx_buf = int(rx_buf)
        self.target_fps = float(target_fps)
        self._win = np.hanning(self.nfft).astype(np.float32)

        self._cmd_q: queue.Queue = queue.Queue()
        self._row_lock = threading.Lock()
        self._rows: collections.deque[np.ndarray] = collections.deque(maxlen=128)
        self._events: collections.deque[tuple[str, object]] = collections.deque(maxlen=64)

        self.source: Optional[BaseSource] = None
        self.current_iq: Optional[np.ndarray] = None
        self.tx_active = False
        self.peak_fs = 0.0
        self.snr_db = 0.0
        self.measured_rps = target_fps

        self._stop_ev = threading.Event()
        self._thread = threading.Thread(target=self._run, name="RFGraffitiSDR", daemon=True)
        self._thread.start()

    def post(self, cmd: str, payload=None) -> None:
        self._cmd_q.put((cmd, payload))

    def drain_rows(self) -> list[np.ndarray]:
        with self._row_lock:
            out = list(self._rows)
            self._rows.clear()
            return out

    def drain_events(self) -> list[tuple[str, object]]:
        with self._row_lock:
            out = list(self._events)
            self._events.clear()
            return out

    def _emit(self, kind: str, data=None) -> None:
        with self._row_lock:
            self._events.append((kind, data))

    def stop(self) -> None:
        self._stop_ev.set()
        self.post("shutdown", None)
        self._thread.join(timeout=2.5)

    def _close_source(self) -> None:
        if self.source is not None:
            try:
                self.source.close()
            except Exception:
                pass
            self.source = None
            self.tx_active = False

    def _run(self) -> None:
        row_interval = 1.0 / max(5.0, self.target_fps)
        acc_lin: Optional[np.ndarray] = None
        acc_count = 0
        acc_peak = 0.0
        last_push = time.perf_counter()
        rps_ema = self.target_fps

        while not self._stop_ev.is_set():
            # Drain all pending commands (coalesce repeated set_iq commands so rapid typing stays snappy)
            pending_iq = None
            while True:
                try:
                    cmd, payload = self._cmd_q.get_nowait()
                except queue.Empty:
                    break

                if cmd == "shutdown":
                    self._close_source()
                    return

                elif cmd == "scan":
                    preferred_uri = payload.get("preferred_uri") if isinstance(payload, dict) else None
                    auto_connect = payload.get("auto_connect", False) if isinstance(payload, dict) else False
                    dry_run = payload.get("dry_run", False) if isinstance(payload, dict) else False
                    self._emit("status", "Scanning for connected SDR hardware...")
                    found = [] if dry_run else discover_sdrs(preferred_uri=preferred_uri)
                    self._emit("devices", {"devices": found, "auto_connect": auto_connect, "dry_run": dry_run})

                elif cmd == "connect":
                    cfg = payload
                    info: SDRInfo = cfg["info"]
                    self._close_source()
                    self._emit("status", f"Connecting to {info.name}...")
                    try:
                        src = open_source(
                            info=info,
                            fs=cfg["fs"],
                            freq=cfg["freq"],
                            rx_buf=self.rx_buf,
                            tx_gain=cfg["tx_gain"],
                            rx_gain=cfg["rx_gain"],
                            buf_fix=cfg.get("buf_fix"),
                            auto_calibrate=cfg.get("auto_calibrate", True),
                            status_cb=lambda msg: self._emit("status", msg),
                        )
                        self.source = src
                        self._emit(
                            "connected",
                            {
                                "info": src.info,
                                "calibration": src.calibration,
                                "fs": getattr(src, "fs", cfg["fs"]),
                                "freq": getattr(src, "freq", cfg["freq"]),
                                "tx_gain": getattr(src, "tx_gain", cfg["tx_gain"]),
                                "rx_gain": getattr(src, "rx_gain", cfg["rx_gain"]),
                                "max_iq_samples": src.max_iq_samples,
                            },
                        )
                        if self.current_iq is not None and cfg.get("resume_tx", True):
                            pending_iq = self.current_iq
                    except Exception as exc:
                        self._emit("error", f"Failed to open {info.name}: {exc}. Falling back to Simulation.")
                        sim = SimSource(
                            fs=cfg["fs"],
                            freq=cfg["freq"],
                            rx_buf=self.rx_buf,
                            tx_gain=cfg["tx_gain"],
                            rx_gain=cfg["rx_gain"],
                        )
                        self.source = sim
                        self._emit(
                            "connected",
                            {
                                "info": sim.info,
                                "calibration": sim.calibration,
                                "fs": sim.fs,
                                "freq": sim.freq,
                                "tx_gain": sim.tx_gain,
                                "rx_gain": sim.rx_gain,
                                "max_iq_samples": sim.max_iq_samples,
                            },
                        )
                        if self.current_iq is not None:
                            pending_iq = self.current_iq

                elif cmd == "calibrate":
                    if self.source is not None and hasattr(self.source, "run_auto_calibration"):
                        self._emit("status", "Running automatic loopback & buffer calibration...")
                        try:
                            cal = self.source.run_auto_calibration(
                                status_cb=lambda msg: self._emit("status", msg)
                            )
                            self.source._open()
                            self._emit(
                                "calibrated",
                                {
                                    "calibration": cal,
                                    "tx_gain": self.source.tx_gain,
                                    "rx_gain": self.source.rx_gain,
                                    "max_iq_samples": self.source.max_iq_samples,
                                },
                            )
                            if self.current_iq is not None and self.tx_active:
                                pending_iq = self.current_iq
                        except Exception as exc:
                            self._emit("error", f"Auto-calibration failed: {exc}")

                elif cmd == "set_iq":
                    pending_iq = payload
                    self.current_iq = payload

                elif cmd == "stop_tx":
                    pending_iq = None
                    if self.source is not None:
                        try:
                            self.source.stop_tx()
                        except Exception:
                            pass
                    self.tx_active = False
                    self._emit("tx_state", False)

                elif cmd == "set_freq":
                    if self.source is not None:
                        try:
                            self.source.set_freq(float(payload))
                        except Exception as exc:
                            self._emit("error", f"Set freq error: {exc}")

                elif cmd == "set_fs":
                    if self.source is not None:
                        try:
                            self.source.set_fs(float(payload))
                        except Exception as exc:
                            self._emit("error", f"Set sample rate error: {exc}")

                elif cmd == "set_tx_gain":
                    if self.source is not None:
                        try:
                            self.source.set_tx_gain(float(payload))
                        except Exception as exc:
                            self._emit("error", f"Set TX gain error: {exc}")

                elif cmd == "set_rx_gain":
                    if self.source is not None:
                        try:
                            self.source.set_rx_gain(float(payload))
                        except Exception as exc:
                            self._emit("error", f"Set RX gain error: {exc}")

            if pending_iq is not None and self.source is not None:
                try:
                    self._emit("status", "Uploading TX waveform...")
                    self.source.set_iq(pending_iq)
                    self.tx_active = True
                    self._emit("tx_state", True)
                    self._emit("status", f"Transmitting on {self.source.info.name}")
                except Exception as exc:
                    self._emit("error", f"TX upload failed: {exc}")

            # Receive & accumulate into ~30 rows/sec waterfall slices
            if self.source is None:
                time.sleep(0.03)
                continue

            try:
                iq, pk = self.source.rx()
            except Exception as exc:
                self._emit("error", f"RX error: {exc}")
                time.sleep(0.15)
                continue

            n = len(iq) // self.nfft
            if n > 0:
                x = iq[: n * self.nfft].reshape(n, self.nfft) * self._win
                p_lin = np.mean(np.abs(np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)) ** 2, axis=0)
                if acc_lin is None:
                    acc_lin = p_lin.astype(np.float64)
                else:
                    acc_lin += p_lin
                acc_count += 1
                acc_peak = max(acc_peak, pk)

            now = time.perf_counter()
            dt = now - last_push
            if dt >= row_interval and acc_lin is not None and acc_count > 0:
                avg_p = acc_lin / float(acc_count)
                row_db = (10.0 * np.log10(avg_p + 1e-12)).astype(np.float32)
                self.peak_fs = acc_peak

                # Estimate live SNR (ignoring DC bins)
                c = self.nfft // 2
                mask = np.ones(self.nfft, dtype=bool)
                mask[max(0, c - 3) : min(self.nfft, c + 4)] = False
                if np.any(mask):
                    self.snr_db = float(np.max(row_db[mask]) - np.median(row_db[mask]))

                inst_rps = 1.0 / max(0.005, dt)
                rps_ema = 0.85 * rps_ema + 0.15 * inst_rps
                self.measured_rps = rps_ema

                with self._row_lock:
                    self._rows.append(row_db)

                acc_lin = None
                acc_count = 0
                acc_peak = 0.0
                last_push = now
            elif isinstance(self.source, SimSource):
                # Avoid busy-spinning CPU in simulation mode
                time.sleep(max(0.002, row_interval - dt))


# ---------------------------------------------------------------- Main Window
@dataclass
class GUIConfig:
    text: Optional[str] = None
    image: Optional[str] = None
    uri: Optional[str] = None
    freq: float = 1.0e9
    fs: float = 1.0e6
    duration: Optional[float] = None
    history: int = 240
    cols: int = 200
    rows: int = 140
    tx_nfft: int = 256
    rx_nfft: int = 256
    rx_buf: int = 8192
    tx_gain: float = -20.0
    rx_gain: float = 20.0
    dc_gap: int = 2
    binary: bool = False
    invert: str = "auto"
    flip: bool = False
    title: str = "RF Graffiti — Live Spectrum Studio"
    buf_fix: Optional[int] = None
    dry_run: bool = False
    auto_calibrate: bool = True


class RFGraffitiWindow(QtWidgets.QMainWindow):
    """Main interactive RF Graffiti desktop window."""

    def __init__(self, cfg: GUIConfig):
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("RF Graffiti — Live SDR Spectrum Painter")
        self.setAcceptDrops(True)
        self.resize(1240, 820)
        self.setMinimumSize(900, 640)
        self.setStyleSheet(DARK_STYLESHEET)

        # Payload state
        self._mode = "image" if cfg.image else "text"
        self._current_text = (cfg.text or "IEEE").replace("\\n", "\n")
        self._current_image_source = cfg.image  # path str or PIL.Image
        self._current_image_label = Path(cfg.image).name if cfg.image else ""
        self._devices: list[SDRInfo] = [sim_sdr_info()]
        self._active_info: SDRInfo = sim_sdr_info()
        self._max_iq_samples: int = 4_000_000
        self._tx_muted = False
        self._suppress_rf_signals = False
        self._last_cal: Optional[CalibrationResult] = None

        self._build_ui()
        self._engine = SDREngine(nfft=cfg.rx_nfft, rx_buf=cfg.rx_buf, target_fps=30.0)

        # UI refresh timer (~33 FPS)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

        # Global Ctrl+V shortcut for pasting screenshots/photos anywhere
        paste_sc = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+V"), self)
        paste_sc.activated.connect(self._paste_from_clipboard)

        # Trigger initial automatic SDR discovery & auto-connect!
        self._engine.post(
            "scan",
            {
                "preferred_uri": cfg.uri,
                "auto_connect": True,
                "dry_run": cfg.dry_run,
            },
        )

    # ------------------------------------------------------------ UI Construction
    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 8)
        root.setSpacing(10)

        # Left: Live spectrum + waterfall display
        self.wf = SpectrumWaterfallWidget(
            nfft=self.cfg.rx_nfft,
            history=self.cfg.history,
            fs=self.cfg.fs,
            fc=self.cfg.freq,
        )
        self.wf.dc_gap = self.cfg.dc_gap
        self.wf.title = self.cfg.title
        root.addWidget(self.wf, 1)

        # Right: Scrollable control dock
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(415)
        h_off = Qt.ScrollBarPolicy.ScrollBarAlwaysOff if hasattr(Qt, "ScrollBarPolicy") else Qt.ScrollBarAlwaysOff
        scroll.setHorizontalScrollBarPolicy(h_off)

        panel = QtWidgets.QWidget()
        panel_lay = QtWidgets.QVBoxLayout(panel)
        panel_lay.setContentsMargins(0, 0, 12, 0)
        panel_lay.setSpacing(10)

        panel_lay.addWidget(self._build_sdr_card())
        panel_lay.addWidget(self._build_content_card())
        panel_lay.addWidget(self._build_rf_card())
        panel_lay.addStretch(1)

        scroll.setWidget(panel)
        root.addWidget(scroll, 0)

        # Status bar
        sb = self.statusBar()
        self._sb_msg = QtWidgets.QLabel("Initializing...")
        self._sb_metrics = QtWidgets.QLabel("30.0 rows/s  |  RX 0% FS  |  SNR -- dB")
        self._sb_metrics.setStyleSheet("font-family: Consolas; color: #b8c7e0;")
        sb.addWidget(self._sb_msg, 1)
        sb.addPermanentWidget(self._sb_metrics)

    def _make_card(self, title: str) -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
        card = QtWidgets.QFrame()
        card.setObjectName("Card")
        lay = QtWidgets.QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)
        hdr = QtWidgets.QLabel(title.upper())
        hdr.setObjectName("SectionTitle")
        lay.addWidget(hdr)
        return card, lay

    def _build_sdr_card(self) -> QtWidgets.QFrame:
        card, lay = self._make_card("SDR Hardware & Auto-Attributes")

        # Status pill + buttons
        top_row = QtWidgets.QHBoxLayout()
        self.sdr_badge = QtWidgets.QLabel("Scanning...")
        self.sdr_badge.setObjectName("StatusBadge")
        self._set_badge("Scanning for SDR...", "#332914", "#ffc857")
        top_row.addWidget(self.sdr_badge, 1)

        self.btn_rescan = QtWidgets.QPushButton("Rescan")
        self.btn_rescan.setToolTip("Automatically scan USB & network for connected SDRs")
        self.btn_rescan.clicked.connect(self._on_rescan_clicked)
        top_row.addWidget(self.btn_rescan)

        self.btn_autocal = QtWidgets.QPushButton("Auto-Cal")
        self.btn_autocal.setToolTip("Auto-detect loopback SNR, optimal gain, and cyclic buffer ratio")
        self.btn_autocal.clicked.connect(self._on_autocal_clicked)
        top_row.addWidget(self.btn_autocal)
        lay.addLayout(top_row)

        # Device selector dropdown
        self.combo_sdr = QtWidgets.QComboBox()
        adj_pol = (
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            if hasattr(QtWidgets.QComboBox, "SizeAdjustPolicy")
            else QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_sdr.setSizeAdjustPolicy(adj_pol)
        self.combo_sdr.setMinimumContentsLength(18)
        self.combo_sdr.currentIndexChanged.connect(self._on_sdr_selected)
        lay.addWidget(self.combo_sdr)

        # Discovered hardware attributes box
        self.attr_lbl = QtWidgets.QLabel("Detecting SDR attributes...")
        self.attr_lbl.setWordWrap(True)
        sp_ign = QtWidgets.QSizePolicy.Policy.Ignored if hasattr(QtWidgets.QSizePolicy, "Policy") else QtWidgets.QSizePolicy.Ignored
        sp_pref = QtWidgets.QSizePolicy.Policy.Preferred if hasattr(QtWidgets.QSizePolicy, "Policy") else QtWidgets.QSizePolicy.Preferred
        self.attr_lbl.setSizePolicy(sp_ign, sp_pref)
        self.attr_lbl.setStyleSheet(
            "background-color: #0e131b; border: 1px solid #222c3d; border-radius: 6px; "
            "padding: 7px 9px; font-family: Consolas; font-size: 10.5px; color: #b5c6e0;"
        )
        lay.addWidget(self.attr_lbl)
        return card

    def _build_content_card(self) -> QtWidgets.QFrame:
        card, lay = self._make_card("Live Output — Write Text or Drop Photo")

        # Live text input
        self.txt_input = LiveTextEdit()
        self.txt_input.setPlainText(self._current_text)
        self.txt_input.setPlaceholderText("Type text to paint in spectrum... (Enter = Transmit, Shift+Enter = New line)")
        self.txt_input.setFixedHeight(66)
        self.txt_input.submitted.connect(self._on_text_submit)
        self.txt_input.fileDropped.connect(self._on_file_dropped)
        self.txt_input.imagePasted.connect(self._on_pil_image_dropped)
        lay.addWidget(self.txt_input)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_send_text = QtWidgets.QPushButton("Transmit Text  (Enter)")
        self.btn_send_text.setObjectName("PrimaryBtn")
        self.btn_send_text.clicked.connect(lambda: self._on_text_submit(self.txt_input.toPlainText()))
        btn_row.addWidget(self.btn_send_text, 1)

        self.btn_browse = QtWidgets.QPushButton("Photo...")
        self.btn_browse.setToolTip("Choose a photo or logo from disk")
        self.btn_browse.clicked.connect(self._on_browse_image)
        btn_row.addWidget(self.btn_browse)
        lay.addLayout(btn_row)

        # Drag-and-drop photo zone + live prepared spectrogram preview
        self.drop_zone = PhotoDropZone()
        self.drop_zone.clicked.connect(self._on_browse_image)
        self.drop_zone.fileDropped.connect(self._on_file_dropped)
        self.drop_zone.imageDropped.connect(self._on_pil_image_dropped)
        lay.addWidget(self.drop_zone)

        # Image & synthesis options grid
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        self.chk_binary = QtWidgets.QCheckBox("Crisp Binary")
        self.chk_binary.setChecked(self.cfg.binary)
        self.chk_binary.setToolTip("Threshold to pure on/off pixels (best for text/logos; uncheck for grayscale photos)")
        self.chk_binary.toggled.connect(self._retransmit_current)
        grid.addWidget(self.chk_binary, 0, 0)

        self.chk_flip = QtWidgets.QCheckBox("Flip Vertical")
        self.chk_flip.setChecked(self.cfg.flip)
        self.chk_flip.toggled.connect(self._retransmit_current)
        grid.addWidget(self.chk_flip, 0, 1)

        grid.addWidget(QtWidgets.QLabel("Invert:"), 1, 0)
        self.combo_invert = QtWidgets.QComboBox()
        self.combo_invert.addItems(["auto", "no", "yes"])
        self.combo_invert.setCurrentText(self.cfg.invert)
        self.combo_invert.currentTextChanged.connect(self._retransmit_current)
        grid.addWidget(self.combo_invert, 1, 1)

        grid.addWidget(QtWidgets.QLabel("Contrast:"), 2, 0)
        c_row = QtWidgets.QHBoxLayout()
        self.sld_contrast = QtWidgets.QSlider(
            Qt.Orientation.Horizontal if hasattr(Qt, "Orientation") else Qt.Horizontal
        )
        self.sld_contrast.setRange(50, 250)
        self.sld_contrast.setValue(100)
        self.lbl_contrast = QtWidgets.QLabel("1.0x")
        self.lbl_contrast.setFixedWidth(34)
        self.sld_contrast.valueChanged.connect(
            lambda v: self.lbl_contrast.setText(f"{v/100.0:.1f}x")
        )
        self.sld_contrast.sliderReleased.connect(self._retransmit_current)
        c_row.addWidget(self.sld_contrast, 1)
        c_row.addWidget(self.lbl_contrast)
        grid.addLayout(c_row, 2, 1)

        self.chk_auto_dur = QtWidgets.QCheckBox("Auto Loop (s):")
        self.chk_auto_dur.setChecked(self.cfg.duration is None)
        self.chk_auto_dur.toggled.connect(self._on_auto_dur_toggled)
        grid.addWidget(self.chk_auto_dur, 3, 0)

        self.spin_dur = QtWidgets.QDoubleSpinBox()
        self.spin_dur.setRange(0.3, 8.0)
        self.spin_dur.setSingleStep(0.2)
        self.spin_dur.setDecimals(2)
        self.spin_dur.setValue(self.cfg.duration if self.cfg.duration is not None else 2.5)
        self.spin_dur.setEnabled(self.cfg.duration is not None)
        self.spin_dur.editingFinished.connect(self._retransmit_current)
        grid.addWidget(self.spin_dur, 3, 1)

        lay.addLayout(grid)
        return card

    def _build_rf_card(self) -> QtWidgets.QFrame:
        card, lay = self._make_card("RF Parameters & Display")

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        grid.addWidget(QtWidgets.QLabel("Center Freq (MHz):"), 0, 0)
        self.spin_freq = QtWidgets.QDoubleSpinBox()
        self.spin_freq.setRange(1.0, 6000.0)
        self.spin_freq.setDecimals(3)
        self.spin_freq.setSingleStep(1.0)
        self.spin_freq.setValue(self.cfg.freq / 1e6)
        self.spin_freq.editingFinished.connect(self._on_freq_changed)
        grid.addWidget(self.spin_freq, 0, 1)

        grid.addWidget(QtWidgets.QLabel("Span / Fs (MHz):"), 1, 0)
        self.spin_fs = QtWidgets.QDoubleSpinBox()
        self.spin_fs.setRange(0.1, 61.44)
        self.spin_fs.setDecimals(3)
        self.spin_fs.setSingleStep(0.25)
        self.spin_fs.setValue(self.cfg.fs / 1e6)
        self.spin_fs.editingFinished.connect(self._on_fs_changed)
        grid.addWidget(self.spin_fs, 1, 1)

        grid.addWidget(QtWidgets.QLabel("TX Gain (dB):"), 2, 0)
        self.spin_tx_gain = QtWidgets.QDoubleSpinBox()
        self.spin_tx_gain.setRange(-89.75, 80.0)
        self.spin_tx_gain.setSingleStep(2.0)
        self.spin_tx_gain.setDecimals(1)
        self.spin_tx_gain.setValue(self.cfg.tx_gain)
        self.spin_tx_gain.valueChanged.connect(self._on_tx_gain_changed)
        grid.addWidget(self.spin_tx_gain, 2, 1)

        grid.addWidget(QtWidgets.QLabel("RX Gain (dB):"), 3, 0)
        self.spin_rx_gain = QtWidgets.QDoubleSpinBox()
        self.spin_rx_gain.setRange(-10.0, 80.0)
        self.spin_rx_gain.setSingleStep(2.0)
        self.spin_rx_gain.setDecimals(1)
        self.spin_rx_gain.setValue(self.cfg.rx_gain)
        self.spin_rx_gain.valueChanged.connect(self._on_rx_gain_changed)
        grid.addWidget(self.spin_rx_gain, 3, 1)

        grid.addWidget(QtWidgets.QLabel("Colormap:"), 4, 0)
        self.combo_cmap = QtWidgets.QComboBox()
        self.combo_cmap.addItems(["inferno", "magma", "plasma", "viridis", "turbo", "gray"])
        self.combo_cmap.currentTextChanged.connect(self._on_cmap_changed)
        grid.addWidget(self.combo_cmap, 4, 1)

        self.chk_dc_notch = QtWidgets.QCheckBox("Suppress DC / LO spike in display")
        self.chk_dc_notch.setChecked(True)
        self.chk_dc_notch.toggled.connect(self._on_dc_notch_toggled)
        grid.addWidget(self.chk_dc_notch, 5, 0, 1, 2)

        lay.addLayout(grid)

        # Action bar: TX Mute / Clear / Save PNG
        act = QtWidgets.QHBoxLayout()
        self.btn_tx_toggle = QtWidgets.QPushButton("TX: ON")
        self.btn_tx_toggle.setObjectName("ActiveTxBtn")
        self.btn_tx_toggle.clicked.connect(self._on_toggle_tx)
        act.addWidget(self.btn_tx_toggle, 1)

        self.btn_clear = QtWidgets.QPushButton("Clear")
        self.btn_clear.clicked.connect(self.wf.clear)
        act.addWidget(self.btn_clear)

        self.btn_save_png = QtWidgets.QPushButton("Save PNG")
        self.btn_save_png.clicked.connect(self._on_save_screenshot)
        act.addWidget(self.btn_save_png)
        lay.addLayout(act)
        return card

    # ------------------------------------------------------------ Helpers
    def _set_badge(self, text: str, bg: str, fg: str) -> None:
        self.sdr_badge.setText(text)
        self.sdr_badge.setStyleSheet(
            f"QLabel#StatusBadge {{ background-color: {bg}; color: {fg}; "
            f"border: 1px solid {fg}; border-radius: 6px; padding: 4px 8px; }}"
        )

    def _update_attributes_display(self, info: SDRInfo, cal: Optional[CalibrationResult]) -> None:
        lines = info.summary_lines()
        if cal is not None:
            lines.append("─" * 34)
            lines.append(cal.summary)
        self.attr_lbl.setText("\n".join(lines))

        # Automatically clamp UI RF spinboxes to the discovered SDR's real attributes
        self._suppress_rf_signals = True
        try:
            self.spin_freq.setRange(info.freq_range_hz[0] / 1e6, info.freq_range_hz[1] / 1e6)
            self.spin_fs.setRange(info.fs_range_hz[0] / 1e6, info.fs_range_hz[1] / 1e6)
            self.spin_tx_gain.setRange(info.tx_gain_range_db[0], info.tx_gain_range_db[1])
            self.spin_rx_gain.setRange(info.rx_gain_range_db[0], info.rx_gain_range_db[1])
        finally:
            self._suppress_rf_signals = False

        self.btn_autocal.setEnabled(info.backend == "pluto")

    def _update_wf_header(self, payload_desc: str = "") -> None:
        fc = self.spin_freq.value() * 1e6
        fs = self.spin_fs.value() * 1e6
        cols_used = min(self.cfg.cols, int(self.cfg.tx_nfft * 0.85))
        bw_khz = (cols_used / float(self.cfg.tx_nfft)) * fs / 1e3
        sub = f"TX {fc/1e6:.3f} MHz  |  Span {fs/1e6:.2f} MHz  |  BW {bw_khz:.0f} kHz  |  {self._active_info.name}"
        if payload_desc:
            sub += f"  |  {payload_desc}"
        self.wf.set_rf_params(fc=fc, fs=fs, title=self.cfg.title, subtitle=sub)

    # ------------------------------------------------------------ Payload synthesis & TX
    def _build_and_transmit(self) -> None:
        fs = self.spin_fs.value() * 1e6
        cols_used = min(self.cfg.cols, int(self.cfg.tx_nfft * 0.85))
        contrast = self.sld_contrast.value() / 100.0
        inv = self.combo_invert.currentText()
        flip = self.chk_flip.isChecked()

        try:
            if self._mode == "image" and self._current_image_source is not None:
                img = load_image(self._current_image_source, invert=inv, autocontrast=True)
                binary = self.chk_binary.isChecked()
                label = self._current_image_label or "Dropped photo"
                perceptual_db = 0.0 if binary else 26.0
            else:
                img = text_to_image(self._current_text)
                binary = True
                label = f'Text: "{self._current_text.splitlines()[0][:24]}"' if self._current_text.strip() else "Blank"
                perceptual_db = 0.0

            pix = prepare(img, cols_used, self.cfg.rows, binary=binary, contrast=contrast)
        except Exception as exc:
            self._sb_msg.setText(f"Failed to prepare image: {exc}")
            return

        rps = max(5.0, self._engine.measured_rps)
        if self.chk_auto_dur.isChecked():
            dur = auto_duration(
                pix,
                cols_used,
                self.cfg.tx_nfft,
                rps,
                self.cfg.history,
                self.wf.waterfall_aspect(),
            )
            dur = float(np.clip(dur, 0.4, 7.5))
            self.spin_dur.blockSignals(True)
            self.spin_dur.setValue(dur)
            self.spin_dur.blockSignals(False)
        else:
            dur = float(self.spin_dur.value())

        iq, _ = synthesize(
            pix,
            fs=fs,
            nfft=self.cfg.tx_nfft,
            duration=dur,
            dc_gap=self.cfg.dc_gap,
            flip=flip,
            perceptual_db=perceptual_db,
            max_samples=self._max_iq_samples,
        )

        # Update preview thumbnail with active colormap
        pm = _array_to_qpixmap(pix, self.wf.lut)
        caption = f"{label}  •  {pix.shape[1]}×{pix.shape[0]} bins  •  loop {dur:.2f} s"
        self.drop_zone.set_preview(pm, caption)
        self._update_wf_header(label)

        if not self._tx_muted:
            self._engine.post("set_iq", iq)
        else:
            self._engine.current_iq = iq

    # ------------------------------------------------------------ Slots & Events
    def _on_tick(self) -> None:
        # Process discrete events from background SDR thread
        for kind, data in self._engine.drain_events():
            if kind == "status":
                self._sb_msg.setText(str(data))

            elif kind == "error":
                self._sb_msg.setText(str(data))
                self._set_badge("Hardware Warning", "#3d1d22", "#ff808b")

            elif kind == "devices":
                found: list[SDRInfo] = data["devices"]
                auto_connect: bool = data["auto_connect"]
                self._devices = list(found) + [sim_sdr_info()]

                self.combo_sdr.blockSignals(True)
                self.combo_sdr.clear()
                for d in self._devices:
                    self.combo_sdr.addItem(f"{d.name}  ({d.uri})")
                self.combo_sdr.setCurrentIndex(0)
                self.combo_sdr.blockSignals(False)

                if found:
                    self._sb_msg.setText(f"Auto-detected {len(found)} SDR(s): {found[0].name}")
                else:
                    self._sb_msg.setText("No physical SDR detected — running in Simulation Mode (plug in SDR & click Rescan)")

                if auto_connect:
                    self._connect_to_device(self._devices[0])

            elif kind == "connected":
                info: SDRInfo = data["info"]
                cal: CalibrationResult = data["calibration"]
                self._active_info = info
                self._last_cal = cal
                self._max_iq_samples = int(data["max_iq_samples"])

                self._suppress_rf_signals = True
                try:
                    for i, d in enumerate(self._devices):
                        if d.uri == info.uri and d.backend == info.backend:
                            self.combo_sdr.blockSignals(True)
                            self.combo_sdr.setCurrentIndex(i)
                            self.combo_sdr.blockSignals(False)
                            break
                    self._update_attributes_display(info, cal)
                    self.spin_freq.setValue(data["freq"] / 1e6)
                    self.spin_fs.setValue(data["fs"] / 1e6)
                    self.spin_tx_gain.setValue(data["tx_gain"])
                    self.spin_rx_gain.setValue(data["rx_gain"])
                finally:
                    self._suppress_rf_signals = False

                if info.backend == "sim":
                    self._set_badge("Simulation Mode", "#16293d", "#5ec8ff")
                elif cal.loopback_detected:
                    self._set_badge(f"SDR Ready ({cal.buf_fix}x buf)", "#153827", "#5ef2a8")
                else:
                    self._set_badge("SDR TX Ready (No Loopback)", "#332914", "#ffc857")

                self._sb_msg.setText(cal.summary)
                self._build_and_transmit()

            elif kind == "calibrated":
                cal: CalibrationResult = data["calibration"]
                self._last_cal = cal
                self._max_iq_samples = int(data["max_iq_samples"])
                self._suppress_rf_signals = True
                try:
                    self.spin_tx_gain.setValue(data["tx_gain"])
                    self.spin_rx_gain.setValue(data["rx_gain"])
                finally:
                    self._suppress_rf_signals = False
                self._update_attributes_display(self._active_info, cal)
                if cal.loopback_detected:
                    self._set_badge(f"Calibrated ({cal.buf_fix}x buf)", "#153827", "#5ef2a8")
                else:
                    self._set_badge("TX Ready (No Loopback)", "#332914", "#ffc857")
                self._build_and_transmit()

            elif kind == "tx_state":
                on = bool(data)
                self._tx_muted = not on
                if on:
                    self.btn_tx_toggle.setText("TX: ON")
                    self.btn_tx_toggle.setObjectName("ActiveTxBtn")
                else:
                    self.btn_tx_toggle.setText("TX: MUTED")
                    self.btn_tx_toggle.setObjectName("DangerBtn")
                self.btn_tx_toggle.style().unpolish(self.btn_tx_toggle)
                self.btn_tx_toggle.style().polish(self.btn_tx_toggle)

        # Drain incoming waterfall spectrum rows
        rows = self._engine.drain_rows()
        if rows:
            for r in rows:
                self.wf.push_row(r)
            self.wf.set_rows_per_s(self._engine.measured_rps)
            self.wf.refresh_display()

            pk_pct = self._engine.peak_fs * 100.0
            clip_txt = "  ⚠ CLIPPING!" if pk_pct > 85.0 else ""
            self._sb_metrics.setText(
                f"{self._engine.measured_rps:4.1f} rows/s  |  "
                f"RX {pk_pct:4.0f}% FS{clip_txt}  |  SNR {self._engine.snr_db:4.1f} dB"
            )
            if pk_pct > 85.0:
                self._sb_metrics.setStyleSheet("font-family: Consolas; color: #ff6b78; font-weight: bold;")
            else:
                self._sb_metrics.setStyleSheet("font-family: Consolas; color: #b8c7e0;")

    def _connect_to_device(self, info: SDRInfo) -> None:
        self._set_badge("Connecting / Calibrating...", "#332914", "#ffc857")
        self._engine.post(
            "connect",
            {
                "info": info,
                "fs": self.spin_fs.value() * 1e6,
                "freq": self.spin_freq.value() * 1e6,
                "tx_gain": self.spin_tx_gain.value(),
                "rx_gain": self.spin_rx_gain.value(),
                "buf_fix": self.cfg.buf_fix,
                "auto_calibrate": self.cfg.auto_calibrate,
                "resume_tx": not self._tx_muted,
            },
        )

    def _on_rescan_clicked(self) -> None:
        self._set_badge("Scanning...", "#332914", "#ffc857")
        self._engine.post("scan", {"preferred_uri": self.cfg.uri, "auto_connect": True, "dry_run": False})

    def _on_autocal_clicked(self) -> None:
        self._set_badge("Calibrating...", "#332914", "#ffc857")
        self._engine.post("calibrate", None)

    def _on_sdr_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._devices):
            self._connect_to_device(self._devices[idx])

    def _on_text_submit(self, txt: str) -> None:
        self._mode = "text"
        self._current_text = txt
        self._build_and_transmit()

    def _on_file_dropped(self, path: str) -> None:
        self._mode = "image"
        self._current_image_source = path
        self._current_image_label = Path(path).name
        # Default to grayscale photo mode for natural dropped images unless user enabled binary
        self._build_and_transmit()

    def _on_pil_image_dropped(self, pil_img: Image.Image) -> None:
        self._mode = "image"
        self._current_image_source = pil_img
        self._current_image_label = "Pasted / Dropped image"
        self._build_and_transmit()

    def _on_browse_image(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Photo or Logo to Transmit",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff);;All Files (*)",
        )
        if path:
            self._on_file_dropped(path)

    def _paste_from_clipboard(self) -> None:
        cb = QtWidgets.QApplication.clipboard()
        md = cb.mimeData()
        if md is not None and md.hasImage():
            qimg = cb.image()
            if not qimg.isNull():
                self._on_pil_image_dropped(_qimage_to_pil(qimg))
                return
        path, pil_img = _extract_mime_image(md)
        if path:
            self._on_file_dropped(path)
        elif pil_img is not None:
            self._on_pil_image_dropped(pil_img)

    def _retransmit_current(self, *_args) -> None:
        self._build_and_transmit()

    def _on_auto_dur_toggled(self, checked: bool) -> None:
        self.spin_dur.setEnabled(not checked)
        self._build_and_transmit()

    def _on_freq_changed(self) -> None:
        if self._suppress_rf_signals:
            return
        freq_hz = self.spin_freq.value() * 1e6
        self._engine.post("set_freq", freq_hz)
        self._update_wf_header()

    def _on_fs_changed(self) -> None:
        if self._suppress_rf_signals:
            return
        fs_hz = self.spin_fs.value() * 1e6
        self._engine.post("set_fs", fs_hz)
        self._build_and_transmit()

    def _on_tx_gain_changed(self, val: float) -> None:
        if self._suppress_rf_signals:
            return
        self._engine.post("set_tx_gain", val)

    def _on_rx_gain_changed(self, val: float) -> None:
        if self._suppress_rf_signals:
            return
        self._engine.post("set_rx_gain", val)

    def _on_cmap_changed(self, name: str) -> None:
        self.wf.set_colormap(name)
        self._build_and_transmit()

    def _on_dc_notch_toggled(self, checked: bool) -> None:
        self.wf.dc_notch = checked
        self.wf.refresh_display()

    def _on_toggle_tx(self) -> None:
        if self._tx_muted:
            self._tx_muted = False
            self._build_and_transmit()
        else:
            self._tx_muted = True
            self._engine.post("stop_tx", None)

    def _on_save_screenshot(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Waterfall Screenshot",
            "rf_graffiti_capture.png",
            "PNG Image (*.png)",
        )
        if path:
            pm = self.wf.grab()
            pm.save(path, "PNG")
            self._sb_msg.setText(f"Saved screenshot to {path}")

    # ------------------------------------------------------------ Window-wide Drag & Drop
    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if _mime_has_image(event.mimeData()):
            self.wf.drop_highlight = True
            self.wf.update()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:
        self.wf.drop_highlight = False
        self.wf.update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        self.wf.drop_highlight = False
        self.wf.update()
        path, pil_img = _extract_mime_image(event.mimeData())
        if path:
            self._on_file_dropped(path)
            event.acceptProposedAction()
        elif pil_img is not None:
            self._on_pil_image_dropped(pil_img)
            event.acceptProposedAction()
        else:
            event.ignore()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._timer.stop()
        self._engine.stop()
        super().closeEvent(event)


def launch_gui(cfg: GUIConfig) -> int:
    """Launch the interactive Qt GUI application."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    win = RFGraffitiWindow(cfg)
    win.show()
    return int(app.exec() if hasattr(app, "exec") else app.exec_())
