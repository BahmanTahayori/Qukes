#!/usr/bin/env python3
"""
p01_make_nifti_pdf_report.py

Create a PDF report for a folder of NIfTI images and JSON sidecars.

For each .nii or .nii.gz file, the report includes:
  - sequence/protocol name from JSON and/or filename
  - likely image type, e.g. T1w, T2w, PDw, B1 map, SWI, scout, ROI
  - inferred 2D/3D acquisition information
  - brief explanation of what the sequence is typically used for
  - NIfTI dimensions and voxel resolution
  - representative sagittal, coronal, and axial slices

At the end, the report adds a summary page listing the highest-resolution images,
ranked by smallest voxel volume.

The classification/description step is intentionally conservative and heuristic.
It should be reviewed before using the output as formal BIDS metadata.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import shutil
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# External dependencies are imported lazily in main(), not at module import time.
# This allows `python p01_make_nifti_pdf_report.py --help` to work even before
# installing nibabel/matplotlib/reportlab. The globals below are populated by
# import_dependencies().
np = None
nib = None
plt = None
colors = None
TA_CENTER = None
A4 = None
landscape = None
portrait = None
getSampleStyleSheet = None
ParagraphStyle = None
cm = None
mm = None
Image = None
PageBreak = None
Paragraph = None
SimpleDocTemplate = None
Spacer = None
Table = None
TableStyle = None


def import_dependencies() -> None:
    """Import external libraries with useful install messages."""
    global np, nib, plt
    global colors, TA_CENTER, A4, landscape, portrait, getSampleStyleSheet
    global ParagraphStyle, cm, mm, Image, PageBreak, Paragraph, SimpleDocTemplate
    global Spacer, Table, TableStyle

    try:
        import numpy as _np
    except ImportError as e:
        raise SystemExit(
            "Missing dependency: numpy\nInstall with: pip install numpy"
        ) from e

    try:
        import nibabel as _nib
    except ImportError as e:
        raise SystemExit(
            "Missing dependency: nibabel\nInstall with: pip install nibabel"
        ) from e

    try:
        import matplotlib
        matplotlib.use("Agg")  # headless backend for HPC/Linux batch jobs
        import matplotlib.pyplot as _plt
    except ImportError as e:
        raise SystemExit(
            "Missing dependency: matplotlib\nInstall with: pip install matplotlib"
        ) from e

    try:
        from reportlab.lib import colors as _colors
        from reportlab.lib.enums import TA_CENTER as _TA_CENTER
        from reportlab.lib.pagesizes import A4 as _A4, landscape as _landscape, portrait as _portrait
        from reportlab.lib.styles import ParagraphStyle as _ParagraphStyle, getSampleStyleSheet as _getSampleStyleSheet
        from reportlab.lib.units import cm as _cm, mm as _mm
        from reportlab.platypus import (
            Image as _Image,
            PageBreak as _PageBreak,
            Paragraph as _Paragraph,
            SimpleDocTemplate as _SimpleDocTemplate,
            Spacer as _Spacer,
            Table as _Table,
            TableStyle as _TableStyle,
        )
    except ImportError as e:
        raise SystemExit(
            "Missing dependency: reportlab\nInstall with: pip install reportlab"
        ) from e

    np = _np
    nib = _nib
    plt = _plt
    colors = _colors
    TA_CENTER = _TA_CENTER
    A4 = _A4
    landscape = _landscape
    portrait = _portrait
    getSampleStyleSheet = _getSampleStyleSheet
    ParagraphStyle = _ParagraphStyle
    cm = _cm
    mm = _mm
    Image = _Image
    PageBreak = _PageBreak
    Paragraph = _Paragraph
    SimpleDocTemplate = _SimpleDocTemplate
    Spacer = _Spacer
    Table = _Table
    TableStyle = _TableStyle


SCRIPT_VERSION = "2026-06-18-debug-v2"

# -----------------------------
# Data containers
# -----------------------------

@dataclass
class NiftiReportEntry:
    nii_path: Path
    json_path: Optional[Path]
    rel_path: str
    out_png: Optional[Path] = None
    sequence_name: str = "Unknown"
    protocol_name: str = "Unknown"
    image_type: str = "Unknown"
    acquisition_dimensionality: str = "Unknown"
    sequence_description: str = "No rule matched. Review the protocol/sequence name manually."
    shape: Tuple[int, ...] = field(default_factory=tuple)
    spatial_shape: Tuple[int, int, int] = (0, 0, 0)
    voxel_sizes_mm: Tuple[float, float, float] = (math.nan, math.nan, math.nan)
    voxel_volume_mm3: float = math.nan
    affine_det: float = math.nan
    dtype: str = "Unknown"
    n_volumes_or_components: int = 1
    json_meta: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


# -----------------------------
# File discovery and sidecar matching
# -----------------------------

def is_nifti_file(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def nifti_stem(path: Path) -> str:
    """Return basename without .nii or .nii.gz."""
    name = path.name
    if name.lower().endswith(".nii.gz"):
        return name[:-7]
    if name.lower().endswith(".nii"):
        return name[:-4]
    return path.stem


def find_nifti_files(input_dir: Path) -> List[Path]:
    files = [p for p in input_dir.rglob("*") if p.is_file() and is_nifti_file(p)]
    return sorted(files, key=lambda p: str(p).lower())


def find_sidecar_json(nii_path: Path) -> Optional[Path]:
    """Find a JSON sidecar with exactly the same basename as the NIfTI."""
    sidecar = nii_path.with_name(nifti_stem(nii_path) + ".json")
    if sidecar.exists():
        return sidecar
    return None


def load_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# -----------------------------
# Sequence classification
# -----------------------------

def clean_name_from_file(path: Path) -> str:
    """
    Extract a human-readable protocol-like name from common renamed and plugin names.

    Examples:
      sub-AEP001_ses-20260602110752_t1_mp2rage_sag_p3_0p6iso_9.nii.gz
        -> t1_mp2rage_sag_p3_0p6iso_9

      plugin1403981698_t1_mp2rage_sag_p3_0p6iso_20260602110752_9.nii
        -> t1_mp2rage_sag_p3_0p6iso_9
    """
    base = nifti_stem(path)

    # Remove BIDS-like subject/session prefixes, keeping the remainder.
    base = re.sub(r"^sub-[^_]+_ses-[0-9T:-]+_", "", base, flags=re.IGNORECASE)
    base = re.sub(r"^sub-[^_]+_[0-9]{8,14}_", "", base, flags=re.IGNORECASE)

    # Remove plugin prefix and move/remove timestamp if present.
    base = re.sub(r"^plugin-?\d+_", "", base, flags=re.IGNORECASE)
    base = re.sub(r"_[12][0-9]{13}(?=_|$)", "", base)
    base = re.sub(r"_[12][0-9]{7}(?=_|$)", "", base)

    return base.strip("_") or nifti_stem(path)


def first_present(meta: Dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = meta.get(key)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            if value:
                return ", ".join(str(v) for v in value)
        else:
            txt = str(value).strip()
            if txt:
                return txt
    return ""


def infer_image_type(name: str, meta: Dict[str, Any]) -> Tuple[str, str]:
    """
    Infer image contrast/type and provide a short plain-English description.
    These rules are not a replacement for formal protocol documentation.
    """
    src = " ".join(
        str(x) for x in [
            name,
            meta.get("ProtocolName", ""),
            meta.get("SequenceName", ""),
            meta.get("SeriesDescription", ""),
            meta.get("ImageType", ""),
        ]
    ).lower()

    # Specific/special cases first.
    if "roi" in src:
        return (
            "ROI / mask / derived image",
            "Likely a region-of-interest or derived image. Treat separately from raw anatomical images.",
        )
    if "scout" in src or "localizer" in src:
        return (
            "Scout / localizer",
            "Low-resolution planning image used for positioning subsequent acquisitions, not usually used for quantitative analysis.",
        )
    if "b1map" in src or "b1 map" in src or "b1_map" in src:
        return (
            "B1 map / transmit field map",
            "Estimates transmit RF field variation. Useful for assessing flip-angle non-uniformity and sequence calibration.",
        )
    if "swi" in src or "_ph" in src or " phase" in src or "phasediff" in src:
        if "_ph" in src or " phase" in src:
            return (
                "SWI phase / susceptibility-related phase",
                "Phase-sensitive susceptibility-weighted acquisition. Useful for susceptibility effects, field variation, and local tissue/structure contrast.",
            )
        return (
            "SWI / susceptibility-weighted image",
            "Susceptibility-weighted acquisition emphasizing magnetic susceptibility differences and fine internal structure.",
        )
    if "dixon" in src or "vibe" in src:
        return (
            "T1w Dixon/VIBE-like gradient echo",
            "3D gradient-echo acquisition. Dixon/VIBE protocols can separate water/fat-like components when acquired/reconstructed accordingly.",
        )
    if "mp2rage" in src:
        return (
            "T1w MP2RAGE-like anatomical image",
            "T1-weighted 3D acquisition designed for high-resolution anatomical contrast and reduced bias from receive/transmit field variation.",
        )

    # General contrast rules.
    if re.search(r"(^|[_\s-])pd([_\s-]|$)", src) or "proton" in src:
        return (
            "PDw / proton-density weighted",
            "Emphasizes proton-density-like contrast with reduced T1/T2 weighting compared with dedicated T1w or T2w images.",
        )
    if re.search(r"(^|[_\s-])t2([_\s-]|$)", src) or "t2w" in src:
        return (
            "T2w",
            "T2-weighted acquisition. Highlights differences in transverse relaxation and water-like signal behaviour.",
        )
    if re.search(r"(^|[_\s-])t1([_\s-]|$)", src) or "t1w" in src:
        return (
            "T1w",
            "T1-weighted acquisition. Highlights longitudinal relaxation-related anatomical contrast.",
        )
    if "se_mc" in src or "spin echo" in src or "tse" in src:
        return (
            "Spin-echo / turbo-spin-echo family",
            "Spin-echo based acquisition. Depending on TE/TR it can produce T1w, T2w, PDw, or multi-echo contrast.",
        )
    if "fl3d" in src or "spcr" in src or "gre" in src:
        return (
            "3D gradient-echo family",
            "Gradient-echo acquisition. Contrast depends strongly on TR, TE, flip angle, and reconstruction.",
        )

    return (
        "Unknown / unclassified",
        "The script could not confidently classify this image from filename/JSON metadata alone. Review manually.",
    )


def infer_acquisition_dimensionality(
    shape: Tuple[int, ...], voxel_sizes: Tuple[float, float, float], meta: Dict[str, Any]
) -> str:
    mra = first_present(meta, ["MRAcquisitionType", "AcquisitionType"])
    if mra:
        val = mra.upper()
        if "3D" in val:
            return "3D acquisition, from JSON"
        if "2D" in val:
            return "2D acquisition, from JSON"

    # Heuristic fallback.
    spatial = shape[:3] if len(shape) >= 3 else tuple(list(shape) + [1] * (3 - len(shape)))
    z = spatial[2]
    vz = voxel_sizes[2]
    vxy = np.nanmedian(voxel_sizes[:2])

    if z <= 1:
        return "2D or single-slice image, inferred from NIfTI shape"
    if np.isfinite(vz) and np.isfinite(vxy) and vz > 2.5 * vxy:
        return "Likely 2D multi-slice, inferred from thick through-plane spacing"
    return "Likely 3D volume, inferred from NIfTI shape/voxel sizes"


# -----------------------------
# Image loading and representative slices
# -----------------------------

def safe_float_tuple(values: Iterable[Any], n: int = 3) -> Tuple[float, ...]:
    out: List[float] = []
    for v in values:
        try:
            out.append(float(v))
        except Exception:
            out.append(math.nan)
        if len(out) >= n:
            break
    while len(out) < n:
        out.append(math.nan)
    return tuple(out)


def spatial_shape_from_shape(shape: Tuple[int, ...]) -> Tuple[int, int, int]:
    if len(shape) >= 3:
        return int(shape[0]), int(shape[1]), int(shape[2])
    if len(shape) == 2:
        return int(shape[0]), int(shape[1]), 1
    if len(shape) == 1:
        return int(shape[0]), 1, 1
    return 1, 1, 1


def load_slice(img: nib.Nifti1Image, axis: int, index: int) -> np.ndarray:
    """Load one 2D spatial slice. Extra dimensions are fixed at index 0."""
    shape = img.shape
    ndim = len(shape)
    slicer: List[Any] = []
    for dim in range(ndim):
        if dim < 3:
            slicer.append(slice(None))
        else:
            slicer.append(0)
    slicer[axis] = int(index)
    arr = np.asanyarray(img.dataobj[tuple(slicer)])

    # Make sure the result is 2D.
    arr = np.squeeze(arr)
    if arr.ndim > 2:
        arr = arr[..., 0]
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.ndim == 0:
        arr = np.array([[float(arr)]])
    return np.asarray(arr, dtype=np.float32)


def robust_contrast_score(arr: np.ndarray) -> float:
    """Score a slice for display usefulness: foreground area and contrast."""
    finite = arr[np.isfinite(arr)]
    if finite.size < 16:
        return 0.0
    p1, p50, p99 = np.percentile(finite, [1, 50, 99])
    contrast = float(p99 - p1)
    if not np.isfinite(contrast) or contrast <= 0:
        return 0.0

    # MRI background is usually low. This works well for object-in-air scans.
    threshold = p1 + 0.05 * contrast
    foreground_fraction = float(np.mean(finite > threshold))
    variance = float(np.nanvar(np.clip(arr, p1, p99)))

    return math.log1p(variance) + 2.0 * foreground_fraction + math.log1p(contrast)


def choose_slice_index(img: nib.Nifti1Image, axis: int, samples: int = 25) -> int:
    """
    Choose a representative slice.

    The default is not simply the middle slice. It samples across the axis and
    picks a high-contrast, high-foreground slice. This usually gives a more
    useful cucumber cross-section when the object is off-centre.
    """
    spatial = spatial_shape_from_shape(tuple(img.shape))
    n = spatial[axis]
    if n <= 1:
        return 0

    # Avoid extreme edge slices unless the volume is very small.
    lo = max(0, int(round(0.08 * (n - 1))))
    hi = min(n - 1, int(round(0.92 * (n - 1))))
    if hi < lo:
        lo, hi = 0, n - 1

    candidate_indices = np.linspace(lo, hi, num=min(samples, hi - lo + 1))
    candidate_indices = sorted(set(int(round(x)) for x in candidate_indices))

    best_idx = n // 2
    best_score = -1.0
    for idx in candidate_indices:
        try:
            arr = load_slice(img, axis, idx)
            score = robust_contrast_score(arr)
        except Exception:
            score = 0.0
        if score > best_score:
            best_idx = idx
            best_score = score

    return int(best_idx)


def display_ready_slice(arr: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Rotate and window one slice for grayscale display."""
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr), 0.0, 1.0

    vmin, vmax = np.percentile(finite, [1, 99.5])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.min(finite)), float(np.max(finite))
    if vmax <= vmin:
        vmax = vmin + 1.0

    arr = np.clip(arr, vmin, vmax)
    # rot90 gives a more conventional display orientation for many NIfTI arrays.
    arr = np.rot90(arr)
    return arr, float(vmin), float(vmax)


def make_slice_panel(
    img: nib.Nifti1Image,
    out_png: Path,
    title: str,
    max_pixels: int = 1800,
) -> Tuple[int, int, int]:
    """Create a PNG panel with sagittal/coronal/axial representative slices."""
    slice_info: List[Tuple[str, int, np.ndarray]] = []
    for axis, label in [(0, "Sagittal"), (1, "Coronal"), (2, "Axial")]:
        idx = choose_slice_index(img, axis)
        arr = load_slice(img, axis, idx)
        arr, _, _ = display_ready_slice(arr)
        slice_info.append((label, idx, arr))

    fig_w, fig_h = 8.2, 2.85
    fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h), dpi=180)
    fig.suptitle(title[:120], fontsize=9)

    for ax, (label, idx, arr) in zip(axes, slice_info):
        ax.imshow(arr, cmap="gray", interpolation="nearest")
        ax.set_title(f"{label} slice {idx}", fontsize=8)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return tuple(idx for _, idx, _ in slice_info)  # type: ignore[return-value]


# -----------------------------
# Metadata extraction
# -----------------------------

def extract_entry(nii_path: Path, input_dir: Path, temp_dir: Path) -> NiftiReportEntry:
    json_path = find_sidecar_json(nii_path)
    meta = load_json(json_path)
    rel_path = str(nii_path.relative_to(input_dir))

    entry = NiftiReportEntry(
        nii_path=nii_path,
        json_path=json_path,
        rel_path=rel_path,
        json_meta=meta,
    )

    if json_path is None:
        entry.warnings.append("No JSON sidecar with identical basename was found.")
    elif not meta:
        entry.warnings.append("JSON sidecar exists but could not be read or was empty.")

    try:
        img = nib.load(str(nii_path))
        hdr = img.header

        entry.shape = tuple(int(x) for x in img.shape)
        entry.spatial_shape = spatial_shape_from_shape(entry.shape)
        zooms = safe_float_tuple(hdr.get_zooms(), 3)
        entry.voxel_sizes_mm = zooms  # type: ignore[assignment]
        if all(np.isfinite(zooms)):
            entry.voxel_volume_mm3 = float(abs(zooms[0] * zooms[1] * zooms[2]))
        entry.dtype = str(hdr.get_data_dtype())
        if len(entry.shape) > 3:
            entry.n_volumes_or_components = int(np.prod(entry.shape[3:]))

        try:
            entry.affine_det = float(np.linalg.det(img.affine[:3, :3]))
        except Exception:
            entry.affine_det = math.nan

        seq_from_meta = first_present(
            meta,
            [
                "SequenceName",
                "ProtocolName",
                "SeriesDescription",
                "PulseSequenceDetails",
                "ScanningSequence",
            ],
        )
        proto_from_meta = first_present(meta, ["ProtocolName", "SeriesDescription"])
        inferred_name = clean_name_from_file(nii_path)

        entry.sequence_name = seq_from_meta or inferred_name
        entry.protocol_name = proto_from_meta or inferred_name
        entry.image_type, entry.sequence_description = infer_image_type(inferred_name, meta)
        entry.acquisition_dimensionality = infer_acquisition_dimensionality(
            entry.shape, entry.voxel_sizes_mm, meta
        )

        safe_png_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", nifti_stem(nii_path)) + ".png"
        entry.out_png = temp_dir / safe_png_name
        make_slice_panel(img, entry.out_png, title=inferred_name)

    except Exception as exc:
        entry.warnings.append(f"Could not load/render NIfTI: {exc}")

    return entry


# -----------------------------
# PDF generation
# -----------------------------

def para(text: Any, style: ParagraphStyle) -> Paragraph:
    # ReportLab Paragraph interprets some XML. Escape critical chars lightly.
    txt = str(text)
    txt = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    txt = txt.replace("\n", "<br/>")
    return Paragraph(txt, style)


def fmt_mm_tuple(vals: Tuple[float, float, float]) -> str:
    if not vals or any(not np.isfinite(v) for v in vals):
        return "Unknown"
    return f"{vals[0]:.4g} x {vals[1]:.4g} x {vals[2]:.4g} mm"


def fmt_shape(shape: Tuple[int, ...]) -> str:
    return " x ".join(str(x) for x in shape) if shape else "Unknown"


def important_json_fields(meta: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "Manufacturer",
        "ManufacturersModelName",
        "MagneticFieldStrength",
        "ReceiveCoilName",
        "ProtocolName",
        "SequenceName",
        "SeriesDescription",
        "ScanningSequence",
        "SequenceVariant",
        "MRAcquisitionType",
        "ImageType",
        "RepetitionTime",
        "EchoTime",
        "InversionTime",
        "FlipAngle",
        "EffectiveEchoSpacing",
        "TotalReadoutTime",
    ]
    return {k: meta[k] for k in keys if k in meta}


def add_entry_page(
    story: List[Any],
    entry: NiftiReportEntry,
    styles: Dict[str, ParagraphStyle],
    page_width: float,
) -> None:
    title = Path(entry.rel_path).name
    story.append(para(title, styles["TitleSmall"]))
    story.append(para(f"Relative path: {entry.rel_path}", styles["Small"]))
    story.append(Spacer(1, 3 * mm))

    rows = [
        ["Sequence/protocol", entry.sequence_name],
        ["Protocol name", entry.protocol_name],
        ["Likely image type", entry.image_type],
        ["2D/3D", entry.acquisition_dimensionality],
        ["What it does", entry.sequence_description],
        ["Image dimensions", fmt_shape(entry.shape)],
        ["Spatial dimensions", fmt_shape(entry.spatial_shape)],
        ["Voxel resolution", fmt_mm_tuple(entry.voxel_sizes_mm)],
        ["Voxel volume", "Unknown" if not np.isfinite(entry.voxel_volume_mm3) else f"{entry.voxel_volume_mm3:.5g} mm3"],
        ["Data type", entry.dtype],
        ["Extra volumes/components", entry.n_volumes_or_components],
        ["JSON sidecar", str(entry.json_path.name) if entry.json_path else "Missing"],
    ]

    table_data = [[para(a, styles["TableKey"]), para(b, styles["TableVal"])] for a, b in rows]
    table = Table(table_data, colWidths=[3.8 * cm, page_width - 3.8 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 4 * mm))

    if entry.out_png and entry.out_png.exists():
        img = Image(str(entry.out_png))
        max_w = page_width
        max_h = 7.0 * cm
        scale = min(max_w / img.imageWidth, max_h / img.imageHeight)
        img.drawWidth = img.imageWidth * scale
        img.drawHeight = img.imageHeight * scale
        story.append(img)
        story.append(Spacer(1, 2 * mm))
        story.append(para("Representative automatically selected slices: sagittal, coronal, axial.", styles["Caption"]))
    else:
        story.append(para("Slice preview could not be generated.", styles["Warning"]))

    selected_json = important_json_fields(entry.json_meta)
    if selected_json:
        story.append(Spacer(1, 3 * mm))
        story.append(para("Selected JSON metadata", styles["HeadingSmall"]))
        meta_rows = []
        for key, value in selected_json.items():
            if isinstance(value, (list, tuple)):
                value = ", ".join(str(v) for v in value)
            meta_rows.append([para(key, styles["TableKey"]), para(value, styles["TableValSmall"])])
        meta_table = Table(meta_rows, colWidths=[4.2 * cm, page_width - 4.2 * cm])
        meta_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        story.append(meta_table)

    if entry.warnings:
        story.append(Spacer(1, 3 * mm))
        for w in entry.warnings:
            story.append(para(f"Warning: {w}", styles["Warning"]))

    story.append(PageBreak())


def add_top_resolution_page(
    story: List[Any],
    entries: List[NiftiReportEntry],
    styles: Dict[str, ParagraphStyle],
    page_width: float,
    top_n: int,
) -> None:
    story.append(para(f"Top {top_n} highest-resolution images", styles["TitleSmall"]))
    story.append(
        para(
            "Ranking is by smallest voxel volume in mm3. This is usually a useful first-pass definition of spatial resolution, "
            "but anisotropic voxels should still be reviewed manually.",
            styles["Body"],
        )
    )
    story.append(Spacer(1, 4 * mm))

    valid = [e for e in entries if np.isfinite(e.voxel_volume_mm3) and e.voxel_volume_mm3 > 0]
    valid.sort(key=lambda e: (e.voxel_volume_mm3, max(e.voxel_sizes_mm)))
    valid = valid[:top_n]

    header = ["Rank", "Image", "Type", "Voxel size", "Voxel volume", "Dimensions"]
    table_data: List[List[Any]] = [[para(h, styles["TableHeader"]) for h in header]]
    for i, e in enumerate(valid, 1):
        table_data.append(
            [
                para(i, styles["TableValSmall"]),
                para(Path(e.rel_path).name, styles["TableValSmall"]),
                para(e.image_type, styles["TableValSmall"]),
                para(fmt_mm_tuple(e.voxel_sizes_mm), styles["TableValSmall"]),
                para(f"{e.voxel_volume_mm3:.5g}", styles["TableValSmall"]),
                para(fmt_shape(e.shape), styles["TableValSmall"]),
            ]
        )

    if len(table_data) == 1:
        story.append(para("No valid voxel-size information found.", styles["Warning"]))
        return

    col_widths = [1.0 * cm, 6.0 * cm, 3.2 * cm, 3.0 * cm, 2.3 * cm, page_width - 15.5 * cm]
    table = Table(table_data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(table)


def build_pdf(
    entries: List[NiftiReportEntry],
    output_pdf: Path,
    input_dir: Path,
    top_n: int = 10,
    landscape_pages: bool = False,
) -> None:
    page_size = landscape(A4) if landscape_pages else portrait(A4)
    margin = 1.3 * cm
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=page_size,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
        title="NIfTI MRI sequence report",
        author="p01_make_nifti_pdf_report.py",
    )

    base_styles = getSampleStyleSheet()
    styles: Dict[str, ParagraphStyle] = {
        "Title": ParagraphStyle(
            "Title",
            parent=base_styles["Title"],
            fontSize=18,
            leading=22,
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "TitleSmall": ParagraphStyle(
            "TitleSmall",
            parent=base_styles["Heading1"],
            fontSize=13,
            leading=16,
            spaceAfter=4,
        ),
        "HeadingSmall": ParagraphStyle(
            "HeadingSmall",
            parent=base_styles["Heading2"],
            fontSize=10,
            leading=12,
            spaceAfter=3,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base_styles["BodyText"],
            fontSize=9,
            leading=12,
        ),
        "Small": ParagraphStyle(
            "Small",
            parent=base_styles["BodyText"],
            fontSize=7.5,
            leading=9,
        ),
        "Caption": ParagraphStyle(
            "Caption",
            parent=base_styles["BodyText"],
            fontSize=7.5,
            leading=9,
            alignment=TA_CENTER,
            textColor=colors.dimgray,
        ),
        "Warning": ParagraphStyle(
            "Warning",
            parent=base_styles["BodyText"],
            fontSize=8,
            leading=10,
            textColor=colors.darkred,
        ),
        "TableKey": ParagraphStyle(
            "TableKey",
            parent=base_styles["BodyText"],
            fontSize=8,
            leading=9.5,
            fontName="Helvetica-Bold",
        ),
        "TableVal": ParagraphStyle(
            "TableVal",
            parent=base_styles["BodyText"],
            fontSize=8,
            leading=9.5,
        ),
        "TableValSmall": ParagraphStyle(
            "TableValSmall",
            parent=base_styles["BodyText"],
            fontSize=7,
            leading=8.5,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            parent=base_styles["BodyText"],
            fontSize=7.2,
            leading=8.5,
            fontName="Helvetica-Bold",
        ),
    }

    page_width = page_size[0] - 2 * margin
    story: List[Any] = []

    story.append(para("NIfTI MRI sequence report", styles["Title"]))
    story.append(para(f"Input folder: {input_dir}", styles["Body"]))
    story.append(para(f"Number of NIfTI files: {len(entries)}", styles["Body"]))
    story.append(Spacer(1, 4 * mm))
    story.append(
        para(
            "The image-type labels and sequence explanations are heuristic, based on JSON sidecars and filenames. "
            "They are useful for triage/QC, but formal BIDS conversion should still use confirmed protocol knowledge.",
            styles["Body"],
        )
    )
    story.append(PageBreak())

    for entry in entries:
        add_entry_page(story, entry, styles, page_width)

    add_top_resolution_page(story, entries, styles, page_width, top_n=top_n)

    doc.build(story)


# -----------------------------
# Optional TSV summary
# -----------------------------

def write_tsv(entries: List[NiftiReportEntry], out_tsv: Path) -> None:
    fields = [
        "relative_path",
        "json_sidecar",
        "sequence_name",
        "protocol_name",
        "image_type",
        "acquisition_dimensionality",
        "shape",
        "spatial_shape",
        "voxel_size_mm",
        "voxel_volume_mm3",
        "dtype",
        "warnings",
    ]
    with out_tsv.open("w", encoding="utf-8", newline="") as f:
        f.write("\t".join(fields) + "\n")
        for e in entries:
            vals = [
                e.rel_path,
                str(e.json_path.name) if e.json_path else "",
                e.sequence_name,
                e.protocol_name,
                e.image_type,
                e.acquisition_dimensionality,
                fmt_shape(e.shape),
                fmt_shape(e.spatial_shape),
                fmt_mm_tuple(e.voxel_sizes_mm),
                "" if not np.isfinite(e.voxel_volume_mm3) else f"{e.voxel_volume_mm3:.8g}",
                e.dtype,
                " | ".join(e.warnings),
            ]
            vals = [str(v).replace("\t", " ").replace("\n", " ") for v in vals]
            f.write("\t".join(vals) + "\n")


# -----------------------------
# Command line interface
# -----------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a PDF report summarising NIfTI images, JSON metadata, and representative slices.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=Path,
        help="Input folder to search recursively. This can be your flat output folder or BIDS-like output folder.",
    )
    parser.add_argument(
        "--output-pdf",
        "-o",
        required=True,
        type=Path,
        help="Output PDF report path.",
    )
    parser.add_argument(
        "--summary-tsv",
        type=Path,
        default=None,
        help="Optional TSV metadata summary output. If omitted, it is written next to the PDF.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of highest-resolution images to list on the final summary page.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Process at most this many NIfTI files. Use 0 for all files. Useful for testing.",
    )
    parser.add_argument(
        "--landscape",
        action="store_true",
        help="Use landscape A4 pages. Portrait is usually fine; landscape gives more table width.",
    )
    parser.add_argument(
        "--keep-slice-pngs",
        action="store_true",
        help="Keep temporary slice PNGs in a folder next to the PDF for debugging.",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Only check discovery/dependencies and print the first few files. Do not create the PDF.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    print(f"Starting p01_make_nifti_pdf_report.py version {SCRIPT_VERSION}", flush=True)
    print(f"Python executable: {sys.executable}", flush=True)
    import_dependencies()
    print("Dependencies imported: numpy, nibabel, matplotlib, reportlab", flush=True)

    input_dir = args.input.expanduser().resolve()
    output_pdf = args.output_pdf.expanduser().resolve()

    print(f"Input folder: {input_dir}", flush=True)
    print(f"Output PDF:   {output_pdf}", flush=True)

    if not input_dir.exists() or not input_dir.is_dir():
        print(f"ERROR: input folder does not exist or is not a directory: {input_dir}", file=sys.stderr, flush=True)
        return 2

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    summary_tsv = args.summary_tsv
    if summary_tsv is None:
        summary_tsv = output_pdf.with_suffix(".summary.tsv")
    summary_tsv = summary_tsv.expanduser().resolve()
    summary_tsv.parent.mkdir(parents=True, exist_ok=True)

    all_nii_files = find_nifti_files(input_dir)
    print(f"NIfTI files found before --max-files: {len(all_nii_files)}", flush=True)

    if args.probe_only:
        print("Probe only: first 20 NIfTI files:", flush=True)
        for p in all_nii_files[:20]:
            print(f"  {p.relative_to(input_dir)}", flush=True)
        print("Probe complete. No PDF was created because --probe-only was used.", flush=True)
        return 0 if all_nii_files else 1

    nii_files = all_nii_files
    if args.max_files and args.max_files > 0:
        nii_files = nii_files[: args.max_files]
        print(f"NIfTI files selected after --max-files {args.max_files}: {len(nii_files)}", flush=True)
    else:
        print(f"NIfTI files selected: {len(nii_files)}", flush=True)

    if not nii_files:
        print(f"ERROR: no .nii or .nii.gz files found under: {input_dir}", file=sys.stderr, flush=True)
        return 1

    # Temporary folder for slice PNGs. Can be kept for debugging/QC.
    keep_dir = output_pdf.with_suffix("")
    keep_dir = keep_dir.parent / (keep_dir.name + "_slice_pngs")

    if args.keep_slice_pngs:
        temp_context = None
        temp_dir_path = keep_dir
        if temp_dir_path.exists():
            shutil.rmtree(temp_dir_path)
        temp_dir_path.mkdir(parents=True, exist_ok=True)
    else:
        temp_context = tempfile.TemporaryDirectory(prefix="nifti_pdf_slices_")
        temp_dir_path = Path(temp_context.name)

    entries: List[NiftiReportEntry] = []
    try:
        for idx, nii_path in enumerate(nii_files, 1):
            print(f"[{idx}/{len(nii_files)}] Reading {nii_path.relative_to(input_dir)}", flush=True)
            entry = extract_entry(nii_path, input_dir, temp_dir_path)
            entries.append(entry)

        write_tsv(entries, summary_tsv)
        build_pdf(
            entries=entries,
            output_pdf=output_pdf,
            input_dir=input_dir,
            top_n=max(1, args.top_n),
            landscape_pages=args.landscape,
        )

    finally:
        if temp_context is not None:
            temp_context.cleanup()

    # Final verification. This prevents silent success if ReportLab failed to write
    # for an unexpected reason or if the output path was not what the user intended.
    problems = []
    if not output_pdf.exists():
        problems.append(f"PDF was not created: {output_pdf}")
    elif output_pdf.stat().st_size == 0:
        problems.append(f"PDF exists but is empty: {output_pdf}")

    if not summary_tsv.exists():
        problems.append(f"TSV was not created: {summary_tsv}")
    elif summary_tsv.stat().st_size == 0:
        problems.append(f"TSV exists but is empty: {summary_tsv}")

    if problems:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr, flush=True)
        return 3

    print(f"\nPDF written: {output_pdf}", flush=True)
    print(f"PDF size:    {output_pdf.stat().st_size} bytes", flush=True)
    print(f"TSV written: {summary_tsv}", flush=True)
    print(f"TSV size:    {summary_tsv.stat().st_size} bytes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

