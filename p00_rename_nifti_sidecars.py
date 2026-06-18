#!/usr/bin/env python3
"""
Recursively collect NIfTI files and JSON sidecars from a top folder,
rename them, convert .nii -> .nii.gz, and write all paired outputs either into
one flat output folder or into a conservative BIDS-like directory tree.

Default output name pattern:
    sub-<SUBJECT>_<YYYYMMDDHHMMSS>_<remaining-original-name>.nii.gz
    sub-<SUBJECT>_<YYYYMMDDHHMMSS>_<remaining-original-name>.json

Example original:
    plugin1403981698_t1_mp2rage_sag_p3_0p6iso_20260602110752_9.nii

Example renamed:
    sub-AEP001_20260602110752_t1_mp2rage_sag_p3_0p6iso_9.nii.gz

BIDS directory mode:
    --bids-dirs writes files under:
        <out>/sub-<SUBJECT>/ses-<YYYYMMDDHHMMSS>/<datatype>/

    Datatype classification is conservative and filename-based. It is useful for
    organisation, but it does not guarantee full BIDS-validator compliance.

The script does not modify the original files.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


# Finds timestamps such as 20260602110752 in the filename.
# This assumes YYYYMMDDHHMMSS, beginning with 20xx.
DATETIME_RE = re.compile(r"(?P<dt>20\d{12})")

# Removes plugin IDs at the beginning, e.g.:
#   plugin1403981698_
#   plugin-277439028_
PLUGIN_PREFIX_RE = re.compile(r"^plugin-?\d+_?", re.IGNORECASE)

# ROI suffixes seen in the example tree: *_ROI1.nii without *_ROI1.json.
ROI_SUFFIX_RE = re.compile(r"_ROI\d+$", re.IGNORECASE)


@dataclass
class PlannedPair:
    source_nifti: Path
    source_json: Optional[Path]
    output_nifti: Path
    output_json: Optional[Path]
    status: str
    note: str = ""


def is_nifti(path: Path) -> bool:
    """Return True for .nii and .nii.gz files."""
    name = path.name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def nifti_stem(path: Path) -> str:
    """Return filename stem without .nii or .nii.gz."""
    name = path.name
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        return name[:-7]
    if lower.endswith(".nii"):
        return name[:-4]
    return path.stem


def json_stem(path: Path) -> str:
    """Return filename stem without .json."""
    if path.name.lower().endswith(".json"):
        return path.name[:-5]
    return path.stem


def path_is_relative_to(child: Path, parent: Path) -> bool:
    """Compatibility helper for Python <3.9."""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def safe_relative(path: Path, base_parent: Path) -> str:
    """
    Return a relative path starting with the top folder name.

    If top=/data/1.7.215 and path=/data/1.7.215/a/b.nii,
    this returns 1.7.215/a/b.nii.
    """
    try:
        return path.resolve().relative_to(base_parent.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def sanitize_filename_part(text: str, *, bids_like: bool = False) -> str:
    """
    Make a string safe for filenames.

    For the default mode, letters, numbers, underscores, hyphens and dots are kept.
    For BIDS-like names, hyphens/dots are converted more conservatively because
    BIDS entities use hyphens internally.
    """
    text = text.strip()

    if bids_like:
        # Keep it simple and conservative for BIDS-inspired flat names.
        text = re.sub(r"[^A-Za-z0-9_]+", "_", text)
    else:
        # Dots are allowed in most filesystems but are not ideal for BIDS.
        text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)

    text = re.sub(r"_+", "_", text)
    return text.strip("_-. ") or "unnamed"


def clean_subject_label(subject: str, *, bids_like: bool = False) -> str:
    """
    Accept either 'AEP001' or 'sub-AEP001' and return only the subject label.
    """
    subject = subject.strip()
    if subject.lower().startswith("sub-"):
        subject = subject[4:]

    if bids_like:
        # BIDS subject labels should be alphanumeric. This is intentionally strict.
        subject = re.sub(r"[^A-Za-z0-9]+", "", subject)
    else:
        subject = sanitize_filename_part(subject, bids_like=False)

    if not subject:
        raise ValueError("Subject label became empty after cleaning.")
    return subject


def parse_new_base_name(original_stem: str, subject: str, *, bids_like_names: bool = False) -> Tuple[Optional[str], str]:
    """
    Convert an original stem into a new output stem.

    Returns:
        (new_base_name, note)

    If no YYYYMMDDHHMMSS timestamp is found, new_base_name is None.
    """
    # 1) Remove plugin ID prefix.
    without_plugin = PLUGIN_PREFIX_RE.sub("", original_stem, count=1)
    without_plugin = without_plugin.strip("_-. ")

    # 2) Extract date/time.
    match = DATETIME_RE.search(without_plugin)
    if not match:
        return None, "SKIPPED: no YYYYMMDDHHMMSS timestamp found in filename"

    dt = match.group("dt")

    # 3) Put date/time immediately after sub-xxx.
    before_dt = without_plugin[: match.start()].strip("_-. ")
    after_dt = without_plugin[match.end() :].strip("_-. ")
    remaining = "_".join(x for x in [before_dt, after_dt] if x)
    remaining = sanitize_filename_part(remaining, bids_like=bids_like_names)

    if bids_like_names:
        # BIDS-inspired flat naming, not guaranteed to pass a BIDS validator.
        new_base = f"sub-{subject}_ses-{dt}_{remaining}"
    else:
        new_base = f"sub-{subject}_{dt}_{remaining}"

    return new_base, ""




def extract_datetime_from_stem(original_stem: str) -> Optional[str]:
    """Return the first YYYYMMDDHHMMSS timestamp found in a filename stem."""
    without_plugin = PLUGIN_PREFIX_RE.sub("", original_stem, count=1)
    match = DATETIME_RE.search(without_plugin)
    return match.group("dt") if match else None


def classify_bids_datatype(original_stem: str) -> str:
    """
    Classify a scan into a conservative BIDS-like datatype folder.

    This is intentionally filename-based and conservative. It is meant to
    organise exported data, not to guarantee strict BIDS compliance.

    Returns one of: anat, fmap, dwi, func, perf, extra_data.
    """
    name = PLUGIN_PREFIX_RE.sub("", original_stem, count=1).lower()

    # Derived or non-primary images. ROI files usually do not belong directly
    # in raw BIDS; keep them separate unless you later build a derivatives tree.
    if re.search(r"(^|_)roi\d*($|_)", name) or "scout" in name or "localizer" in name:
        return "extra_data"

    # Common BIDS datatypes. These rules can be extended for your protocols.
    if any(token in name for token in ["dwi", "dti", "diff", "diffusion"]):
        return "dwi"
    if any(token in name for token in ["bold", "fmri", "task", "rest"]):
        return "func"
    if any(token in name for token in ["asl", "perfusion", "pcasl", "cbf"]):
        return "perf"
    if any(token in name for token in ["b1map", "b0map", "fieldmap", "fmap", "gre_field", "se_field"]):
        return "fmap"

    # Most files in your example tree are structural/anatomical acquisitions.
    anat_tokens = [
        "t1", "t2", "pd", "mp2rage", "mprage", "spgr", "fl3d", "tse",
        "spcr", "vibe", "dixon", "swi", "mese", "se_mc", "flash",
    ]
    if any(token in name for token in anat_tokens):
        return "anat"

    return "extra_data"


def output_dir_for_item(
    root_output_dir: Path,
    *,
    subject: str,
    session_datetime: Optional[str],
    datatype: str,
    bids_dirs: bool,
) -> Path:
    """Return the destination directory for one NIfTI/JSON pair."""
    if not bids_dirs:
        return root_output_dir

    session = session_datetime or "unknownsession"
    return root_output_dir / f"sub-{subject}" / f"ses-{session}" / datatype

def find_files(top: Path, output_dir: Path) -> Tuple[List[Path], Dict[Tuple[Path, str], Path], List[Path]]:
    """
    Recursively find NIfTI and JSON files.

    If the output folder is inside the input tree, it is excluded so that
    re-running the script does not ingest its own outputs.
    """
    niftis: List[Path] = []
    jsons_by_dir_and_stem: Dict[Tuple[Path, str], Path] = {}
    all_jsons: List[Path] = []

    top = top.resolve()
    output_dir = output_dir.resolve()

    for path in top.rglob("*"):
        if not path.is_file():
            continue

        # Avoid recursively processing previously generated outputs.
        if path_is_relative_to(path, output_dir):
            continue

        lower = path.name.lower()
        if is_nifti(path):
            niftis.append(path)
        elif lower.endswith(".json"):
            key = (path.parent.resolve(), json_stem(path))
            jsons_by_dir_and_stem[key] = path
            all_jsons.append(path)

    niftis.sort(key=lambda p: p.as_posix())
    all_jsons.sort(key=lambda p: p.as_posix())
    return niftis, jsons_by_dir_and_stem, all_jsons


def find_matching_json(
    nifti_path: Path,
    jsons_by_dir_and_stem: Dict[Tuple[Path, str], Path],
    *,
    roi_json_fallback: bool = True,
) -> Tuple[Optional[Path], str]:
    """
    Find the sidecar JSON for a NIfTI.

    First tries exact basename match. For ROI files, e.g. *_ROI1.nii,
    optionally falls back to the non-ROI JSON in the same directory.
    """
    stem = nifti_stem(nifti_path)
    key = (nifti_path.parent.resolve(), stem)
    if key in jsons_by_dir_and_stem:
        return jsons_by_dir_and_stem[key], "exact JSON match"

    if roi_json_fallback:
        base_stem = ROI_SUFFIX_RE.sub("", stem)
        if base_stem != stem:
            key2 = (nifti_path.parent.resolve(), base_stem)
            if key2 in jsons_by_dir_and_stem:
                return jsons_by_dir_and_stem[key2], "ROI JSON fallback from non-ROI image"

    return None, "missing JSON sidecar"


def choose_unique_base(
    requested_base: str,
    output_dir: Path,
    planned_bases: Set[Tuple[Path, str]],
    *,
    on_collision: str,
    overwrite_existing: bool,
) -> Tuple[Optional[str], str]:
    """
    Choose a collision-safe output base stem.

    Existing files are considered collisions unless --overwrite is used.
    Same-run collisions are always avoided because otherwise two inputs would
    map to the same output pair.
    """
    def exists_for_base(base: str) -> bool:
        return (output_dir / f"{base}.nii.gz").exists() or (output_dir / f"{base}.json").exists()

    output_dir_key = output_dir.resolve()
    same_run_collision = (output_dir_key, requested_base) in planned_bases
    existing_collision = exists_for_base(requested_base) and not overwrite_existing

    if not same_run_collision and not existing_collision:
        planned_bases.add((output_dir_key, requested_base))
        return requested_base, ""

    if on_collision == "error":
        return None, "SKIPPED: output name collision"

    if on_collision == "skip":
        return None, "SKIPPED: output name collision"

    # Default: suffix duplicates, e.g. _dup-02.
    for idx in range(2, 10000):
        candidate = f"{requested_base}_dup-{idx:02d}"
        if (output_dir_key, candidate) in planned_bases:
            continue
        if exists_for_base(candidate) and not overwrite_existing:
            continue
        planned_bases.add((output_dir_key, candidate))
        return candidate, f"collision resolved by renaming to {candidate}"

    return None, "SKIPPED: too many output name collisions"


def copy_or_compress_nifti(source: Path, dest_niigz: Path, *, compresslevel: int = 6) -> None:
    """
    Write a .nii.gz output.

    - .nii.gz inputs are copied as-is.
    - .nii inputs are gzip-compressed byte-for-byte into .nii.gz.

    This is sufficient for standard single-file NIfTI. It preserves the original
    NIfTI payload and only changes the compression container.
    """
    if source.name.lower().endswith(".nii.gz"):
        shutil.copy2(source, dest_niigz)
        return

    with source.open("rb") as fin, gzip.open(dest_niigz, "wb", compresslevel=compresslevel) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)


def validate_nifti(path: Path) -> str:
    """
    Optionally validate a NIfTI using nibabel.

    This function imports nibabel only when requested.
    """
    try:
        import nibabel as nib  # type: ignore
    except ImportError as exc:
        raise RuntimeError("nibabel is not installed. Install with: pip install nibabel") from exc

    img = nib.load(str(path))
    shape = img.header.get_data_shape()
    dtype = img.header.get_data_dtype()
    return f"validated shape={shape}, dtype={dtype}"


def maybe_copy_json_with_metadata(source_json: Path, dest_json: Path, *, add_provenance: bool, source_nifti: Path) -> None:
    """
    Copy JSON sidecar. Optionally add a small provenance block.

    Default behavior is an exact copy. Provenance is useful, but it changes the
    JSON, so it is opt-in.
    """
    if not add_provenance:
        shutil.copy2(source_json, dest_json)
        return

    with source_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    data.setdefault("ConversionProvenance", {})
    data["ConversionProvenance"].update(
        {
            "OriginalNiftiFile": source_nifti.name,
            "OriginalJsonFile": source_json.name,
            "RenamingScript": "rename_nifti_sidecars.py",
        }
    )

    with dest_json.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def plan_outputs(args: argparse.Namespace) -> Tuple[List[PlannedPair], List[str], int, int]:
    """Create the full rename/copy plan before writing any image outputs."""
    top = args.top.resolve()
    out = args.out.resolve()
    bids_naming = args.bids_like_names or args.bids_dirs
    subject = clean_subject_label(args.subject, bids_like=bids_naming)

    niftis, jsons_by_dir_and_stem, all_jsons = find_files(top, out)
    planned: List[PlannedPair] = []
    warnings: List[str] = []
    planned_bases: Set[Tuple[Path, str]] = set()
    matched_jsons: Set[Path] = set()

    for nifti in niftis:
        original_stem = nifti_stem(nifti)
        session_datetime = extract_datetime_from_stem(original_stem)
        datatype = classify_bids_datatype(original_stem)
        dest_dir = output_dir_for_item(
            out,
            subject=subject,
            session_datetime=session_datetime,
            datatype=datatype,
            bids_dirs=args.bids_dirs,
        )
        new_base, note = parse_new_base_name(original_stem, subject, bids_like_names=bids_naming)

        if new_base is None:
            planned.append(
                PlannedPair(
                    source_nifti=nifti,
                    source_json=None,
                    output_nifti=out / "SKIPPED.nii.gz",
                    output_json=None,
                    status="SKIPPED_NO_DATE",
                    note=note,
                )
            )
            continue

        source_json, json_note = find_matching_json(
            nifti,
            jsons_by_dir_and_stem,
            roi_json_fallback=args.roi_json_fallback,
        )

        if source_json is None:
            planned.append(
                PlannedPair(
                    source_nifti=nifti,
                    source_json=None,
                    output_nifti=dest_dir / f"{new_base}.nii.gz",
                    output_json=None,
                    status="SKIPPED_MISSING_JSON",
                    note=json_note,
                )
            )
            warnings.append(f"Missing JSON sidecar for {nifti}")
            continue

        final_base, collision_note = choose_unique_base(
            new_base,
            dest_dir,
            planned_bases,
            on_collision=args.on_collision,
            overwrite_existing=args.overwrite,
        )

        if final_base is None:
            planned.append(
                PlannedPair(
                    source_nifti=nifti,
                    source_json=source_json,
                    output_nifti=dest_dir / f"{new_base}.nii.gz",
                    output_json=dest_dir / f"{new_base}.json",
                    status="SKIPPED_COLLISION",
                    note=collision_note,
                )
            )
            warnings.append(f"Collision for requested output base {new_base}")
            continue

        note_parts = [json_note]
        if collision_note:
            note_parts.append(collision_note)

        planned.append(
            PlannedPair(
                source_nifti=nifti,
                source_json=source_json,
                output_nifti=dest_dir / f"{final_base}.nii.gz",
                output_json=dest_dir / f"{final_base}.json",
                status="PLANNED",
                note="; ".join(note_parts),
            )
        )
        matched_jsons.add(source_json.resolve())

    orphan_json_count = sum(1 for j in all_jsons if j.resolve() not in matched_jsons)
    return planned, warnings, len(niftis), orphan_json_count


def write_log(log_path: Path, planned: Sequence[PlannedPair], top_parent: Path, output_parent: Path) -> None:
    """Write a TSV text log of source-to-output mapping."""
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(
            [
                "status",
                "source_nifti_relative",
                "source_json_relative",
                "renamed_nifti",
                "renamed_json",
                "note",
            ]
        )
        for item in planned:
            writer.writerow(
                [
                    item.status,
                    safe_relative(item.source_nifti, top_parent),
                    safe_relative(item.source_json, top_parent) if item.source_json else "",
                    safe_relative(item.output_nifti, output_parent) if item.status not in {"SKIPPED_NO_DATE"} else "",
                    safe_relative(item.output_json, output_parent) if item.output_json else "",
                    item.note,
                ]
            )


def write_summary(
    summary_path: Path,
    *,
    args: argparse.Namespace,
    planned: Sequence[PlannedPair],
    warnings: Sequence[str],
    total_niftis: int,
    orphan_json_count: int,
) -> None:
    """Write a human-readable summary text file."""
    copied = sum(1 for p in planned if p.status in {"COPIED", "DRY_RUN"})
    skipped = sum(1 for p in planned if p.status.startswith("SKIPPED"))
    roi_fallback = sum(1 for p in planned if "ROI JSON fallback" in p.note)

    with summary_path.open("w", encoding="utf-8") as f:
        f.write("NIfTI rename summary\n")
        f.write("====================\n")
        f.write(f"Top folder: {args.top}\n")
        f.write(f"Output folder: {args.out}\n")
        f.write(f"Subject label: {args.subject}\n")
        f.write(f"Dry run: {args.dry_run}\n")
        f.write(f"BIDS-like names: {args.bids_like_names}\n")
        f.write(f"BIDS directories: {args.bids_dirs}\n")
        f.write(f"Total NIfTI files found: {total_niftis}\n")
        f.write(f"Copied/planned pairs: {copied}\n")
        f.write(f"Skipped NIfTI files: {skipped}\n")
        f.write(f"ROI JSON fallbacks used: {roi_fallback}\n")
        f.write(f"JSON files not used as sidecars: {orphan_json_count}\n")
        f.write("\n")
        if warnings:
            f.write("Warnings\n")
            f.write("--------\n")
            for w in warnings:
                f.write(f"- {w}\n")


def execute_plan(args: argparse.Namespace, planned: List[PlannedPair]) -> None:
    """Copy/compress all planned image+JSON pairs."""
    args.out.mkdir(parents=True, exist_ok=True)

    for item in planned:
        if item.status != "PLANNED":
            continue

        if args.dry_run:
            item.status = "DRY_RUN"
            continue

        assert item.source_json is not None
        assert item.output_json is not None

        item.output_nifti.parent.mkdir(parents=True, exist_ok=True)

        if args.validate_nifti:
            # Validate source before writing. The output is also validated below.
            validation_note = validate_nifti(item.source_nifti)
            item.note = f"{item.note}; source {validation_note}" if item.note else f"source {validation_note}"

        copy_or_compress_nifti(item.source_nifti, item.output_nifti, compresslevel=args.compresslevel)
        maybe_copy_json_with_metadata(
            item.source_json,
            item.output_json,
            add_provenance=args.add_provenance,
            source_nifti=item.source_nifti,
        )

        if args.validate_nifti:
            validation_note = validate_nifti(item.output_nifti)
            item.note = f"{item.note}; output {validation_note}"

        item.status = "COPIED"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recursively rename paired NIfTI/JSON files and write .nii.gz outputs into a flat folder or conservative BIDS-like folders.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--top", required=True, type=Path, help="Top input folder, e.g. 1.7.215")
    parser.add_argument("--out", required=True, type=Path, help="Output folder, e.g. nifti")
    parser.add_argument("--subject", required=True, help="Subject label, e.g. AEP001 or sub-AEP001")
    parser.add_argument("--dry-run", action="store_true", help="Create logs only; do not write image/JSON outputs")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files")
    parser.add_argument(
        "--on-collision",
        choices=["suffix", "skip", "error"],
        default="suffix",
        help="What to do if two inputs produce the same output filename",
    )
    parser.add_argument(
        "--bids-like-names",
        action="store_true",
        help="Use flat BIDS-inspired names: sub-<id>_ses-<datetime>_<rest>.nii.gz",
    )
    parser.add_argument(
        "--bids-dirs",
        action="store_true",
        help=(
            "Write outputs into conservative BIDS-like directories: "
            "<out>/sub-<id>/ses-<datetime>/<datatype>/. "
            "This also enables BIDS-like filenames. Classification is filename-based "
            "and not guaranteed to be fully BIDS-validator compliant."
        ),
    )
    parser.add_argument(
        "--no-roi-json-fallback",
        dest="roi_json_fallback",
        action="store_false",
        help="Do not copy the non-ROI JSON sidecar for *_ROI<n>.nii files",
    )
    parser.set_defaults(roi_json_fallback=True)
    parser.add_argument(
        "--add-provenance",
        action="store_true",
        help="Add a small ConversionProvenance block to copied JSON sidecars",
    )
    parser.add_argument(
        "--validate-nifti",
        action="store_true",
        help="Validate source and output NIfTI files with nibabel; requires pip install nibabel",
    )
    parser.add_argument(
        "--compresslevel",
        type=int,
        choices=range(1, 10),
        default=6,
        metavar="1-9",
        help="gzip compression level for .nii -> .nii.gz",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    args.top = args.top.expanduser().resolve()
    args.out = args.out.expanduser().resolve()

    if not args.top.exists() or not args.top.is_dir():
        parser.error(f"--top is not an existing directory: {args.top}")

    try:
        planned, warnings, total_niftis, orphan_json_count = plan_outputs(args)
        execute_plan(args, planned)

        # Logs are written after execution so status becomes COPIED or DRY_RUN.
        args.out.mkdir(parents=True, exist_ok=True)
        log_path = args.out / "rename_log.tsv"
        summary_path = args.out / "rename_summary.txt"
        write_log(log_path, planned, args.top.parent, args.out.parent)
        write_summary(
            summary_path,
            args=args,
            planned=planned,
            warnings=warnings,
            total_niftis=total_niftis,
            orphan_json_count=orphan_json_count,
        )

    except Exception as exc:  # keep command-line errors readable
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    copied = sum(1 for p in planned if p.status in {"COPIED", "DRY_RUN"})
    skipped = sum(1 for p in planned if p.status.startswith("SKIPPED"))
    mode = "planned" if args.dry_run else "copied"
    print(f"Done: {copied} pairs {mode}; {skipped} NIfTI files skipped.")
    print(f"Log: {args.out / 'rename_log.tsv'}")
    print(f"Summary: {args.out / 'rename_summary.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

