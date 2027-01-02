from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import snapshot_download

SNOMED_SYSTEMS = {
    "http://snomed.info/sct",
    "https://www.hl7.org/fhir/sid/sct",
    "urn:oid:2.16.840.1.113883.6.96",
}

data_directory = Path(__file__).parent.parent / "data"


def find_dataset_root(download_dir: Path) -> Path:
    """Locate the directory containing train/, val/, and test/ case folders."""
    candidates = [download_dir, download_dir / "medcase_structured"]
    for cand in candidates:
        if (cand / "train").is_dir() and (cand / "test").is_dir():
            return cand
    for child in download_dir.rglob("train"):
        if child.is_dir() and (child.parent / "test").is_dir():
            return child.parent
    raise FileNotFoundError(
        f"Could not locate train/ and test/ directories under {download_dir}"
    )


def extract_snomed_codings(
    obj: Any, resource_type: str | None = None
) -> list[dict[str, Any]]:
    """Recursively collect SNOMED coding entries from a FHIR R4 Bundle for auditing."""
    found: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        rt = obj.get("resourceType", resource_type)
        coding = obj.get("coding")
        if isinstance(coding, list):
            for c in coding:
                if isinstance(c, dict) and c.get("system") in SNOMED_SYSTEMS:
                    code = c.get("code")
                    if code and re.fullmatch(r"\d+", str(code).strip()):
                        found.append(
                            {
                                "resource_type": rt,
                                "snomed_code": int(str(code).strip()),
                                "display": c.get("display", ""),
                            }
                        )
        for v in obj.values():
            found.extend(extract_snomed_codings(v, rt))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(extract_snomed_codings(item, resource_type))
    return found


def collect_split_rows(
    dataset_root: Path, splits: tuple[str, ...] = ("train", "val", "test")
) -> tuple[pd.DataFrame, pd.DataFrame]:
    note_rows: list[dict[str, str]] = []
    fhir_rows: list[dict[str, Any]] = []

    for split in splits:
        split_dir = dataset_root / split
        if not split_dir.is_dir():
            continue

        for case_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            note_id = case_dir.name
            desc_files = sorted(case_dir.glob("*_input_description.txt"))
            diag_file = case_dir / "final_diagnosis.txt"
            bundle_files = sorted(case_dir.glob("*_bundle.json"))

            if not desc_files:
                continue

            text = desc_files[0].read_text(encoding="utf-8").strip()
            diagnosis = (
                diag_file.read_text(encoding="utf-8").strip()
                if diag_file.exists()
                else ""
            )

            note_rows.append(
                {
                    "split": split,
                    "note_id": note_id,
                    "text": text,
                    "final_diagnosis": diagnosis,
                }
            )

            if bundle_files:
                bundle = json.loads(bundle_files[0].read_text(encoding="utf-8"))
                for coding in extract_snomed_codings(bundle):
                    fhir_rows.append(
                        {
                            "split": split,
                            "note_id": note_id,
                            **coding,
                        }
                    )

    notes_df = pd.DataFrame(
        note_rows, columns=["split", "note_id", "text", "final_diagnosis"]
    )
    fhir_df = pd.DataFrame(
        fhir_rows,
        columns=["split", "note_id", "resource_type", "snomed_code", "display"],
    )
    return notes_df, fhir_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download MedCase-Structured and generate discharge.csv.gz, medcase_notes_all.csv, and medcase_fhir_snomed_refs.csv."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="system-technologies/MedCase-Structured",
    )

    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse an already-downloaded local snapshot in --download-dir.",
    )
    args = parser.parse_args()

    if not args.skip_download:
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=data_directory / "raw" / "medcase_structured_hf",
        )

    dataset_root = find_dataset_root(data_directory / "raw" / "medcase_structured_hf")
    notes_df, fhir_df = collect_split_rows(dataset_root)

    (data_directory / "raw").mkdir(parents=True, exist_ok=True)
    (data_directory / "interim").mkdir(parents=True, exist_ok=True)

    # All splits for inspection/evaluation
    all_out = data_directory / "interim" / "medcase_notes_all.csv"
    notes_df.to_csv(all_out, index=False)

    # Kiri-compatible discharge corpus for make-unigrams
    train_df = notes_df[notes_df["split"] == "train"][["note_id", "text"]].copy()
    discharge_out = data_directory / "raw" / "medcase_discharge.csv.gz"
    train_df.to_csv(discharge_out, index=False, compression="gzip")

    # Audit table of SNOMED codes found in FHIR bundles
    fhir_out = data_directory / "interim" / "medcase_fhir_snomed_refs.csv"
    fhir_df.drop_duplicates().to_csv(fhir_out, index=False)

    print(f"Dataset root: {dataset_root}")
    print(f"Counts by split: {notes_df['split'].value_counts().to_dict()}")
    print(f"Wrote {all_out} ({len(notes_df):,} rows)")
    print(f"Wrote {discharge_out} ({len(train_df):,} rows)")
    print(f"Wrote {fhir_out} ({len(fhir_df.drop_duplicates()):,} rows)")


if __name__ == "__main__":
    main()
