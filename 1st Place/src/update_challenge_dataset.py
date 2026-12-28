import csv

ANNOTATIONS_CSV = "data/raw/train_annotations_v2.1.1.csv"
REFERENCE_CSV = "data/raw/train_annotations_v1.0.0.csv"
OUTPUT_CSV = "data/raw/train_annotations.csv"

COLUMNS_TO_KEEP = [
    "note_id",
    "start",
    "end",
    "concept_id",
]

INT_COLUMNS = ["start", "end"]


def filter_csv_by_note_id(
    annotations_path: str,
    reference_path: str,
    output_path: str,
    columns_to_keep: list[str],
    int_columns: list[str] | None = None,
) -> None:
    int_columns = int_columns or []

    with open(reference_path, mode="r", encoding="utf-8", newline="") as ref_file:
        valid_note_ids = {row["note_id"] for row in csv.DictReader(ref_file)}

    kept = 0
    removed_unmatched = 0
    removed_invalid_num = 0

    with (
        open(annotations_path, mode="r", encoding="utf-8", newline="") as in_file,
        open(output_path, mode="w", encoding="utf-8", newline="") as out_file,
    ):
        reader = csv.DictReader(in_file)
        fieldnames = reader.fieldnames or []

        required = set(columns_to_keep) | set(int_columns) | {"note_id"}
        missing = sorted(required - set(fieldnames))
        if missing:
            raise ValueError(f"Columns not found in {annotations_path}: {missing}")

        writer = csv.DictWriter(
            out_file,
            fieldnames=columns_to_keep,
            extrasaction="ignore",
        )
        writer.writeheader()

        for row in reader:
            if row["note_id"] not in valid_note_ids:
                removed_unmatched += 1
                continue

            try:
                for col in int_columns:
                    row[col] = int(float(row[col]))
            except (ValueError, TypeError, OverflowError):
                removed_invalid_num += 1
                continue

            writer.writerow(row)
            kept += 1

    print(
        f"Done. Kept {kept} rows, removed {removed_unmatched} unmatched, "
        f"removed {removed_invalid_num} with invalid numbers -> {output_path}"
    )


if __name__ == "__main__":
    filter_csv_by_note_id(
        ANNOTATIONS_CSV,
        REFERENCE_CSV,
        OUTPUT_CSV,
        COLUMNS_TO_KEEP,
        INT_COLUMNS,
    )
