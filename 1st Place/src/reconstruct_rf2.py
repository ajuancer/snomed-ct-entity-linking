from pathlib import Path
import pandas as pd


def full_to_snapshot(full_file: Path, out_file: Path, cutoff: str = "20251101") -> None:
    df = pd.read_csv(
        full_file,
        sep="\t",
        dtype=str,
        quoting=3,  # csv.QUOTE_NONE
    )
    df = df[df["effectiveTime"] <= cutoff].copy()
    df = df.sort_values(["id", "effectiveTime"]).drop_duplicates(
        subset=["id"], keep="last"
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, sep="\t", index=False, quoting=3)


if __name__ == "__main__":
    full_to_snapshot(
        # Path(
        #     "./data/raw/SnomedCT_InternationalRF2_PRODUCTION_20261001T120000Z/Full/Terminology/sct2_Concept_Full_INT_20261001.txt"
        # ),
        # Path(
        #     "./data/raw/SnomedCT_InternationalRF2_PRODUCTION_20261001T120000Z/Snapshot/Terminology/sct2_Concept_Snapshot_INT_20251101.txt"
        # ),
        # Path(
        #     "./data/raw/SnomedCT_InternationalRF2_PRODUCTION_20261001T120000Z/Full/Terminology/sct2_Description_Full-en_INT_20261001.txt"
        # ),
        # Path(
        #     "./data/raw/SnomedCT_InternationalRF2_PRODUCTION_20261001T120000Z/Snapshot/Terminology/sct2_Description_Snapshot-en_INT_20251101.txt"
        # ),
        Path(
            "./data/raw/SnomedCT_InternationalRF2_PRODUCTION_20261001T120000Z/Full/Terminology/sct2_Relationship_Full_INT_20261001.txt"
        ),
        Path(
            "./data/raw/SnomedCT_InternationalRF2_PRODUCTION_20261001T120000Z/Snapshot/Terminology/sct2_Relationship_Snapshot_INT_20251101.txt"
        ),
    )
