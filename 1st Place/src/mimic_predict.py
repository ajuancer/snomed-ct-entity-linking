# -*- coding: utf-8 -*-
"""
Created on Fri Feb 23 09:29:11 2024

@author: Yonatan
"""

import pickle
from pathlib import Path
import logging

import pandas as pd
from mimic_common import annotate_with_dict, common_headers, remove_overlaps
from mimic_postprocess_attributes import postprocess_annotations
from normalization import normalize_clinical_text
from tqdm import tqdm


logger = logging.getLogger(__name__)


data_directory = Path(__file__).parent.parent / "data"

import re

_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")


def _to_pseudo_lines_with_map(text: str) -> tuple[str, list[int]]:
    """
    Insert newlines after sentence boundaries for headerless prose while
    recording index_map[new_idx] = orig_idx so spans can be mapped back.
    """
    if not text:
        return "", []

    # If the note already looks like MIMIC section-header text, keep it as-is.
    if re.search(r"(?m)^[A-Za-z][A-Za-z /&-]{1,40}:\s*$", text):
        return text, list(range(len(text)))

    out_chars: list[str] = []
    index_map: list[int] = []
    last = 0

    for m in _SENT_BOUNDARY_RE.finditer(text):
        start, end = m.span()
        for i in range(last, start):
            out_chars.append(text[i])
            index_map.append(i)
        out_chars.append("\n")
        # Anchor the synthetic newline to the last character of the sentence.
        index_map.append(max(0, start - 1))
        last = end

    for i in range(last, len(text)):
        out_chars.append(text[i])
        index_map.append(i)

    return "".join(out_chars), index_map


def _remap_spans(df: pd.DataFrame, maps: dict[object, list[int]]) -> pd.DataFrame:
    if df.empty:
        return df

    remapped = df.copy()
    new_starts = []
    new_ends = []

    for row in remapped.itertuples(index=False):
        idx_map = maps.get(row.note_id)
        if not idx_map:
            new_starts.append(row.start)
            new_ends.append(row.end)
            continue

        s = max(0, min(int(row.start), len(idx_map) - 1))
        e = max(s, min(int(row.end) - 1, len(idx_map) - 1))
        orig_start = idx_map[s]
        orig_end = idx_map[e] + 1
        new_starts.append(orig_start)
        new_ends.append(max(orig_start, orig_end))

    remapped["start"] = new_starts
    remapped["end"] = new_ends
    return remapped


EMPTY_PRED_COLUMNS = ["note_id", "start", "end", "concept_id"]


def _frame_len(df) -> int:
    return 0 if df is None or getattr(df, "empty", True) else len(df)


def predict(texts, headers, d, submission, run_name, debug_funnel: bool = False, allow_missing_headers=True):
    pred = []
    raw_rows = 0
    non_empty_calls = 0

    if not submission:
        print("generating predictions")

    for i in tqdm(texts.index, disable=submission):
        res = annotate_with_dict(texts[i], d, headers, i, allow_missing_headers=allow_missing_headers)
        n = _frame_len(res)
        raw_rows += n
        if n > 0:
            non_empty_calls += 1
            pred.append(res)

    if debug_funnel:
        logger.info(
            "[FUNNEL %s] dict_entries=%d | non_empty_notes=%d/%d | raw_rows=%d",
            run_name,
            len(d) if isinstance(d, dict) else -1,
            non_empty_calls,
            len(texts),
            raw_rows,
        )

    if pred:
        pred = pd.concat(pred, ignore_index=True)
    else:
        pred = pd.DataFrame(columns=EMPTY_PRED_COLUMNS)

    if not submission:
        pred.to_csv(f"../debug/{run_name}_pred.csv", index=False)
    return pred


def join_predictions(predictions):
    non_empty = [df for df in predictions if df is not None and not df.empty]
    if not non_empty:
        return pd.DataFrame(columns=EMPTY_PRED_COLUMNS)

    combined = pd.concat(non_empty, ignore_index=True)
    no_overlaps = []
    for nid in combined["note_id"].unique():
        # Safe for arbitrary note_id strings (avoids pd.query quote issues)
        df = combined[combined["note_id"] == nid]
        no_overlaps.append(remove_overlaps(df))
    return (
        pd.concat(no_overlaps, ignore_index=True)
        if no_overlaps
        else pd.DataFrame(columns=EMPTY_PRED_COLUMNS)
    )


def get_case_sensitive_dict():
    csd = {
        (("other", "Pertinent Results:"), "K"): 312468003,
        ("any", "T"): 105723007,
        (("other", "Pertinent Results:"), "Mg"): 271285000,
        ("Physical Exam:", "RA"): 722742002,
        (("other", "Pertinent Results:"), "Plt"): 61928009,
        (("other", "Pertinent Results:"), "MR"): 48724000,
    }
    return csd


def get_abbr_dict(submission: bool):
    if submission:
        path = Path("assets") / "abbr_dict.pkl"
    else:
        path = data_directory / "interim" / "abbr_dict.pkl"
    with path.open("rb") as f:
        abbr_dict = pickle.load(f)
    return abbr_dict


def get_attr_file(submission):
    if submission:
        fn = "assets/term_extension.csv"
    else:
        fn = "../term_extension.csv"
    df = pd.read_csv(fn)
    return df


def _normalize_dict_keys(d: dict) -> dict:
    normalized = {}
    for k, v in d.items():
        if isinstance(k, tuple) and len(k) == 2 and isinstance(k[1], str):
            normalized[(k[0], normalize_clinical_text(k[1]))] = v
        else:
            normalized[k] = v
    return normalized


def make_predictions(
    texts,
    d,
    uc_dict,
    submission=False,
    run_name="default",
    non_mimic: bool = False,
    allow_missing_headers=True,
):
    assert isinstance(uc_dict, dict)

    raw_texts = texts.fillna("").astype(str)
    offset_maps: dict[object, list[int]] = {}

    if non_mimic:
        wrapped_texts = {}
        for idx, val in raw_texts.items():
            norm_val = normalize_clinical_text(val)
            wrapped, idx_map = _to_pseudo_lines_with_map(norm_val)
            wrapped_texts[idx] = wrapped
            offset_maps[idx] = idx_map
        texts_for_match = pd.Series(wrapped_texts, index=raw_texts.index)
        headers = []  # Avoid forcing MIMIC section headers on narrative prose
    else:
        texts_for_match = raw_texts.map(normalize_clinical_text)
        headers = [normalize_clinical_text(h).lower() for h in common_headers]

    texts_lc = texts_for_match.str.lower()

    d_norm = _normalize_dict_keys(d)

    # raw matcher counts
    pred_lc = predict(
        texts_lc, headers, d_norm, submission, run_name + "_lc", debug_funnel=True, allow_missing_headers=allow_missing_headers
    )
    pred_uc = predict(
        texts_for_match,
        [] if non_mimic else common_headers,
        uc_dict,
        submission,
        run_name + "_uc",
        debug_funnel=True,
        allow_missing_headers=allow_missing_headers
    )

    # post-overlap count
    pred = join_predictions((pred_lc, pred_uc))
    logger.info("[FUNNEL join_predictions] rows=%d", len(pred))

    if pred.empty:
        return pred

    # post-processing count
    att_df = get_attr_file(submission)
    pred = postprocess_annotations(texts_for_match, pred, att_df, submission)
    logger.info("[FUNNEL postprocess_annotations] rows=%d", len(pred))

    if non_mimic and not pred.empty:
        pred = _remap_spans(pred, offset_maps)

    return pred
