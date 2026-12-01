#!/usr/bin/env python3
"""Locate the per-model evaluation summaries."""

import glob
import os

def find_summaries(root, explicit=None):
    """Return a directory containing per-model summary JSON files."""
    tried = []
    cands = [explicit, "evaluation_summaries"] if explicit else ["evaluation_summaries"]
    for rel in cands:
        d = rel if os.path.isabs(rel) else os.path.join(root, rel)
        if glob.glob(os.path.join(d, "*", "*summary.json")):
            return d
        tried.append(d)
    raise SystemExit(
        "No per-model summaries found in:\n  " + "\n  ".join(tried)
        + "\nRun from the repository root or pass --summaries."
    )
