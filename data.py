"""Grade-table validation and privacy-preserving column selection."""
import re
import numpy as np
import pandas as pd

TARGETS = ('Midterm1', 'Midterm2', 'FinalExam')
ALIASES = {'S-I': 'Midterm1', 'S-II': 'Midterm2', 'Final': 'FinalExam'}


def clean_sheets(sheets):
    """Keep only aggregate exam and assessment marks; never retain identifiers."""
    frames = []
    for frame in sheets.values():
        if not len(frame.columns):
            continue
        first = pd.to_numeric(frame.iloc[:, 0], errors='coerce')
        current = frame.loc[first.notna()].copy().rename(columns=ALIASES)
        keep = [c for c in current.columns if c in (*TARGETS, 'Proj') or
                re.fullmatch(r'(As|Qz):[1-9][0-9]*', str(c))]
        if len(set(keep)) != len(keep):
            raise ValueError('Duplicate assessment columns after header normalization.')
        if keep:
            frames.append(current[keep].apply(pd.to_numeric, errors='coerce'))
    if not frames:
        raise ValueError('No assessment mark rows or recognized columns found.')
    result = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    if result.empty:
        raise ValueError('No valid marks found.')
    return result


def read_workbook(file):
    return clean_sheets(pd.read_excel(file, sheet_name=None, header=0))
