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


def model_features(frame, target):
    """Conservative chronological feature policy; verify timing on real curricula."""
    allowed = {
        'Midterm1': ['As:1', 'As:2', 'Qz:1', 'Qz:2'],
        'Midterm2': ['Midterm1', 'As:1', 'As:2', 'As:3', 'As:4',
                     'Qz:1', 'Qz:2', 'Qz:3', 'Qz:4'],
        'FinalExam': ['Midterm1', 'Midterm2'] + [
            c for c in frame.columns if re.fullmatch(r'(As|Qz):[1-9][0-9]*', str(c))],
    }
    return [c for c in allowed.get(target, []) if c in frame and frame[c].notna().any()]


def create_sample_data():
    """Create sample student performance data"""
    rng = np.random.default_rng(42)
    n_students = 254
    
    # Create sample data
    data = {
        'As:1': rng.uniform(0, 120, n_students),
        'As:2': rng.uniform(0, 100, n_students),
        'As:3': rng.uniform(0, 100, n_students),
        'As:4': rng.uniform(0, 80, n_students),
        'As:5': rng.uniform(0, 120, n_students),
        'As:6': rng.uniform(0, 100, n_students),
        'Qz:1': rng.uniform(0, 12, n_students),
        'Qz:2': rng.uniform(0, 12, n_students),
        'Qz:3': rng.uniform(0, 12, n_students),
        'Qz:4': rng.uniform(0, 12, n_students),
        'Qz:5': rng.uniform(0, 12, n_students),
        'Qz:6': rng.uniform(0, 12, n_students),
        'Qz:7': rng.uniform(0, 12, n_students),
        'Qz:8': rng.uniform(0, 12, n_students),
        'Midterm1': rng.uniform(0, 15, n_students),
        'Midterm2': rng.uniform(0, 15, n_students),
        'FinalExam': rng.uniform(0, 40, n_students),
        'Proj': rng.uniform(0, 20, n_students)
    }
    
    # Illustrative synthetic relationships (not calibrated to real students)
    df = pd.DataFrame(data)
    
    # Final exam correlated with assignments and midterms
    df['FinalExam'] = (df['As:1'] * 0.1 + df['As:2'] * 0.1 + df['As:3'] * 0.1 + 
                       df['Midterm1'] * 1.2 + df['Midterm2'] * 1.2 + 
                       rng.normal(0, 5, n_students))
    df['FinalExam'] = np.clip(df['FinalExam'], 0, 40)
    
    return df

