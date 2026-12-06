"""Cohort from the labels sheet (breast_fastMRI_final.xlsx): classes, patient grouping, split checks.

Patient grouping: the column 'Repeated scans' is 0 for a single exam and 1..16 for the 16 patients
scanned twice; both exams of one patient get the same patient_id, so bootstrap and cross-validation
never put one patient on both sides.
"""
import pandas as pd

COLS = ['name', 'repeat', 'split', 'age', 'menopause', 'reason', 'status', 'malignant_type',
        'laterality', 'detection', 'biomarkers', 'grade', 'er', 'pr', 'her2']
STATUS = {0: 'negative', 1: 'malignant', 2: 'benign'}


def load_labels(path):
    df = pd.read_excel(path)
    if len(df.columns) != len(COLS):
        raise ValueError(f'expected {len(COLS)} columns, found {len(df.columns)}: check the sheet')
    raw_headers = list(df.columns)
    df.columns = COLS
    df['patient_id'] = [f'repeat{int(r):02d}' if r and r > 0 else n for n, r in zip(df.name, df.repeat)]
    df['label'] = df.status.map(STATUS)
    df.attrs['raw_headers'] = raw_headers
    return df


def counts(df):
    return pd.crosstab(df.label, df.split.map({0: 'train', 1: 'test'}), margins=True)


def split_leakage(df):
    """Repeat-exam patients whose two exams are in different official splits."""
    g = df[df.repeat > 0].groupby('patient_id')
    bad = g.split.nunique()
    return sorted(bad[bad > 1].index)


def one_exam_per_patient(df):
    """Primary-analysis rule (pre-specified, docs/decisions.md D3): keep the exam with the lower
    coded number for each patient."""
    return df.sort_values('name').groupby('patient_id', as_index=False).head(1)
