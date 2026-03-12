import pandas as pd
import numpy as np

# ════════════════════════════════════════════════════════════
# clean_data.py
# Merges CA DOJ Homicide (convic_data-4.csv) and National
# Registry of Exonerations (exon_data-4.csv).
# Excluded columns:
#   - weapon     : all exon rows = Unknown (data leakage)
#   - crime_type : all rows are Murder/Manslaughter (no variance)
# Output: combined_homicide_dataset.csv  (8 columns)
# ════════════════════════════════════════════════════════════

race_map = {
    '0': 'Unknown', 'X': 'Unknown',
    '1': 'White',   'W': 'White',
    '2': 'Hispanic','H': 'Hispanic',
    '3': 'Black',   'B': 'Black',
    '4': 'Native American', 'I': 'Native American',
    '5': 'Asian', '6': 'Asian', '7': 'Asian', '8': 'Asian',
    '9': 'Asian', 'A': 'Asian', 'C': 'Asian', 'D': 'Asian',
    'F': 'Asian', 'G': 'Asian', 'J': 'Asian', 'K': 'Asian',
    'L': 'Asian', 'P': 'Asian', 'S': 'Asian', 'U': 'Asian',
    'V': 'Asian', 'Z': 'Asian',
}
gender_map = {'0': 'Unknown', '1': 'Male', '2': 'Female'}
relationship_map = {
    '01': 'Spouse',       '02': 'Spouse',
    '03': 'Partner',      '04': 'Partner',
    '05': 'Parent',       '06': 'Parent',
    '07': 'Child',        '08': 'Child',
    '09': 'Sibling',      '10': 'Sibling',
    '11': 'In-law',       '12': 'Parent',      '13': 'Parent',
    '14': 'Child',        '15': 'Child',
    '16': 'Other Family',
    '20': 'Neighbor',
    '21': 'Acquaintance',
    '22': 'Partner',      '23': 'Partner',
    '24': 'Ex-Spouse',    '25': 'Ex-Spouse',
    '26': 'Employer',     '27': 'Employee',
    '28': 'Friend',
    '29': 'Acquaintance', '30': 'Acquaintance',
    '40': 'Stranger',
    '45': 'Gang Member',
    '50': 'Unknown',
}


def map_exon_race(r):
    if pd.isna(r): return 'Unknown'
    r = str(r).strip().lower()
    if 'white'    in r: return 'White'
    if 'black'    in r or 'african' in r: return 'Black'
    if 'hispanic' in r or 'latin'   in r: return 'Hispanic'
    if 'asian'    in r: return 'Asian'
    if 'native'   in r or 'indian'  in r: return 'Native American'
    return 'Unknown'

def map_exon_sex(s):
    if pd.isna(s): return 'Unknown'
    s = str(s).strip().lower()
    return 'Male' if s == 'male' else 'Female' if s == 'female' else 'Unknown'

def map_exon_relationship(r):
    if pd.isna(r) or str(r).strip() == '': return 'Unknown'
    r = str(r).strip()
    lut = {'SP': 'Spouse', 'CH': 'Child',  'PA': 'Parent',
           'SB': 'Sibling','AC': 'Acquaintance', 'ST': 'Stranger',
           'FR': 'Friend', 'NE': 'Neighbor','EM': 'Employer'}
    if r in lut: return lut[r]
    if 'REL' in r: return 'Other Family'
    if 'ST'  in r: return 'Stranger'
    if 'AC'  in r: return 'Acquaintance'
    if 'FR'  in r: return 'Friend'
    return 'Unknown'


def process_convic(path="convic_data-4.csv"):
    c = pd.read_csv(path, dtype=str, low_memory=False)
    c = c[c['Crm Stat'].isin(['1', '3'])].copy()
    c['victim_sex']        = c['V sex'].map(gender_map).fillna('Unknown')
    c['victim_race']       = c['V race'].map(race_map).fillna('Unknown')
    c['victim_age']        = pd.to_numeric(
                                c['V age'].replace({'BB': np.nan, 'NB': np.nan, '99': np.nan}),
                                errors='coerce')
    c['victim_age']        = c['victim_age'].where(c['victim_age'].between(0, 110))
    c['relationship_1']    = c['VO_1'].str.zfill(2).map(relationship_map).fillna('Unknown')
    c['crime_year']        = pd.to_numeric(c['Inc YR'], errors='coerce')
    c['multiple_victims']  = pd.to_numeric(c['Tot vic'],  errors='coerce').gt(1).astype(int)
    c['multiple_suspects'] = pd.to_numeric(c['Tot susp'], errors='coerce').gt(1).astype(int)
    out = c[['victim_sex', 'victim_race', 'victim_age',
             'relationship_1', 'crime_year',
             'multiple_victims', 'multiple_suspects']].copy()
    out['wrongful_conviction'] = 0
    return out


def process_exon(path="exon_data-4.csv"):
    e = pd.read_csv(path, dtype=str, low_memory=False)
    e = e[e['Worst Crime Display'].str.contains('Murder|Manslaughter',
                                                  case=False, na=False)].copy()
    e['victim_sex']        = e['Sex'].apply(map_exon_sex)
    e['victim_race']       = e['Race'].apply(map_exon_race)
    e['victim_age']        = pd.to_numeric(e['Age at Crime Years'], errors='coerce')
    e['victim_age']        = e['victim_age'].where(e['victim_age'].between(0, 110))
    rel_col = 'Closest Relation V→D'
    e['relationship_1']    = e[rel_col].apply(map_exon_relationship) \
                             if rel_col in e.columns else 'Unknown'
    e['crime_year']        = pd.to_numeric(e['Date of Crime Year'], errors='coerce')
    e['multiple_victims']  = pd.to_numeric(e['# Dead Vs'], errors='coerce').gt(1).astype(int) \
                             if '# Dead Vs' in e.columns else 0
    e['multiple_suspects'] = 0
    out = e[['victim_sex', 'victim_race', 'victim_age',
              'relationship_1', 'crime_year',
              'multiple_victims', 'multiple_suspects']].copy()
    out['wrongful_conviction'] = 1
    return out


if __name__ == "__main__":
    combined = pd.concat([process_convic(), process_exon()], ignore_index=True)
    combined = combined.replace({'nan': 'Unknown', 'NaN': 'Unknown'})
    combined.to_csv("combined_homicide_dataset.csv", index=False)
    print(f"Saved combined_homicide_dataset.csv")
    print(f"  Rows    : {len(combined):,}")
    print(f"  Columns : {list(combined.columns)}")
    print(f"  Label=0 : {(combined['wrongful_conviction']==0).sum():,}")
    print(f"  Label=1 : {(combined['wrongful_conviction']==1).sum():,}")
