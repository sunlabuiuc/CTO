"""Registration-time features of a trial, from its ClinicalTrials.gov v2 record and the CTTI studies table.

Read: design (allocation, model, purpose, masking), arm groups and interventions, planned primary and secondary
outcomes, eligibility, conditions and keywords, description, sponsor and collaborators, and the MeSH terms
ClinicalTrials.gov derives for conditions and interventions. From the CTTI studies table: start and first-submitted
dates, number of arms, data monitoring committee, FDA-regulated drug, and sponsor class.

Never read: the results section, overall status, why stopped, completion dates, enrollment and locations. Records are
the current version, not the one first registered, and sponsors edit them after a trial ends, so sentences with words
that describe what happened later ("terminated", "enrollment was closed", "results", ...) are dropped from the free
text before it is used.
"""
import json
import os
import re
import time

import numpy as np
import pandas as pd

STUDY_COLUMNS = ['nct_id', 'start_date', 'study_first_submitted_date', 'number_of_arms', 'has_dmc',
                 'is_fda_regulated_drug', 'source_class', 'overall_status', 'why_stopped',
                 'results_first_submitted_date']
DATE_COLUMNS = ['start_date', 'study_first_submitted_date', 'results_first_submitted_date']

CATEGORIES = {
    'allocation': ['RANDOMIZED', 'NON_RANDOMIZED', 'NA'],
    'model': ['PARALLEL', 'SINGLE_GROUP', 'CROSSOVER', 'FACTORIAL', 'SEQUENTIAL'],
    'purpose': ['TREATMENT', 'PREVENTION', 'SUPPORTIVE_CARE', 'DIAGNOSTIC', 'BASIC_SCIENCE',
                'HEALTH_SERVICES_RESEARCH', 'OTHER'],
    'masking': ['NONE', 'SINGLE', 'DOUBLE', 'TRIPLE', 'QUADRUPLE'],
    'sex': ['ALL', 'FEMALE', 'MALE'],
}
NUMERIC = ['n_masked', 'n_armgroups', 'n_interventions', 'arm_placebo', 'arm_active', 'arm_sham', 'arm_noint',
           'arm_exp_n', 'n_primary', 'n_secondary', 'primary_tf_days', 'healthy', 'min_age', 'max_age', 'n_collab',
           'collab_industry', 'n_conditions']
INTERVENTION_TYPES = ['BIOLOGICAL', 'DRUG', 'DEVICE', 'PROCEDURE', 'RADIATION', 'BEHAVIORAL', 'OTHER',
                      'DIETARY_SUPPLEMENT']
SPONSOR_CLASSES = ['INDUSTRY', 'OTHER', 'NIH', 'OTHER_GOV', 'NETWORK']
TITLE_PATTERNS = {
    'placebo': 'placebo', 'random': 'randomi', 'open': 'open[- ]label', 'double': 'double[- ]blind',
    'extension': 'extension|long[- ]term', 'safety': 'safety', 'pk': 'pharmacokinetic|bioequivalence|bioavailability',
    'combo': r'\bcombination|\bplus\b', 'versus': r'\bvs\.?\b|versus|compared', 'healthy': 'healthy',
    'pilot': 'pilot|feasibility', 'region': r'japanese|chinese|korean|taiwan|indian|asian|china|japan|korea',
    'formulation': r'\bxr\b|\bsr\b|\ber\b|extended[- ]release|formulation|patch|depot|once[- ]daily',
    'noninf': 'non-?inferiority|equivalence', 'maint': 'maintenance', 'adjuvant': 'adjuvant',
    'pediatric': 'pediatric|paediatric|children',
}
TRUE_FALSE = {'t': 1.0, 'true': 1.0, 'f': 0.0, 'false': 0.0}
PHASE_NUMBER = {'I': 1, 'II': 2, 'III': 3}

POST_HOC = re.compile(
    r'terminat|stopped|halt|suspend|withdr[ae]w|closed|discontinu|prematur|early|accru|enrol+ed|'
    r'enrol+ment (was|is) (complete|closed)|recruit(ed|ment (was|is|has))|results|was completed|'
    r'has been completed|were (randomi[sz]ed|treated|included)|sponsor decision|business|futil|'
    r'interim analysis (showed|demonstrated)|lack of efficacy|no longer', re.I)
TEXT = ['primary_text', 'secondary_text', 'summary', 'keywords', 'conditions_txt', 'iv_names', 'cond_mesh', 'cond_anc',
        'iv_mesh', 'iv_anc', 'detailed', 'arm_desc', 'iv_desc', 'criteria', 'official_title', 'brief_title']
SANITIZED = ['primary_text', 'secondary_text', 'summary', 'detailed', 'arm_desc', 'iv_desc', 'keywords']


def sanitize(text):
    """Drop every sentence that has post-hoc vocabulary."""
    if not text:
        return ''
    sentences = re.split(r'(?<=[.;!?\n])\s+|\s\|\s', text)
    return ' '.join(s for s in sentences if not POST_HOC.search(s))


_DURATION_DAYS = {'day': 1, 'week': 7, 'month': 30.4, 'year': 365, 'hour': 1 / 24, 'minute': 1 / 1440}
_AGE_YEARS = {'year': 1, 'month': 1 / 12, 'week': 1 / 52, 'day': 1 / 365, 'hour': 1 / 8760, 'minute': 1 / 525600}


def timeframe_days(text):
    """Largest duration mentioned in an outcome's time frame, in days."""
    best = np.nan
    for m in re.finditer(r'(\d+(?:\.\d+)?)\s*(minute|hour|day|week|month|year)s?', str(text).lower()):
        v = float(m.group(1)) * _DURATION_DAYS[m.group(2)]
        best = v if np.isnan(best) else max(best, v)
    return best


def age_years(text):
    if not text:
        return np.nan
    m = re.match(r'([\d.]+)\s*(year|month|week|day|hour|minute)', text.lower())
    return float(m.group(1)) * _AGE_YEARS[m.group(2)] if m else np.nan


def parse_record(study):
    """One row of registration-time fields from a v2 study record."""
    p = study['protocolSection']
    derived = study.get('derivedSection', {})
    design = p.get('designModule', {}).get('designInfo', {})
    masking = design.get('maskingInfo', {})
    arms_module = p.get('armsInterventionsModule', {})
    arms = arms_module.get('armGroups', []) or []
    interventions = arms_module.get('interventions', []) or []
    outcomes = p.get('outcomesModule', {})
    primary = outcomes.get('primaryOutcomes', []) or []
    secondary = outcomes.get('secondaryOutcomes', []) or []
    eligibility = p.get('eligibilityModule', {})
    collaborators = p.get('sponsorCollaboratorsModule', {}).get('collaborators', []) or []
    description = p.get('descriptionModule', {})
    conditions = p.get('conditionsModule', {})
    arm_types = [a.get('type', '') for a in arms]

    def mesh(module, key):
        return ' ; '.join(m.get('term', '') for m in derived.get(module, {}).get(key, []) or [])

    return {
        'nct_id': p['identificationModule']['nctId'],
        'allocation': design.get('allocation', 'NA'), 'model': design.get('interventionModel', 'NA'),
        'purpose': design.get('primaryPurpose', 'NA'), 'masking': masking.get('masking', 'NA'),
        'n_masked': len(masking.get('whoMasked', []) or []),
        'n_armgroups': len(arms), 'n_interventions': len(interventions),
        'arm_placebo': float('PLACEBO_COMPARATOR' in arm_types), 'arm_active': float('ACTIVE_COMPARATOR' in arm_types),
        'arm_sham': float('SHAM_COMPARATOR' in arm_types), 'arm_noint': float('NO_INTERVENTION' in arm_types),
        'arm_exp_n': float(sum(t == 'EXPERIMENTAL' for t in arm_types)),
        'iv_types': ' '.join(sorted({i.get('type', '') for i in interventions})),
        'n_primary': len(primary), 'n_secondary': len(secondary),
        'primary_tf_days': max([timeframe_days(o.get('timeFrame', '')) for o in primary] + [-1.0]) if primary else np.nan,
        'primary_text': ' | '.join((o.get('measure', '') + ' ' + o.get('description', '')) for o in primary),
        'secondary_text': ' | '.join(o.get('measure', '') for o in secondary),
        'sex': eligibility.get('sex', 'NA'), 'healthy': float(bool(eligibility.get('healthyVolunteers', False))),
        'min_age': age_years(eligibility.get('minimumAge')), 'max_age': age_years(eligibility.get('maximumAge')),
        'n_collab': len(collaborators),
        'collab_industry': float(any(c.get('class') == 'INDUSTRY' for c in collaborators)),
        'summary': description.get('briefSummary', ''), 'detailed': description.get('detailedDescription', '')[:4000],
        'keywords': ' ; '.join(conditions.get('keywords', []) or []),
        'conditions_txt': ' ; '.join(conditions.get('conditions', []) or []),
        'iv_names': ' ; '.join(i.get('name', '') for i in interventions),
        'iv_desc': ' '.join(i.get('description', '') for i in interventions)[:3000],
        'arm_desc': ' '.join(a.get('description', '') for a in arms)[:3000],
        'cond_mesh': mesh('conditionBrowseModule', 'meshes'), 'cond_anc': mesh('conditionBrowseModule', 'ancestors'),
        'iv_mesh': mesh('interventionBrowseModule', 'meshes'), 'iv_anc': mesh('interventionBrowseModule', 'ancestors'),
        'criteria': eligibility.get('eligibilityCriteria', ''),
        'official_title': p['identificationModule'].get('officialTitle', ''),
        'brief_title': p['identificationModule'].get('briefTitle', ''),
        'n_conditions': len(conditions.get('conditions', []) or []),
    }


def load_records(paths):
    """Parsed records from JSONL files of v2 studies (one per line), indexed by nct_id. A trial in several files
    keeps its first record, in the order the files are given."""
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [parse_record(json.loads(line)) for line in f if line.strip()]
    df = pd.DataFrame(rows).drop_duplicates('nct_id').set_index('nct_id')
    return df


def record_ids(paths):
    """NCT IDs of the records in JSONL files of v2 studies."""
    ids = set()
    for path in paths:
        with open(path) as f:
            ids |= {json.loads(line)['protocolSection']['identificationModule']['nctId'] for line in f if line.strip()}
    return ids


def fetch_records(nct_ids, path, batch=200):
    """Append the v2 records of the trials in nct_ids that are not yet in the JSONL file at path."""
    import requests
    todo = sorted(set(nct_ids) - (record_ids([path]) if os.path.exists(path) else set()))
    with open(path, 'a') as f:
        for b in range(0, len(todo), batch):
            params = {'filter.ids': ','.join(todo[b:b + batch]), 'pageSize': 1000, 'format': 'json'}
            for attempt in range(5):
                try:
                    r = requests.get('https://clinicaltrials.gov/api/v2/studies', params=params, timeout=90)
                    r.raise_for_status()
                    for s in r.json()['studies']:
                        f.write(json.dumps(s) + '\n')
                    break
                except (requests.RequestException, ValueError, KeyError):
                    time.sleep(5 * (attempt + 1))
    return len(todo)


def load_studies(data_path):
    """The CTTI studies columns these features use (data_path is the folder of pipe-delimited AACT tables)."""
    s = pd.read_csv(data_path.rstrip('/') + '/studies.txt', sep='|', usecols=STUDY_COLUMNS, dtype=str,
                    low_memory=False)
    for c in DATE_COLUMNS:
        s[c] = pd.to_datetime(s[c], errors='coerce')
    return s


def text_fields(nct_ids, records):
    """Free-text fields per trial, post-hoc sentences removed; empty for trials without a record."""
    r = records.reindex(nct_ids.values)[TEXT].fillna('')
    for c in SANITIZED:
        r[c] = r[c].map(sanitize)
    return {c: pd.Series(r[c].values, index=nct_ids.index) for c in TEXT}


def structured(trials, records, studies):
    """Numeric features for trials (a frame with nct_id and phase I, II or III), one row per trial row."""
    s = studies.drop_duplicates('nct_id').set_index('nct_id').reindex(trials.nct_id.values)
    X = pd.DataFrame(index=trials.index)
    X['phase'] = trials.phase.map(PHASE_NUMBER).astype(float)
    X['n_arms'] = pd.to_numeric(pd.Series(s.number_of_arms.values, index=trials.index), errors='coerce')
    X['has_dmc'] = pd.Series(s.has_dmc.values, index=trials.index).astype(str).str.lower().map(TRUE_FALSE)
    X['fda_drug'] = pd.Series(s.is_fda_regulated_drug.values, index=trials.index).astype(str).str.lower().map(TRUE_FALSE)
    sponsor_class = pd.Series(s.source_class.values, index=trials.index).astype(str).str.upper()
    for c in SPONSOR_CLASSES:
        X[f'src_{c}'] = sponsor_class.eq(c).astype(float)
    lag = pd.Series((s.study_first_submitted_date - s.start_date).dt.days.values, index=trials.index)
    X['reg_before_start_days'] = (-lag).clip(lower=0)
    # No start year: success rises with calendar year inside TOP's training years, while TOP's test years are
    # enriched for fast terminations, so a year feature would learn a sign that flips at test time.

    r = records.reindex(trials.nct_id.values)
    for c, values in CATEGORIES.items():
        for v in values:
            X[f'{c}_{v}'] = (r[c].values == v).astype(float)
    for c in NUMERIC:
        X[c] = r[c].values.astype(float)
    X['primary_tf_log'] = np.log1p(X.pop('primary_tf_days').where(lambda v: v >= 0))
    for t in INTERVENTION_TYPES:
        X[f'iv_{t}'] = r.iv_types.fillna('').str.contains(t).values.astype(float)

    T = text_fields(trials.nct_id, records)
    criteria = T['criteria'].str.lower()
    inclusion = criteria.str.split('exclusion criteria').str[0].fillna('')
    exclusion = criteria.str.split('exclusion criteria').str[1:].str.join(' ').fillna('')
    X['crit_len'] = np.log1p(criteria.str.len())
    X['n_inc'] = inclusion.str.count(r'\n\s*(?:\*|-|\d+\.)\s')
    X['n_exc'] = exclusion.str.count(r'\n\s*(?:\*|-|\d+\.)\s')
    title = (T['official_title'] + ' ' + T['brief_title']).str.lower()
    for name, pattern in TITLE_PATTERNS.items():
        X[f't_{name}'] = title.str.contains(pattern).astype(float)
    return X


def text_channels(trials, records):
    """The free-text fields the model scores, one string per trial row."""
    T = text_fields(trials.nct_id, records)
    return {
        'criteria': T['criteria'],
        'title': T['official_title'] + ' ' + T['brief_title'],
        'primary': T['primary_text'],
        'secondary': T['secondary_text'],
        'summary': T['summary'] + ' ' + T['detailed'],
        'cond': T['conditions_txt'] + ' ; ' + T['keywords'] + ' ; ' + T['cond_mesh'] + ' ; ' + T['cond_anc'],
        'drug': T['iv_names'] + ' ; ' + T['iv_mesh'] + ' ; ' + T['iv_anc'],
        'arms': T['arm_desc'] + ' ' + T['iv_desc'],
    }
