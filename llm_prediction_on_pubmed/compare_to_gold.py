"""Score a folder of LLM replies against human outcome labels (for piloting a model or prompt).

    python compare_to_gold.py --responses_dir pilot/gpt_responses \
        --gold /path/to/human_labels_2020_2024.csv [--label_col labels] [--json pilot/scores.json]

Each reply's outcome is mapped exactly as clean_and_extract_final_outcomes.py maps it, then to a vote:
Success 1, Failure 0, Not sure abstains. Agreement is reported on the trials that have both a reply
and a gold label of 0 or 1.
"""
import argparse
import json
import os

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from clean_and_extract_final_outcomes import OUTCOME_NAMES, outcome_from_text

OUTCOME_TO_VOTE = {'Success': 1, 'Failure': 0, 'Not sure': -1}


def read_outcomes(responses_dir):
    """{nct_id: outcome name or None} for every <nct_id>_gpt_response.json/.txt in the folder."""
    outcomes = {}
    for name in sorted(os.listdir(responses_dir)):
        if not name.endswith(('_gpt_response.json', '_gpt_response.txt')):
            continue
        nct_id = name.split('_gpt_response')[0]
        path = os.path.join(responses_dir, name)
        try:
            with open(path) as f:
                raw = json.load(f).get('outcome') if name.endswith('.json') else outcome_from_text(f.read())
        except Exception:
            raw = None
        outcomes[nct_id] = OUTCOME_NAMES.get(raw) if isinstance(raw, str) else None
    return outcomes


def score(outcomes, gold):
    """Agreement of the reply votes with gold {nct_id: 0/1}. Unparseable or unmapped replies count as
    abstentions. 'legacy' scores also count Not sure as a failure vote, as lfs.py --lf_polarity legacy does."""
    ids = [n for n in gold if n in outcomes]
    votes = [OUTCOME_TO_VOTE.get(outcomes[n], -1) for n in ids]
    y = [gold[n] for n in ids]
    answered = [(v, t) for v, t in zip(votes, y) if v != -1]
    result = {
        'gold_trials': len(gold),
        'with_reply': len(ids),
        'outcomes': {k: sum(1 for n in ids if outcomes[n] == k) for k in ('Success', 'Failure', 'Not sure')},
        'unparsed': sum(1 for n in ids if outcomes[n] is None),
        'answered': len(answered),
        'coverage': len(answered) / len(ids) if ids else 0.0,
    }
    if answered:
        pv, pt = zip(*answered)
        result.update(accuracy=accuracy_score(pt, pv), f1=f1_score(pt, pv, zero_division=0),
                      kappa=cohen_kappa_score(pt, pv) if len(set(pt)) > 1 and len(set(pv)) > 1 else 0.0)
    if ids:
        legacy = [max(v, 0) for v in votes]
        result.update(legacy_accuracy=accuracy_score(y, legacy), legacy_f1=f1_score(y, legacy, zero_division=0))
    return result


def read_gold(path, label_col='labels'):
    """{nct_id: 0/1} from a label CSV, dropping rows whose label is not 0 or 1."""
    df = pd.read_csv(path, usecols=['nct_id', label_col], low_memory=False)
    df = df[df[label_col].isin([0, 1])]
    return dict(zip(df['nct_id'], df[label_col].astype(int)))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--responses_dir', required=True, help='folder of <nct_id>_gpt_response.json/.txt files')
    parser.add_argument('--gold', required=True, help='CSV with nct_id and a 0/1 label column')
    parser.add_argument('--label_col', default='labels', help='label column in --gold (default labels)')
    parser.add_argument('--json', default=None, help='also write the scores to this JSON file')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    result = score(read_outcomes(args.responses_dir), read_gold(args.gold, args.label_col))
    print(json.dumps(result, indent=2))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(result, f, indent=2)
