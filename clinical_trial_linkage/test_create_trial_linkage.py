"""Tests for the configuration of create_trial_linkage.py. The worker needs GPUs and the trained
models; its ranking step is tested in test_trial_linkage_utils.py.

    pytest clinical_trial_linkage/test_create_trial_linkage.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from create_trial_linkage import INFO_LIST, INFO_WEIGHTS, PHASE_CONNECT, build_parser
from get_embedding_for_trial_linkage import INFO_LIST as EMBEDDED_FIELDS
from trial_linkage_utils import PHASE_GROUPS


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert (args.save_path, args.target_phase, args.num_workers, args.gpu_ids, args.dev) == \
        ('', 'Phase 2/Phase 3', 2, '0,1', False)


def test_every_linked_field_is_weighted_and_embedded():
    assert set(INFO_WEIGHTS) == set(INFO_LIST)
    assert set(INFO_LIST) <= set(EMBEDDED_FIELDS)


def test_phase_connect_uses_the_trial_info_phase_labels():
    assert set(PHASE_CONNECT) == {'phase4', 'phase3', 'phase2/phase3', 'phase2'}
    for phases in PHASE_CONNECT.values():
        assert set(phases) <= set(PHASE_GROUPS)
