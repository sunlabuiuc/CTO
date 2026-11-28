"""Tests for the linkage censoring window.

The default ('legacy') must reproduce the released rule exactly: six calendar months before the as-of
date, pd.DateOffset(months=6). The opt-in 'per_phase' window must use the window of the trial being
labeled, not of the next phase it would link to. link_outcome is the per-trial decision factored out of
get_trial_linkage_weak_outcome_labels, so it can be tested without the linkage files.

    pytest clinical_trial_linkage/test_linkage_censoring.py
"""

import os
import sys

import pandas as pd
import pytest

# Importable when pytest is run from the repository root, not only from this folder.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from extract_outcome_from_trial_linkage import (LEGACY_CENSORING_WINDOW, PER_PHASE_CENSORING_WINDOW_DAYS,
                                                link_outcome)

AS_OF = pd.Timestamp("2024-01-01")


def released_rule(linked, positive_edge, completion_date, current_date):
    """The per-trial decision on main, copied from extract_outcome_from_trial_linkage.py at f8fb234."""
    if not linked:
        if completion_date > current_date - pd.DateOffset(months=6):
            return 'Recent trial'
        return 'Failure'
    elif positive_edge:
        return 'Success'
    else:
        if completion_date > current_date - pd.DateOffset(months=6):
            return 'Recent trial'
        return 'Not sure'


# --------------------------------------------------------------------------- default reproduces main

def test_default_matches_the_released_rule_on_every_as_of_date_in_2024():
    """Every as-of date in 2024, completion dates 170 to 200 days earlier (around the cutoff), all
    three link states, every phase. 183 days would differ from six months on 243 of these as-of dates."""
    link_states = [(False, False), (True, False), (True, True)]
    mismatches = []
    for as_of in pd.date_range("2024-01-01", "2024-12-31"):
        for back in range(170, 201):
            done = as_of - pd.Timedelta(days=back)
            for linked, pos in link_states:
                want = released_rule(linked, pos, done, as_of)
                for phase in PER_PHASE_CENSORING_WINDOW_DAYS:
                    got, window = link_outcome(linked, pos, done, phase, as_of)
                    assert window == LEGACY_CENSORING_WINDOW
                    if got != want:
                        mismatches.append((as_of.date(), back, linked, pos, phase, got, want))
    assert not mismatches, mismatches[:5]


def test_default_is_calendar_months_not_183_days():
    # As-of 2024-01-01: six months back is 2023-07-01, 183 days back is 2023-07-02.
    assert link_outcome(False, False, pd.Timestamp("2023-07-01"), "phase2", AS_OF)[0] == "Failure"
    assert link_outcome(False, False, pd.Timestamp("2023-07-02"), "phase2", AS_OF)[0] == "Recent trial"


def test_default_keeps_not_sure_for_a_linked_trial_300_days_old():
    # The case from review: Phase 1, linked, no positive edge, completed 300 days before the as-of date.
    done = AS_OF - pd.Timedelta(days=300)
    assert link_outcome(True, False, done, "phase1", AS_OF) == ("Not sure", LEGACY_CENSORING_WINDOW)
    # Opting into the per-phase window moves it inside the 469-day window.
    assert link_outcome(True, False, done, "phase1", AS_OF, window="per_phase") == ("Recent trial", "469 days")


# --------------------------------------------------------------------------- per_phase (opt-in)

DONE_500_DAYS_AGO = AS_OF - pd.Timedelta(days=500)


def test_per_phase_phase1_unlinked_500_days_is_failure():
    # Phase 1 window is 469 days, so a trial completed 500 days ago has had its chance to link.
    outcome, window = link_outcome(False, False, DONE_500_DAYS_AGO, "phase1", AS_OF, window="per_phase")
    assert window == "469 days"
    assert outcome == "Failure"


def test_per_phase_phase2_unlinked_500_days_is_recent():
    # Phase 2 window is 648 days, so the same dates are still inside the window.
    outcome, window = link_outcome(False, False, DONE_500_DAYS_AGO, "phase2", AS_OF, window="per_phase")
    assert window == "648 days"
    assert outcome == "Recent trial"


@pytest.mark.parametrize("phase", sorted(PER_PHASE_CENSORING_WINDOW_DAYS))
def test_per_phase_uses_the_trials_own_window(phase):
    _, window = link_outcome(False, False, DONE_500_DAYS_AGO, phase, AS_OF, window="per_phase")
    assert window == f"{PER_PHASE_CENSORING_WINDOW_DAYS[phase]} days"


def test_per_phase_rejects_an_unknown_phase():
    with pytest.raises(ValueError, match="no per-phase censoring window"):
        link_outcome(False, False, DONE_500_DAYS_AGO, "phase5", AS_OF, window="per_phase")


def test_unknown_window_is_rejected():
    with pytest.raises(ValueError, match="censoring window must be one of"):
        link_outcome(False, False, DONE_500_DAYS_AGO, "phase2", AS_OF, window="perphase")


@pytest.mark.parametrize("window", ["legacy", "per_phase"])
def test_link_states(window):
    old = AS_OF - pd.Timedelta(days=2000)
    assert link_outcome(True, True, old, "phase2", AS_OF, window=window)[0] == "Success"
    assert link_outcome(True, False, old, "phase2", AS_OF, window=window)[0] == "Not sure"
    assert link_outcome(False, False, old, "phase2", AS_OF, window=window)[0] == "Failure"
    recent = AS_OF - pd.Timedelta(days=10)
    assert link_outcome(True, True, recent, "phase2", AS_OF, window=window)[0] == "Success"  # a positive link wins even if recent
    assert link_outcome(True, False, recent, "phase2", AS_OF, window=window)[0] == "Recent trial"
