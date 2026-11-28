import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import vis_utils  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def write_ctti_zip(path, tables):
    """Write {filename: DataFrame} as pipe-delimited files under a CTTI/ folder, like the AACT archive."""
    with zipfile.ZipFile(path, 'w') as zf:
        for name, df in tables.items():
            zf.writestr(f'CTTI/{name}', df.to_csv(sep='|', index=False))
    return str(path)


def test_plot_phase_distribution_counts_each_phase_in_fixed_order():
    studies = pd.DataFrame({'phase': ['PHASE1', 'PHASE1', 'PHASE2', 'PHASE3', 'EARLY_PHASE1', 'NA', 'PHASE2/PHASE3']})

    vis_utils.plot_phase_distribution(studies, 'Phases')

    ax = plt.gcf().axes[0]
    assert [bar.get_width() for bar in ax.patches] == [1, 2, 0, 1, 1, 1, 0]
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        'Early Phase 1', 'Phase 1', 'Phase 1/Phase 2', 'Phase 2', 'Phase 2/Phase 3', 'Phase 3', 'Phase 4']
    assert [t.get_text() for t in ax.texts] == ['1', '2', '0', '1', '1', '1', '0']
    assert ax.get_title() == 'Phases'
    assert not ax.spines['top'].get_visible() and not ax.spines['right'].get_visible()
    assert ax.spines['left'].get_linewidth() == 3


def test_plot_completed_year_distribution_counts_years_inside_the_window():
    trials = pd.DataFrame({
        'nct_id': ['N1', 'N2', 'N3', 'N4', 'N5', 'N6', 'N7'],
        'completion_date': ['2001-05-01', '2001-12-31', '2010-01-01', '1990-01-01', '2030-01-01', 'not a date', None],
    })

    vis_utils.plot_completed_year_distribution(trials, 'Years', thresh_timestamp='2025-01-01')

    ax = plt.gcf().axes[0]
    (line,) = ax.get_lines()
    assert list(line.get_xdata()) == [2001, 2010]
    assert list(line.get_ydata()) == [2, 1]
    assert ax.get_title() == 'Years'
    assert ax.get_xlim() == (1994, 2025)
    # The input frame is left untouched.
    assert trials['completion_date'].iloc[0] == '2001-05-01'


def test_plot_completed_year_distribution_threshold_drops_later_trials():
    trials = pd.DataFrame({'nct_id': ['N1', 'N2', 'N3'],
                           'completion_date': ['2001-05-01', '2010-01-01', '2012-03-01']})

    vis_utils.plot_completed_year_distribution(trials, 'Years', thresh_timestamp='2011-01-01')

    (line,) = plt.gcf().axes[0].get_lines()
    assert list(line.get_xdata()) == [2001, 2010]


def test_plot_top_k_condition_distribution_keeps_top_ancestors_of_listed_trials(tmp_path):
    long_name = 'female urogenital diseases and pregnancy complications'
    conditions = pd.DataFrame({
        'nct_id': ['N1', 'N2', 'N3', 'N1', 'N2', 'N1', 'N1', 'N9', 'N9', 'N9'],
        'mesh_type': ['mesh-ancestor'] * 6 + ['mesh-list'] + ['mesh-ancestor'] * 3,
        'downcase_mesh_term': ['neoplasms', 'neoplasms', 'neoplasms', long_name, long_name, 'infections',
                               'neoplasms', 'heart diseases', 'heart diseases', 'heart diseases'],
    })
    ctti_path = write_ctti_zip(tmp_path / 'CTTI.zip', {'browse_conditions.txt': conditions})
    trials = pd.DataFrame({'nct_id': ['N1', 'N2', 'N3']})

    vis_utils.plot_top_K_condition_distribution(ctti_path, trials, 'Top', K=2)

    ax = plt.gcf().axes[0]
    assert [bar.get_height() for bar in ax.patches] == [3, 2]
    assert [t.get_text() for t in ax.get_xticklabels()] == ['neoplasms', 'fem. uro. dis. and preg. compl.']


def test_plot_top_k_condition_distribution_default_k_keeps_every_term(tmp_path):
    conditions = pd.DataFrame({'nct_id': ['N1', 'N1', 'N2'],
                               'mesh_type': ['mesh-ancestor'] * 3,
                               'downcase_mesh_term': ['b', 'a', 'a']})
    ctti_path = write_ctti_zip(tmp_path / 'CTTI.zip', {'browse_conditions.txt': conditions})

    vis_utils.plot_top_K_condition_distribution(ctti_path, pd.DataFrame({'nct_id': ['N1', 'N2']}), 'Top')

    ax = plt.gcf().axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ['a', 'b']
    assert [bar.get_height() for bar in ax.patches] == [2, 1]


def test_drug_biologics_nct_ids_in_cto_keeps_closed_drug_trials_with_a_phase(tmp_path):
    interventions = pd.DataFrame({
        'nct_id': ['N1', 'N1', 'N2', 'N3', 'N4', 'N5'],
        'intervention_type': ['Drug', 'Biological', 'Device', 'DRUG', 'Drug', 'Biological'],
    })
    studies = pd.DataFrame({
        'nct_id': ['N1', 'N2', 'N3', 'N4', 'N5'],
        'overall_status': ['Completed', 'Completed', 'Recruiting', 'Terminated', 'Withdrawn'],
        'phase': ['PHASE2', 'PHASE1', 'PHASE3', None, 'PHASE1'],
    })
    ctti_path = write_ctti_zip(tmp_path / 'CTTI.zip', {'interventions.txt': interventions, 'studies.txt': studies})

    # One entry per matching intervention row, so N1 appears twice.
    assert vis_utils.drug_biologics_nct_ids_in_CTO(ctti_path) == ['N1', 'N1', 'N5']
