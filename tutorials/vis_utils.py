"""Plotting helpers for the tutorial notebooks (trial counts by phase, completion year and condition)."""
import zipfile

import matplotlib.ticker as ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# CTTI phase values, in plot order, and their axis labels.
PHASES = ['EARLY_PHASE1', 'PHASE1', 'PHASE1/PHASE2', 'PHASE2', 'PHASE2/PHASE3', 'PHASE3', 'PHASE4']
PHASE_LABELS = ['Early Phase 1', 'Phase 1', 'Phase 1/Phase 2', 'Phase 2', 'Phase 2/Phase 3', 'Phase 3', 'Phase 4']
# MeSH terms too long for the condition plot's x axis.
SHORT_CONDITION_NAMES = {'female urogenital diseases and pregnancy complications': 'fem. uro. dis. and preg. compl.'}
CLOSED_STATUSES = ['terminated', 'withdrawn', 'suspended', 'withheld', 'no longer available',
                   'temporarily not available', 'approved for marketing', 'completed']


def read_ctti_table(zip_ref, filename):
  """Read one pipe-delimited CTTI table (e.g. 'studies.txt') from an open CTTI zip, whatever folder it sits in."""
  names = zip_ref.namelist()
  return pd.read_csv(zip_ref.open([name for name in names if name.split("/")[-1] == filename][0]), sep='|')


def style_spines(ax):
  """Thick black left and bottom spines; no top or right spine."""
  ax.spines['bottom'].set_color('black')
  ax.spines['bottom'].set_linewidth(3)
  ax.spines['left'].set_color('black')
  ax.spines['left'].set_linewidth(3)
  ax.spines['top'].set_visible(False)
  ax.spines['right'].set_visible(False)


def plot_phase_distribution(studies_with_features,title):
  """Horizontal bar chart of trial counts per CTTI phase."""
  # get the number of trials in each phase
  phase_total_count = [studies_with_features[studies_with_features['phase'] == phase].shape[0] for phase in PHASES]

  # Create the horizontal bar plot
  fig, ax = plt.subplots(figsize=(8, 6))
  bars = ax.barh(PHASE_LABELS, phase_total_count, color=plt.cm.Reds(np.linspace(0.6, 0.5,  len(PHASE_LABELS))), edgecolor='black',linewidth=2  )

  for bar in bars:
      width = bar.get_width()
      ax.annotate(f'{width}',
                  xy=(width, bar.get_y() + bar.get_height() / 2),
                  xytext=(3, 0),  # 3 points horizontal offset
                  textcoords="offset points",
                  ha='left', va='center',rotation=270,fontsize = 14)

  # Adding gridlines
  ax.xaxis.grid(True, linestyle='--', alpha=0.7)
  ax.yaxis.grid(False)
  ax.set_xlabel('Number of trials', fontsize=18, labelpad=3, weight='bold')
  ax.set_ylabel('Phase', fontsize=18, labelpad=3, weight='bold')
  ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
  ax.tick_params(axis='both', which='major', width=2, length=10)
  ax.tick_params(axis='x', which='minor', width=1, length=5)

  ax.set_title(title, fontsize=18, weight='bold', pad=18)
  style_spines(ax)
  ax.tick_params(axis='x', labelsize=18)
  ax.tick_params(axis='y', labelsize=18)
  plt.tight_layout()


def plot_completed_year_distribution(trial_data_df, title,thresh_timestamp='2025-01-01'):
  """Line chart of trials completed per year, from 1995 up to (not including) thresh_timestamp."""
  completion_time_df = trial_data_df[['nct_id','completion_date']].copy()
  completion_time_df['completion_date'] = pd.to_datetime(completion_time_df['completion_date'], errors='coerce')
  completion_time_df = completion_time_df.dropna()

  # keep trials completed between 1995 and thresh_timestamp
  completion_time_df = completion_time_df[completion_time_df['completion_date'] < pd.Timestamp(thresh_timestamp)]
  completion_time_df = completion_time_df[completion_time_df['completion_date'] >= pd.Timestamp('1995-01-01')]

  # convert the completion date to year
  completion_time_df['completion_year'] = completion_time_df['completion_date'].dt.year

  # Yearly counts
  yearly_counts = completion_time_df['completion_year'].value_counts().sort_index()

  # Plot
  plt.figure(figsize=(12, 6))
  plt.plot(yearly_counts.index, yearly_counts.values, linestyle='-', marker='o', markersize=6,
          color='red', linewidth=2, label='Trials Completed')
  plt.title(title, fontsize=18, weight='bold', pad=18)
  plt.xlabel('Year', fontsize=18, labelpad=3,weight='bold')
  plt.ylabel('Number of Trials Completed', fontsize=18, labelpad=3,weight='bold')
  plt.xticks(ticks=yearly_counts.index, labels=yearly_counts.index, rotation=45, fontsize=16, ha='center')
  plt.gca().yaxis.set_minor_locator(ticker.AutoMinorLocator())
  plt.yticks(fontsize=16)
  plt.tick_params(axis='both', which='major', width=2, length=10)
  plt.tick_params(axis='y', which='minor', width=1, length=5)
  plt.xlim(1994, 2025)

  plt.grid(axis='y', linestyle='--', alpha=0.7)
  style_spines(plt.gca())
  plt.tight_layout()


def plot_top_K_condition_distribution(CTTI_PATH,trial_data_df, title,K=20):
  """Bar chart of the K most frequent MeSH ancestor conditions among the trials in trial_data_df.

  title is accepted for symmetry with the other plots but not drawn.
  """
  with zipfile.ZipFile(CTTI_PATH, 'r') as zip_ref:
    condition_df = read_ctti_table(zip_ref, 'browse_conditions.txt')
  condition_df = condition_df[['nct_id','mesh_type','downcase_mesh_term']]
  # filter only common nct_ids in condition_df and trial_data_df
  condition_df = condition_df[condition_df['nct_id'].isin(trial_data_df['nct_id'])]

  condition_df = condition_df[condition_df['mesh_type'] == 'mesh-ancestor']

  # get the K most frequent conditions
  top_k = condition_df['downcase_mesh_term'].value_counts().head(K)
  condition_dict = {SHORT_CONDITION_NAMES.get(k, k): v for k, v in top_k.items()}

  # Extract categories and values
  categories = list(condition_dict.keys())
  values = list(condition_dict.values())
  # Create the bar plot
  plt.figure(figsize=(14, 10))
  plt.bar(categories, values, color=plt.cm.Reds(np.linspace(0.6, 0.5, len(categories))), alpha=1, edgecolor='black',linewidth=2)

  # Add labels and title
  plt.ylabel('Number of Trials', fontsize=18, labelpad=3, weight='bold')
  plt.xlabel('Conditions (MeSH Anscestors)', fontsize=18, labelpad=3, weight='bold')
  plt.xticks(rotation=90, fontsize=18)  
  plt.yticks(fontsize=18)
  plt.gca().margins(x=0.01) 
  plt.grid(axis='y', linestyle='--', alpha=0.7)
  style_spines(plt.gca())
  plt.tick_params(axis='both', which='major', width=2, length=10)
  plt.gca().yaxis.set_minor_locator(ticker.AutoMinorLocator())
  plt.tick_params(axis='y', which='minor', width=1, length=5)
  plt.tight_layout()


def drug_biologics_nct_ids_in_CTO(CTTI_PATH):
    """nct_ids of drug or biological interventions in closed trials that have a phase (one entry per intervention row)."""
    with zipfile.ZipFile(CTTI_PATH, 'r') as zip_ref:
      df = read_ctti_table(zip_ref, 'interventions.txt')
      studies_df = read_ctti_table(zip_ref, 'studies.txt')

    df = df[['nct_id','intervention_type']]
    df = df[df['intervention_type'].str.lower().isin(['drug','biological'])]

    studies_df = studies_df[studies_df['overall_status'].str.lower().isin(CLOSED_STATUSES)]
    studies_df = studies_df.dropna(subset=['phase'])

    # get intersection of nct_ids
    df = df[df['nct_id'].isin(studies_df['nct_id'])]
    return df['nct_id'].tolist()
