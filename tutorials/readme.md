# CTO Tutorials

These notebooks explore the CTO labels and run in Google Colab. Each one clones this repository and the [TOP](https://github.com/futianfan/clinical-trial-outcome-prediction) benchmark and downloads the CTTI snapshot and the CTO labels from [Hugging Face](https://huggingface.co/datasets/chufangao/CTO). Start with `getting_started_cto_vs_top.ipynb`.

- `getting_started_cto_vs_top.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunlabuiuc/CTO/blob/main/tutorials/getting_started_cto_vs_top.ipynb): trains TF-IDF baselines on CTO labels or on TOP labels and scores both on the TOP test split.
- `full_experiments.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunlabuiuc/CTO/blob/main/tutorials/full_experiments.ipynb): trains random forests on CTO, TOP or human labels and scores them on the human-labeled trials of each year from 2021 to 2024.
- `predictions_on_current_trials.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunlabuiuc/CTO/blob/main/tutorials/predictions_on_current_trials.ipynb): looks at the most and least confident CTO predictions for Phase 3 trials completed in 2023.
- `example_collab.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunlabuiuc/CTO/blob/main/tutorials/example_collab.ipynb): plots trial counts by phase and completion year, and the pairwise agreement between labeling functions.

`vis_utils.py` holds the plotting functions that `getting_started_cto_vs_top.ipynb` imports.
