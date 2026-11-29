# LLM Predictions on PubMed Abstracts

![LLM_prediction_method.png](LLM_prediction_method.png)

## Prerequisites

- Download the CTTI trial data (the pipe-delimited `studies.txt`, `interventions.txt` and `study_references.txt` files) and pass its folder as `--data_path`.
- Follow the instructions on this [page](https://support.nlm.nih.gov/knowledgebase/article/KA-05317/en-us) to create an NCBI account and obtain an API key.
- For step 3, a local model served by [vLLM](https://docs.vllm.ai) (default `Qwen/Qwen3.8-27B`, two 48 GB GPUs per copy in bf16), any other OpenAI-compatible server, or an OpenAI key.

## Keys

Keys come from command-line flags or environment variables, never from a file in the repository. Environment variables are preferred, since they keep keys out of shell history.

| Key | Flag | Environment variable |
| --- | --- | --- |
| NCBI API key | `--NCBI_api_key` | `NCBI_API_KEY` |
| NCBI e-mail (search script only) | `--NCBI_email` | `NCBI_EMAIL` |
| Local vLLM server (default) | `--base_url` | `LLM_BASE_URL` (default `http://localhost:8000/v1`); `LLM_API_KEY` only if the server requires one |
| OpenAI (`--backend openai`) | none | `OPENAI_API_KEY` |

```bash
export NCBI_API_KEY=...  NCBI_EMAIL=...
```

## Steps

Every step takes the same `--save_path`; all outputs go under it. `--dev` stops steps 1 to 3 early for a quick test run (the search script accepts it but has no limit).

### 1. Extract PubMed abstracts

Download the PubMed abstracts linked to each drug or biological trial into `<save_path>/extracted_pubmed/<nct_id>_pubmed_abs.json`. Optionally, add the top PubMed search hits for trials that have no results paper yet.

```bash
python llm_prediction_on_pubmed/extract_pubmed_abstracts.py --data_path <CTTI data> --save_path <save_path>
python llm_prediction_on_pubmed/extract_pubmed_abstracts_through_search.py --data_path <CTTI data> --save_path <save_path>
```

### 2. Retrieve the top 2 abstracts

Keep the derived, result and search-result abstracts published up to five years after trial completion, and rank them by PubMedBERT similarity between the abstract title and the official trial title (the model is downloaded from Hugging Face). The two most similar abstracts per trial are saved to `<save_path>/llm_predictions_on_pubmed/top_2_extracted_pubmed_articles.csv`. The new or changed trials are listed in `updated_new_nct_id.npy` in the same folder.

```bash
python llm_prediction_on_pubmed/retrieve_top2_abstracts.py --data_path <CTTI data> --save_path <save_path>
```

### 3. Get LLM predictions

Ask the model about every trial listed in `updated_new_nct_id.npy` (every trial when that file is missing, or only the trials in `--nct_ids`). Each reply holds the outcome prediction, the statistical features extracted from the abstracts and the QA pairs. It is saved to `<save_path>/llm_predictions_on_pubmed/gpt_responses/<nct_id>_gpt_response.json`, or to `.txt` when the reply is not valid JSON, and the settings of the run (model, sampling, seed, thinking) go to `llm_run_config.json` beside that folder.

By default the model is a local one behind vLLM's OpenAI-compatible server. Start the server, then run the script:

```bash
bash llm_prediction_on_pubmed/serve_local_llm.sh                 # Qwen/Qwen3.8-27B on GPUs 0,1, port 8000
python llm_prediction_on_pubmed/get_llm_predictions.py --save_path <save_path>
```

`serve_local_llm.sh` takes `MODEL`, `REVISION` (pin it for a release), `GPUS`, `TP`, `PP` (`PP=2 TP=1` syncs the GPUs less, which helps on busy shared GPUs), `DP` (copies of the model, e.g. `GPUS=0,1,2,3,4,5,6,7 DP=4`), `PORT`, `MAX_MODEL_LEN` and `MODEL_ARGS`. The script uses the model card's sampling settings for Qwen3.8 with thinking on (`--no-thinking` turns it off; `--reasoning_effort xhigh|medium|low` sets its depth, default the template's `xhigh`), and saves the model's reasoning beside each reply as `<nct_id>_gpt_reasoning.txt`; `--model` picks another served model, `--concurrency` (default 64) sets the requests in flight (keep it near what the server holds at once: queue time counts against `--timeout`, default 3 hours), `--seed` (default 0) fixes sampling, and `--json_mode` (default on) constrains the answer to valid JSON. `--base_url` points the script at any other OpenAI-compatible server. `--backend openai` uses the hosted OpenAI API with the original temperature of 0.2.

To pilot a model on trials with human labels before a full run, restrict the run with `--nct_ids` and `--responses_dir`, then score it:

```bash
python llm_prediction_on_pubmed/get_llm_predictions.py --save_path <save_path> \
    --nct_ids pilot_ids.txt --responses_dir pilot/gpt_responses
python llm_prediction_on_pubmed/compare_to_gold.py --responses_dir pilot/gpt_responses \
    --gold human_labels_2020_2024.csv
```

### 4. Combine the outcomes

Collect the predicted outcome of every trial into `<save_path>/llm_predictions_on_pubmed/pubmed_gpt_outcomes.csv`, with the labels `Success`, `Failure` and `Not sure`.

```bash
python llm_prediction_on_pubmed/clean_and_extract_final_outcomes.py --save_path <save_path>
```

## Tests

```bash
pytest llm_prediction_on_pubmed
```

The tests run offline. Network calls, Biopython, sentence-transformers and the OpenAI client (and so the vLLM server) are replaced by fakes.
