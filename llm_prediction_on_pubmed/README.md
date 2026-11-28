# LLM Predictions on PubMed Abstracts

![LLM_prediction_method.png](LLM_prediction_method.png)

## Prerequisites

- Download the CTTI trial data (the pipe-delimited `studies.txt`, `interventions.txt` and `study_references.txt` files) and pass its folder as `--data_path`.
- Follow the instructions on this [page](https://support.nlm.nih.gov/knowledgebase/article/KA-05317/en-us) to create an NCBI account and obtain an API key.
- An OpenAI API key, or an Azure OpenAI deployment.

## Keys

Keys come from command-line flags or environment variables, never from a file in the repository. Environment variables are preferred, since they keep keys out of shell history.

| Key | Flag | Environment variable |
| --- | --- | --- |
| NCBI API key | `--NCBI_api_key` | `NCBI_API_KEY` |
| NCBI e-mail (search script only) | `--NCBI_email` | `NCBI_EMAIL` |
| OpenAI | none | `OPENAI_API_KEY` |
| Azure OpenAI (`--azure`) | none | `AZURE_OPENAI_API_KEY`, `OPENAI_API_BASE`, `OPENAI_API_VERSION`, `AZURE_OPENAI_DEPLOYMENT` |

```bash
export NCBI_API_KEY=...  NCBI_EMAIL=...  OPENAI_API_KEY=...
```

## Steps

Every script takes the same `--save_path`; all outputs go under it. `--dev` stops early for a quick test run.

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

Query `gpt-3.5-turbo`, or the Azure deployment with `--azure`, for every trial listed in `updated_new_nct_id.npy`. Each reply holds the outcome prediction, the statistical features extracted from the abstracts and the QA pairs. It is saved to `<save_path>/llm_predictions_on_pubmed/gpt_responses/<nct_id>_gpt_response.json`, or to `.txt` when the reply is not valid JSON.

```bash
python llm_prediction_on_pubmed/get_llm_predictions.py --save_path <save_path> [--azure]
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

The tests run offline. Network calls, Biopython, sentence-transformers and the OpenAI client are replaced by fakes.
