#!/usr/bin/env bash
# Rebuild the CTO weak labels, one stage at a time or several in order.
#
#   DATA_PATH=/data/ctti SAVE_PATH=/data/cto ./pipeline.sh pubmed linkage labels
#   ./pipeline.sh            # prints this help
#
# Stages, in pipeline order:
#   download     download the newest CTTI (AACT) flat-file snapshot and unpack it into DATA_PATH
#   pubmed       PubMed abstracts -> top-2 abstracts per trial -> LLM outcome predictions
#   linkage      trial linkage across phases, outcome extraction, FDA Orange Book matching (GPU)
#   news         news headlines through SerpAPI, then sentiment (takes weeks at full scale)
#   stocks       stock prices and post-completion slopes
#   labels       labeling functions and the label model (lfs.py)
#
# Configuration comes from the environment. Secrets are never stored in this file.
#   DATA_PATH        CTTI flat-file folder; download unpacks the snapshot here and every other stage reads it
#   SAVE_PATH        working folder for intermediate and final outputs
#   AACT_API_KEY     download stage; an API key from a free account at https://aact.ctti-clinicaltrials.org
#     (or CTTI_URL, a snapshot link to download instead)
#   NCBI_API_KEY, NCBI_EMAIL                     pubmed stage
#   LLM_BASE_URL (http://localhost:8000/v1), LLM_MODEL (Qwen/Qwen3.8-27B), LLM_BACKEND (vllm)   pubmed stage;
#     LLM_BACKEND=vllm|openai, with OPENAI_API_KEY for openai. For vllm, start the local server first
#     with llm_prediction_on_pubmed/serve_local_llm.sh (see llm_prediction_on_pubmed/README.md)
#   SERPAPI_API_KEY                              news stage
#   EMBED_GPU_IDS (0), EMBED_WORKERS (1), LINK_GPU_IDS (0), LINK_WORKERS (1)    linkage stage
#   AS_OF_DATE (YYYY-MM-DD, default today)       linkage stage; pass it for a reproducible release
#   TICKERS_PATH (stock_price/tickers.csv)       stocks stage
#   labels stage: HINT_PATH (the data/ folder of the TOP repository) and CTO_GOLD_PATH are required;
#     GPT_PATH, LINKAGE_PATH and STUDIES_WITH_NEWS_PATH default to the pubmed, linkage and news outputs
#     under SAVE_PATH. STOCK_PATH defaults to the stocks output, SAVE_PATH/stock_labels.csv; the released
#     labels_and_tickers.csv also works, since lfs.py reads only its nct_id and Slope columns.
#     PROFILE (release) is passed as --profile; v2 bundles the opt-in label options (labeling/README.md).
#     LABEL_MODES (RF) is a space-separated list, e.g. "RF DP"; SKIP_LIST is passed to lfs.py if set.
set -euo pipefail
cd "$(dirname "$0")"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }
need() { for v in "$@"; do [ -n "${!v:-}" ] || { echo "error: set $v (see ./pipeline.sh)" >&2; exit 1; }; done; }

stage_download() {
    need SAVE_PATH DATA_PATH
    [ -n "${AACT_API_KEY:-}${CTTI_URL:-}" ] || { echo "error: set AACT_API_KEY or CTTI_URL (see ./pipeline.sh)" >&2; exit 1; }
    # download_ctti.py reads AACT_API_KEY from the environment, so the key never appears on a command line.
    python download_ctti.py --save_path "$SAVE_PATH" ${CTTI_URL:+--url "$CTTI_URL"}
    echo "Unpacking the snapshot into $DATA_PATH"
    mkdir -p "$DATA_PATH"
    python -m zipfile -e "$SAVE_PATH/CTTI_new.zip" "$DATA_PATH"
}

stage_pubmed() {
    need DATA_PATH SAVE_PATH NCBI_API_KEY
    echo "Extracting PubMed abstracts referenced by CTTI"
    python llm_prediction_on_pubmed/extract_pubmed_abstracts.py --data_path "$DATA_PATH" --save_path "$SAVE_PATH"
    echo "Searching PubMed for trials CTTI does not reference"
    python llm_prediction_on_pubmed/extract_pubmed_abstracts_through_search.py --data_path "$DATA_PATH" --save_path "$SAVE_PATH"
    echo "Retrieving the top 2 relevant abstracts"
    python llm_prediction_on_pubmed/retrieve_top2_abstracts.py --data_path "$DATA_PATH" --save_path "$SAVE_PATH"
    echo "Obtaining LLM predictions"
    python llm_prediction_on_pubmed/get_llm_predictions.py --save_path "$SAVE_PATH" \
        --backend "${LLM_BACKEND:-vllm}" ${LLM_MODEL:+--model "$LLM_MODEL"}
    python llm_prediction_on_pubmed/clean_and_extract_final_outcomes.py --save_path "$SAVE_PATH"
}

stage_linkage() {
    need DATA_PATH SAVE_PATH
    echo "Downloading and processing the FDA Orange Book and drug dictionary"
    python clinical_trial_linkage/download_data.py --save_path "$SAVE_PATH"
    # The DrugBank dump needs an account, so it is saved by hand; without it, use the bundled drug name mapping.
    if [ -e "$SAVE_PATH/drug_bank/drugbank_all_full_database.xml.zip" ]; then
        python clinical_trial_linkage/process_drugbank.py --save_path "$SAVE_PATH"
        python clinical_trial_linkage/create_drug_mapping.py --save_path "$SAVE_PATH"
    else
        echo "No DrugBank dump in $SAVE_PATH/drug_bank/; using clinical_trial_linkage/drug_mapping.json"
        mkdir -p "$SAVE_PATH/drug_bank"
        cp clinical_trial_linkage/drug_mapping.json "$SAVE_PATH/drug_bank/"
    fi
    echo "Extracting trial info and trial embeddings"
    python clinical_trial_linkage/extract_trial_info.py --data_path "$DATA_PATH" --save_path "$SAVE_PATH"
    python clinical_trial_linkage/get_embedding_for_trial_linkage.py --save_path "$SAVE_PATH" \
        --num_workers "${EMBED_WORKERS:-1}" --gpu_ids "${EMBED_GPU_IDS:-0}"
    for phase in phase4 phase3 phase2/phase3 phase2; do
        echo "Linking trials to $phase"
        python clinical_trial_linkage/create_trial_linkage.py --save_path "$SAVE_PATH" --target_phase "$phase" \
            --num_workers "${LINK_WORKERS:-1}" --gpu_ids "${LINK_GPU_IDS:-0}"
    done
    echo "Extracting outcomes from the trial linkage"
    python clinical_trial_linkage/extract_outcome_from_trial_linkage.py --save_path "$SAVE_PATH" \
        ${AS_OF_DATE:+--as_of_date "$AS_OF_DATE"}
    echo "Matching Phase 3 trials to FDA approvals"
    python clinical_trial_linkage/match_fda_approvals.py --save_path "$SAVE_PATH"
}

stage_news() {
    need DATA_PATH SAVE_PATH SERPAPI_API_KEY
    # The sentiment model is the script default, whose lowercase labels the LF mapping expects.
    for mode in get_news process_news; do
        python news_headlines/get_news.py --mode "$mode" --data_path "$DATA_PATH" \
            --SAVE_NEWS_LOG_PATH "$SAVE_PATH/news_headlines/news_logs/" \
            --SAVE_STUDY_NEWS_PATH "$SAVE_PATH/news_headlines/news_lfs.csv"
    done
}

stage_stocks() {
    need DATA_PATH SAVE_PATH
    python stock_price/get_stocks.py --data_path "$DATA_PATH" --TICKERS_PATH "${TICKERS_PATH:-stock_price/tickers.csv}" \
        --SAVE_STOCKS_PATH "$SAVE_PATH/stock_data.csv.zip" --SAVE_STOCKS_SLOPES_PATH "$SAVE_PATH/stock_labels.csv"
}

stage_labels() {
    need DATA_PATH SAVE_PATH HINT_PATH CTO_GOLD_PATH
    local gpt="${GPT_PATH:-$SAVE_PATH/llm_predictions_on_pubmed/pubmed_gpt_outcomes.csv}"
    local linkage="${LINKAGE_PATH:-$SAVE_PATH/clinical_trial_linkage/trial_linkages/outcome_labels/Merged_all_trial_linkage_outcome_df__FDA_updated.csv}"
    local news="${STUDIES_WITH_NEWS_PATH:-$SAVE_PATH/news_headlines/news_lfs.csv}"
    local stock="${STOCK_PATH:-$SAVE_PATH/stock_labels.csv}"
    local thresholds="$SAVE_PATH/lf_each_thresh.csv" first=1
    for f in "$gpt" "$linkage" "$news" "$stock"; do
        [ -e "$f" ] || { echo "error: $f not found; run the stage that writes it or set its variable (see ./pipeline.sh)" >&2; exit 1; }
    done
    # lfs.py builds some AACT file names as data_path + name, so the folder needs its trailing slash.
    # The first mode tunes the per-phase LF thresholds; later modes reuse them.
    for mode in ${LABEL_MODES:-RF}; do
        python labeling/lfs.py --get_thresholds="$([ $first = 1 ] && echo True || echo False)" \
            --LF_EACH_THRESH_PATH="$thresholds" --data_path="${DATA_PATH%/}/" --HINT_PATH="$HINT_PATH" \
            --STOCK_PATH="$stock" --GPT_PATH="$gpt" --LINKAGE_PATH="$linkage" \
            --STUDIES_WITH_NEWS_PATH="$news" --CTO_GOLD_PATH="$CTO_GOLD_PATH" \
            --label_mode="$mode" --profile="${PROFILE:-release}" --save_path="$SAVE_PATH" \
            ${SKIP_LIST:+--SKIP_LIST="$SKIP_LIST"}
        first=0
    done
}

[ $# -gt 0 ] || { usage; exit 0; }
for stage in "$@"; do
    case "$stage" in
        download|pubmed|linkage|news|stocks|labels) "stage_$stage" ;;
        -h|--help) usage ;;
        *) echo "error: unknown stage '$stage'" >&2; usage >&2; exit 1 ;;
    esac
done
