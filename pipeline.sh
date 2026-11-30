#!/usr/bin/env bash
# Rebuild the CTO weak labels, one stage at a time or several in order.
#
#   DATA_PATH=/data/ctti SAVE_PATH=/data/cto ./pipeline.sh pubmed linkage labels
#   ./pipeline.sh            # prints this help
#
# Stages, in pipeline order:
#   download     download the latest CTTI (AACT) flat files into SAVE_PATH
#   pubmed       PubMed abstracts -> top-2 abstracts per trial -> LLM outcome predictions
#   linkage      trial linkage across phases, outcome extraction, FDA Orange Book matching (GPU)
#   news         news headlines through SerpAPI, then sentiment (takes weeks at full scale)
#   stocks       stock prices and post-completion slopes
#   amendments   protocol amendment counts
#   labels       labeling functions and the label model (lfs.py)
#
# Configuration comes from the environment. Secrets are never stored in this file.
#   DATA_PATH        CTTI flat-file folder (every stage except download)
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
#   AMENDMENTS_AS_OF (YYYY-MM-DD)                amendments stage; passed as --as_of, counts only versions
#     dated on or before that day; 2024-01-01 reproduces the released amendment counts
#   labels stage: HINT_PATH (the data/ folder of the TOP repository) and CTO_GOLD_PATH are required;
#     GPT_PATH, LINKAGE_PATH and STUDIES_WITH_NEWS_PATH default to the pubmed, linkage and news outputs
#     under SAVE_PATH. The stock price and amendments labeling functions read the stocks and amendments
#     outputs (SAVE_PATH/stock_labels.csv, SAVE_PATH/amendment_counts.csv) unless LABELS_AND_TICKERS_PATH
#     is set; set it to the hand-merged release file to reproduce the released labels.
#     PROFILE (release) is passed as --profile; v2 bundles the opt-in label options (labeling/README.md).
#     LABEL_MODES (RF) is a space-separated list, e.g. "RF DP"; SKIP_LIST is passed to lfs.py if set.
set -euo pipefail
cd "$(dirname "$0")"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }
need() { for v in "$@"; do [ -n "${!v:-}" ] || { echo "error: set $v (see ./pipeline.sh)" >&2; exit 1; }; done; }

stage_download() {
    need SAVE_PATH
    [ -n "${AACT_API_KEY:-}${CTTI_URL:-}" ] || { echo "error: set AACT_API_KEY or CTTI_URL (see ./pipeline.sh)" >&2; exit 1; }
    # download_ctti.py reads AACT_API_KEY from the environment, so the key never appears on a command line.
    python download_ctti.py --save_path "$SAVE_PATH" ${CTTI_URL:+--url "$CTTI_URL"}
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
    python clinical_trial_linkage/process_drugbank.py --save_path "$SAVE_PATH"
    python clinical_trial_linkage/create_drug_mapping.py --save_path "$SAVE_PATH"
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

stage_amendments() {
    need DATA_PATH SAVE_PATH
    python stock_price/scrape_amendments.py --data_path "$DATA_PATH" --SAVE_PATH "$SAVE_PATH/amendment_counts.csv" --years 2 \
        ${AMENDMENTS_AS_OF:+--as_of "$AMENDMENTS_AS_OF"}
}

stage_labels() {
    need DATA_PATH SAVE_PATH HINT_PATH CTO_GOLD_PATH
    local gpt="${GPT_PATH:-$SAVE_PATH/llm_predictions_on_pubmed/pubmed_gpt_outcomes.csv}"
    local linkage="${LINKAGE_PATH:-$SAVE_PATH/clinical_trial_linkage/trial_linkages/outcome_labels/Merged_all_trial_linkage_outcome_df__FDA_updated.csv}"
    local news="${STUDIES_WITH_NEWS_PATH:-$SAVE_PATH/news_headlines/news_lfs.csv}"
    local thresholds="$SAVE_PATH/lf_each_thresh.csv" first=1
    # The stock price and amendments functions read the hand-merged release file when
    # LABELS_AND_TICKERS_PATH is set, else the stocks and amendments stage outputs. The amendments
    # threshold is a quantile over the rows of the file read, so the routes can differ (labeling/README.md).
    local -a side side_files
    if [ -n "${LABELS_AND_TICKERS_PATH:-}" ]; then
        side_files=("$LABELS_AND_TICKERS_PATH")
        side=(--LABELS_AND_TICKERS_PATH="$LABELS_AND_TICKERS_PATH")
    else
        side_files=("$SAVE_PATH/stock_labels.csv" "$SAVE_PATH/amendment_counts.csv")
        side=(--STOCK_PATH="${side_files[0]}" --AMENDMENTS_PATH="${side_files[1]}")
    fi
    for f in "$gpt" "$linkage" "$news" "${side_files[@]}"; do
        [ -e "$f" ] || { echo "error: $f not found; run the stage that writes it or set its variable (see ./pipeline.sh)" >&2; exit 1; }
    done
    # lfs.py builds some AACT file names as data_path + name, so the folder needs its trailing slash.
    # The first mode tunes the per-phase LF thresholds; later modes reuse them.
    for mode in ${LABEL_MODES:-RF}; do
        python labeling/lfs.py --get_thresholds="$([ $first = 1 ] && echo True || echo False)" \
            --LF_EACH_THRESH_PATH="$thresholds" --data_path="${DATA_PATH%/}/" --HINT_PATH="$HINT_PATH" \
            "${side[@]}" --GPT_PATH="$gpt" --LINKAGE_PATH="$linkage" \
            --STUDIES_WITH_NEWS_PATH="$news" --CTO_GOLD_PATH="$CTO_GOLD_PATH" \
            --label_mode="$mode" --profile="${PROFILE:-release}" --save_path="$SAVE_PATH" \
            ${SKIP_LIST:+--SKIP_LIST="$SKIP_LIST"}
        first=0
    done
}

[ $# -gt 0 ] || { usage; exit 0; }
for stage in "$@"; do
    case "$stage" in
        download|pubmed|linkage|news|stocks|amendments|labels) "stage_$stage" ;;
        -h|--help) usage ;;
        *) echo "error: unknown stage '$stage'" >&2; usage >&2; exit 1 ;;
    esac
done
