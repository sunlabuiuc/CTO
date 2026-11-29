"""Ask an LLM to summarise each trial's top-2 PubMed abstracts and predict its outcome.

The default backend is a local Hugging Face model behind vLLM's OpenAI-compatible server:

    bash serve_local_llm.sh                      # vllm serve Qwen/Qwen3.8-27B on localhost:8000
    python get_llm_predictions.py --save_path <SAVE_PATH>

`--backend openai` / `--backend azure` keep the hosted OpenAI options. Each reply is saved as
<nct_id>_gpt_response.json (or .txt when it is not valid JSON) under
<SAVE_PATH>/llm_predictions_on_pubmed/gpt_responses, and the settings of the run are written to
llm_run_config.json next to that folder.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from tqdm import tqdm

PROMPT = """
You are given the following PubMed abstracts for a clinical trial [NCT ID]. Your task is to use summarize important values of the trial into a json format. After summarization, you must predict the trial outcome. 

Guidelines:
- **Completeness**: Ensure there are no missing statistical tests and descriptions in JSON output.
- **Data Verification**: Before concluding the final answer, always verify that your observations align with the original trial description. Do not create any new information or hallucinate.

Additionally, generate 3 trial relevant questions and answers from the given abstracts. The questions should have two kinds of answers. One is a short descriptive sentence answering the question. The second is a set of five options, of which one is correct. 

Guidelines for the questions and answers:
- The questions shouldn't be on the trial outcome.
- Strictly use only the provided PubMed abstracts to generate questions and answers.
- Correctness is very important and do not hallucinate.
- Multiple answers cannot be correct. Only one of the options should be correct.

Output Format:
{
    "description": <string of text summary of the trial outcome>,
    "extracted features": [
        {
        "description: <string, text describing the feature extracted: e.g. "platelet response", "number of participants", "confidence interval", "p-value", "number", "study design">
        "value": <float or string of the values of above description>
        }, ... # can repeat as many times as needed
    ]
    "questions" : [
        {
            "question": <string, Description of the question>,
            "answer": <string, Description of the answer>,
            "options": [
                <optionA>,
                <optionB>,
                <optionC>,
                <optionD>,
                <optionE>
            ],
            "correct_option": <string, must be one of the options>
        }, ... # can repeat as many times as needed
    ],
    "outcome": <string, must either "success", "fail", "unsure">,
    "outcome reasoning": <string, reasoning as to why you predicted the outcome. Most trials succeed if the primary p-value < 0.05>
}

Notes for final output (Do not deviate from these instructions):
- Ensure the final answer format is a valid JSON dictionary.
- Strictly adhere to the JSON format and DO NOT include any additional text with the response.
- Ensure all "value" are of float or string ONLY  

Here is the title of the clinical trial. 

[CLINICAL TRIAL TITLE]

Here is the list of PubMed abstracts in the format of Metadata followed by Abstract: 

[ABSTRACT]

Begin!
"""

BACKENDS = ('vllm', 'openai', 'azure')
DEFAULT_MODEL = {'vllm': 'Qwen/Qwen3.8-27B', 'openai': 'gpt-3.5-turbo'}
DEFAULT_BASE_URL = 'http://localhost:8000/v1'

# Sampling settings from the Qwen3.8 model card, for thinking and non-thinking (instruct) mode.
# The hosted backends keep the original temperature of 0.2.
LOCAL_SAMPLING = {
    True: {'temperature': 1.0, 'top_p': 0.95, 'presence_penalty': 0.0, 'top_k': 20, 'min_p': 0.0},
    False: {'temperature': 0.7, 'top_p': 0.8, 'presence_penalty': 1.5, 'top_k': 20, 'min_p': 0.0},
}
HOSTED_TEMPERATURE = 0.2


def build_prompt(row):
    """The prompt for one row of the top-2 table: trial id, official title and up to two abstracts."""
    abstract_string = ''
    for k in range(1, 3):
        if row[f'top_{k}_similar_article_title'] == '':
            continue
        abstract_string += f'Reference type: {row[f"top_{k}_similar_article_type"]} \n\
        Title: {row[f"top_{k}_similar_article_title"]} \n\
        Journal: {row[f"top_{k}_similar_article_journal"]} \n\
        Date of Publication: {row[f"top_{k}_similar_article_pub_date"]} \n\
        Abstract: {row[f"top_{k}_similar_article_abstract"]} \n\n'
    prompt = PROMPT.replace('[NCT ID]', row['nct_id'])
    prompt = prompt.replace('[CLINICAL TRIAL TITLE]', row['official_title'])
    return prompt.replace('[ABSTRACT]', abstract_string)


REASONING_EFFORTS = ('xhigh', 'medium', 'low')


def request_options(backend, thinking=True, temperature=None, max_tokens=None, seed=None, json_mode=False,
                    reasoning_effort=None):
    """Keyword arguments for chat.completions.create, apart from model and messages.

    vLLM takes the model-card sampling settings (top_k, min_p and the chat-template switches for
    thinking and reasoning effort go in extra_body); the hosted backends send only a temperature, as
    before. reasoning_effort=None leaves the chat template's default (xhigh for Qwen3.8)."""
    if backend != 'vllm':
        options = {'temperature': HOSTED_TEMPERATURE if temperature is None else temperature}
        if max_tokens is not None:
            options['max_tokens'] = max_tokens
        return options
    sampling = dict(LOCAL_SAMPLING[bool(thinking)])
    if temperature is not None:
        sampling['temperature'] = temperature
    options = {
        'temperature': sampling['temperature'],
        'top_p': sampling['top_p'],
        'presence_penalty': sampling['presence_penalty'],
        'extra_body': {
            'top_k': sampling['top_k'],
            'min_p': sampling['min_p'],
            'chat_template_kwargs': {'enable_thinking': bool(thinking)},
        },
    }
    if thinking and reasoning_effort is not None:
        options['extra_body']['chat_template_kwargs']['reasoning_effort'] = reasoning_effort
    if max_tokens is not None:
        options['max_tokens'] = max_tokens
    if seed is not None:
        options['seed'] = seed
    if json_mode:
        options['response_format'] = {'type': 'json_object'}
    return options


def reasoning_text(message):
    """The reasoning a vLLM server with a reasoning parser returns beside the answer, or ''."""
    extra = getattr(message, 'model_extra', None) or {}
    for name in ('reasoning', 'reasoning_content'):
        value = getattr(message, name, None) or extra.get(name)
        if value:
            return str(value).strip()
    return ''


def answer_text(message):
    """The final answer of a chat message. A server without a reasoning parser leaves the
    <think>...</think> block in the content, so drop it here too."""
    content = message.content or ''
    if '</think>' in content:
        content = content.split('</think>', 1)[1]
    return content.strip()


def query_trial(llm, model_name, options, nct_id, prompt, save_path):
    """Send one prompt and save the reply (and the model's reasoning, when it returns any, as
    <nct_id>_gpt_reasoning.txt). Returns 'json', 'text', or None when the request failed."""
    try:
        completion = llm.chat.completions.create(
            model=model_name,
            messages=[{'role': 'user', 'content': prompt}],
            **options,
        )
        message = completion.choices[0].message
        response = answer_text(message)
        reasoning = reasoning_text(message)
    except Exception as e:
        print('Error in:', nct_id, type(e).__name__, e)
        return None
    if reasoning:
        with open(os.path.join(save_path, f'{nct_id}_gpt_reasoning.txt'), 'w') as f:
            f.write(reasoning)
    try:
        response_dict = json.loads(response)
    except Exception:
        print('Reply for', nct_id, 'is not valid JSON; saving as a text file')
        with open(os.path.join(save_path, f'{nct_id}_gpt_response.txt'), 'w') as f:
            f.write(response)
        return 'text'
    with open(os.path.join(save_path, f'{nct_id}_gpt_response.json'), 'w') as f:
        json.dump(response_dict, f)
    return 'json'


def main(top_2_pubmed_path, save_path, model_name, llm, upd_nct=None, dev=False, azure=False,
         temperature=HOSTED_TEMPERATURE, options=None, concurrency=1):
    """Query the LLM for every trial in upd_nct (every trial when upd_nct is None) that has at least
    one top-2 abstract, with up to `concurrency` requests in flight. dev sends at most 10 requests.
    options overrides the request settings (see request_options); otherwise only `temperature` is
    sent. azure is accepted for backward compatibility and unused."""
    pubmed_df = pd.read_csv(top_2_pubmed_path)
    print('length of pubmed_df:', len(pubmed_df))
    pubmed_df = pubmed_df.fillna('')
    if options is None:
        options = {'temperature': temperature}
    wanted = None if upd_nct is None else set(upd_nct)
    existing = set(os.listdir(save_path))

    work, new_nctid_list, upd_nctid_list = [], [], []
    for _, row in pubmed_df.iterrows():
        nct_id = row['nct_id']
        if wanted is not None and nct_id not in wanted:
            continue
        if row['top_1_similar_article_title'] == '':
            print('No similar article found for:', nct_id)
            continue
        if f'{nct_id}_gpt_response.json' in existing or f'{nct_id}_gpt_response.txt' in existing:
            upd_nctid_list.append(nct_id)
        else:
            new_nctid_list.append(nct_id)
        work.append((nct_id, build_prompt(row)))
    if dev:
        print('Development mode: at most 10 requests')
        work = work[:10]

    def run(item):
        return query_trial(llm, model_name, options, item[0], item[1], save_path)

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        results = list(tqdm(pool.map(run, work), total=len(work)))
    print(f"Saved {results.count('json')} JSON and {results.count('text')} text replies; "
          f"{results.count(None)} requests failed")

    # log all updated and new nct_id with date to a log file two folders above the replies (SAVE_PATH)
    log_path = os.path.dirname(os.path.dirname(os.path.normpath(save_path)))
    with open(os.path.join(log_path, 'gpt_response_updated_new_nct_id.txt'), 'a') as f:
        f.write('====================\n')
        f.write(f'Update time: {time.ctime()}\n')
        f.write('Following nct_ids GPT responses are updated:\n')
        f.write(f'Updated nct_ids: {upd_nctid_list} \n')
        f.write('Following nct_ids GPT responses are new:\n')
        f.write(f'New nct_ids: {new_nctid_list} \n')
    return results


def read_nct_ids(path):
    """nct ids from a CSV with an nct_id column, or from a text file with one id per line."""
    if path.endswith('.csv'):
        return list(pd.read_csv(path)['nct_id'])
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--save_path', type=str, default=None, help='Path to save the LLM decisions')
    parser.add_argument('--backend', choices=BACKENDS, default='vllm',
                        help='vllm (default): a local model behind an OpenAI-compatible server; '
                             'openai: OPENAI_API_KEY; azure: AZURE_OPENAI_* variables')
    parser.add_argument('--azure', action='store_true', help='Same as --backend azure (kept for old scripts)')
    parser.add_argument('--model', type=str, default=None,
                        help='Model name as the server knows it (default Qwen/Qwen3.8-27B for vllm, '
                             'gpt-3.5-turbo for openai, $AZURE_OPENAI_DEPLOYMENT for azure)')
    parser.add_argument('--base_url', type=str, default=os.getenv('LLM_BASE_URL', DEFAULT_BASE_URL),
                        help='vllm backend: server URL (default $LLM_BASE_URL or http://localhost:8000/v1)')
    parser.add_argument('--thinking', action=argparse.BooleanOptionalAction, default=True,
                        help='vllm backend: let the model think before answering (default on; --no-thinking to turn off)')
    parser.add_argument('--reasoning_effort', choices=REASONING_EFFORTS, default=None,
                        help='vllm backend with thinking: reasoning depth (default: the chat template default, xhigh for Qwen3.8)')
    parser.add_argument('--temperature', type=float, default=None,
                        help='Override the sampling temperature (model-card value for vllm, 0.2 otherwise)')
    parser.add_argument('--max_tokens', type=int, default=None, help='Cap on generated tokens per reply')
    parser.add_argument('--seed', type=int, default=0, help='vllm backend: per-request sampling seed')
    parser.add_argument('--json_mode', action=argparse.BooleanOptionalAction, default=True,
                        help='vllm backend: constrain the answer to valid JSON (default on)')
    parser.add_argument('--timeout', type=float, default=3 * 3600,
                        help='vllm backend: seconds to wait for one reply, queueing included (default 3 hours)')
    parser.add_argument('--concurrency', type=int, default=None,
                        help='Requests in flight (default 64 for vllm, 1 for the hosted backends)')
    parser.add_argument('--nct_ids', type=str, default=None,
                        help='Only these trials: a CSV with an nct_id column or a text file of ids. '
                             'Default: updated_new_nct_id.npy if present, else every trial.')
    parser.add_argument('--responses_dir', type=str, default=None,
                        help='Folder for the replies (default <save_path>/llm_predictions_on_pubmed/gpt_responses)')
    parser.add_argument('--dev', action='store_true', help='Run in development mode (at most 10 requests)')
    return parser


def make_client(args):
    """(client, model_name) for the chosen backend. Keys come from the environment only."""
    from openai import OpenAI, AzureOpenAI
    if args.backend == 'vllm':
        # A thinking reply on a busy GPU can take far longer than the SDK's 10-minute default, and a
        # timed-out request is retried from scratch, so the local backend waits up to --timeout.
        return OpenAI(base_url=args.base_url, api_key=os.getenv('LLM_API_KEY', 'EMPTY'), timeout=args.timeout), \
            args.model or DEFAULT_MODEL['vllm']
    if args.backend == 'azure':
        deployment = os.getenv('AZURE_OPENAI_DEPLOYMENT')
        client = AzureOpenAI(api_key=os.getenv('AZURE_OPENAI_API_KEY'),
                             azure_endpoint=os.getenv('OPENAI_API_BASE'),
                             azure_deployment=deployment,
                             api_version=os.getenv('OPENAI_API_VERSION'))
        return client, args.model or deployment
    return OpenAI(api_key=os.getenv('OPENAI_API_KEY')), args.model or DEFAULT_MODEL['openai']


def write_run_config(path, args, model_name, options, served_models):
    config = {
        'backend': args.backend,
        'model': model_name,
        'served_models': served_models,
        'base_url': args.base_url if args.backend == 'vllm' else None,
        'thinking': bool(args.thinking) if args.backend == 'vllm' else None,
        'request_options': options,
        'concurrency': args.concurrency,
        'nct_ids': args.nct_ids,
        'written_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)
    return config


if __name__ == '__main__':
    args = build_parser().parse_args()
    if args.azure:
        args.backend = 'azure'
    if args.save_path is None:
        raise ValueError('Please provide the path to save the LLM decisions')
    if args.backend == 'openai' and os.getenv('OPENAI_API_KEY') is None:
        raise ValueError('Please set the OPENAI_API_KEY')
    if args.backend == 'azure' and os.getenv('AZURE_OPENAI_API_KEY') is None:
        raise ValueError('Please set the AZURE_OPENAI_API_KEY')
    if args.concurrency is None:
        args.concurrency = 64 if args.backend == 'vllm' else 1

    llm_dir = os.path.join(args.save_path, 'llm_predictions_on_pubmed')
    top_2_pubmed_path = os.path.join(llm_dir, 'top_2_extracted_pubmed_articles.csv')
    save_path = args.responses_dir or os.path.join(llm_dir, 'gpt_responses')
    os.makedirs(save_path, exist_ok=True)

    if args.nct_ids:
        upd_nct = read_nct_ids(args.nct_ids)
    elif os.path.exists(os.path.join(llm_dir, 'updated_new_nct_id.npy')):
        upd_nct = list(np.load(os.path.join(llm_dir, 'updated_new_nct_id.npy'), allow_pickle=True))
    else:
        upd_nct = None

    print('Initializing LLM')
    llm, model_name = make_client(args)
    options = request_options(args.backend, thinking=args.thinking, temperature=args.temperature,
                              max_tokens=args.max_tokens, seed=args.seed, json_mode=args.json_mode,
                              reasoning_effort=args.reasoning_effort)
    served = None
    if args.backend == 'vllm':
        served = [m.id for m in llm.models.list().data]
        if model_name not in served:
            raise ValueError(f'{model_name} is not served at {args.base_url} (serving {served})')
    write_run_config(os.path.join(os.path.dirname(os.path.normpath(save_path)), 'llm_run_config.json'),
                     args, model_name, options, served)
    main(top_2_pubmed_path, save_path, model_name, llm, upd_nct, args.dev,
         options=options, concurrency=args.concurrency)
