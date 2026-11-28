"""BERT-embedding + MLP baseline for trial outcome prediction.

Each trial's 'features' text is embedded by mean-pooling a BERT encoder's last hidden state; a
three-layer MLP is trained on the embeddings and bootstrapped weighted F1, PR-AUC and ROC-AUC are
printed per phase. Embeddings are cached in data/<model>_{train,valid,test}_embeddings.pkl;
pass --compute_embeddings to build them from --studies_csv first. Run from the baselines folder.
"""
import argparse
import copy
import os
import random

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

DATA_DIR = 'data'
SEED = 42
SPLIT_YEAR = 2022  # trials before this year train the MLP, later ones test it
MAX_TOKENS = 512  # longer texts are embedded in chunks of this many tokens
HIDDEN_DIM = 128
LEARNING_RATE = 1e-4
BATCH_SIZE = 32
EPOCHS = 100
PHASES = ['1', '2', '3']


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Ensure that all operations are deterministic on GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'


def make_mlp(input_dim, hidden_dim):
    """Three-layer MLP with Xavier-initialized weights and a sigmoid output."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class NN(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.fc3 = nn.Linear(hidden_dim, 1)
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.xavier_uniform_(self.fc2.weight)
            nn.init.xavier_uniform_(self.fc3.weight)

        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return torch.sigmoid(self.fc3(x))

    return NN()


def bootstrap_testing(y_prob, y_true, num_samples=100):
    """Bootstrapped (mean, std) of weighted F1, PR-AUC and ROC-AUC, scoring both classes one-hot.

    PR-AUC places each probability in the predicted class's column, and ROC-AUC is computed on
    the thresholded predictions.
    """
    y_pred = (y_prob > 0.5).astype(int)
    y_true = y_true.astype(int)
    y_true_multi = np.zeros((len(y_true), 2))
    y_true_multi[np.arange(len(y_true)), y_true] = 1
    y_pred_multi = np.zeros((len(y_pred), 2))
    y_pred_multi[np.arange(len(y_pred)), y_pred] = 1
    y_prob_multi = np.zeros((len(y_prob), 2))
    y_prob_multi[np.arange(len(y_prob)), y_pred] = y_prob

    f1s = []
    aps = []
    rocs = []
    for _ in range(num_samples):
        indices = np.random.choice(len(y_true), len(y_true), replace=True)
        f1s.append(f1_score(y_true_multi[indices], y_pred_multi[indices], average='weighted'))
        aps.append(average_precision_score(y_true_multi[indices], y_prob_multi[indices], average='weighted'))
        rocs.append(roc_auc_score(y_true_multi[indices], y_pred_multi[indices], average='weighted'))
    return np.mean(f1s), np.std(f1s), np.mean(aps), np.std(aps), np.mean(rocs), np.std(rocs)


def get_bert_embeddings(text, tokenizer, model, device):
    """Mean-pooled last hidden state of text; longer texts are embedded in MAX_TOKENS chunks and averaged."""
    inputs = tokenizer(text, return_tensors="pt", padding=True).to(device)
    if inputs['input_ids'].shape[1] > MAX_TOKENS:
        embeddings = []
        for i in range(0, inputs['input_ids'].shape[1], MAX_TOKENS):
            inputs_chunk = {k: v[:, i:i + MAX_TOKENS] for k, v in inputs.items()}
            outputs = model(**inputs_chunk)
            embeddings.append(outputs.last_hidden_state.mean(dim=1).squeeze().detach().cpu().numpy())
        return np.mean(embeddings, axis=0)
    outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().detach().cpu().numpy()


def embedding_paths(short_model_name, data_dir=DATA_DIR):
    return [os.path.join(data_dir, f'{short_model_name}_{split}_embeddings.pkl') for split in ('train', 'valid', 'test')]


def compute_embeddings(studies_csv, short_model_name, tokenizer, model, device, data_dir=DATA_DIR):
    """Split studies_csv by year, embed each trial's 'features' text and cache the three frames as pickles."""
    studies = pd.read_csv(studies_csv)
    train_data = studies[studies['year'] < SPLIT_YEAR].copy()
    test_data = studies[studies['year'] >= SPLIT_YEAR].copy()

    print('train')
    train_data['combined_embeddings'] = train_data['features'].apply(get_bert_embeddings, args=(tokenizer, model, device))
    # There is no separate validation split: model selection uses the training trials.
    valid_data = train_data
    print('test')
    test_data['combined_embeddings'] = test_data['features'].apply(get_bert_embeddings, args=(tokenizer, model, device))

    os.makedirs(data_dir, exist_ok=True)
    for df, path in zip((train_data, valid_data, test_data), embedding_paths(short_model_name, data_dir)):
        df.to_pickle(path)


def load_embeddings(short_model_name, data_dir=DATA_DIR):
    """Read the cached train, valid and test embedding frames, keeping the first row per nct_id."""
    return [pd.read_pickle(path).drop_duplicates(subset='nct_id') for path in embedding_paths(short_model_name, data_dir)]


def train_mlp(X_train, y_train, X_valid, y_valid, device, epochs=EPOCHS):
    """Train the MLP and return the copy with the lowest validation loss."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    nn_model = make_mlp(X_train.shape[1], HIDDEN_DIM).to(device)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.AdamW(nn_model.parameters(), lr=LEARNING_RATE)

    train_loader = DataLoader(TensorDataset(X_train, y_train.view(-1, 1)), batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(TensorDataset(X_valid, y_valid.view(-1, 1)), batch_size=BATCH_SIZE, shuffle=False)

    best_valid_loss = float('inf')
    best_model = copy.deepcopy(nn_model)
    for epoch in range(epochs):
        train_loss = 0.0
        valid_loss = 0.0
        nn_model.train()
        for data, target in train_loader:
            optimizer.zero_grad()
            output = nn_model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        nn_model.eval()
        with torch.no_grad():
            for data, target in valid_loader:
                output = nn_model(data)
                loss = criterion(output, target)
                valid_loss += loss.item()

        train_loss /= len(train_loader)
        valid_loss /= len(valid_loader)

        print(f'Epoch {epoch}, Train Loss: {train_loss:.4f}, Valid Loss: {valid_loss:.4f}')

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_model = copy.deepcopy(nn_model)
    return best_model


def predict(nn_model, X_test):
    """Predicted probabilities as an (n, 1) array."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    nn_model.eval()
    y_pred = []
    with torch.no_grad():
        for (data,) in DataLoader(TensorDataset(X_test), batch_size=BATCH_SIZE, shuffle=False):
            y_pred.extend(nn_model(data).cpu().numpy())
    return np.array(y_pred)


def report_by_phase(test_data):
    """Print bootstrapped metrics for each phase; a trial counts toward every phase its 'phase' text names."""
    for phase in PHASES:
        test_df_subset = test_data[test_data['phase'].str.lower().str.contains(phase)]
        target = test_df_subset['label'].values
        preds = test_df_subset['pred'].values
        f1_mean, f1_std, ap_mean, ap_std, roc_mean, roc_std = bootstrap_testing(preds, target)
        print(f"{phase}, {f1_mean:.3f}, {f1_std:.3f}, {ap_mean:.3f}, {ap_std:.3f}, {roc_mean:.3f}, {roc_std:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=str, default='dmis-lab/biobert-base-cased-v1.2',
                        help='Hugging Face encoder, e.g. microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract')
    parser.add_argument('--compute_embeddings', action='store_true',
                        help='embed --studies_csv and overwrite the cached pickles before training')
    parser.add_argument('--studies_csv', default='../test_studies.csv',
                        help="trials with 'year', 'features', 'nct_id', 'label' and 'phase' columns (for --compute_embeddings)")
    args = parser.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    short_model_name = args.model.split('/')[-1]
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # The encoder is loaded even when cached embeddings are reused, as in the original runs:
    # initializing any weights missing from the checkpoint draws from the seeded torch RNG,
    # so skipping this step would change the MLP's initialization.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)

    if args.compute_embeddings:
        compute_embeddings(args.studies_csv, short_model_name, tokenizer, model, device)
    train_data, valid_data, test_data = load_embeddings(short_model_name)

    X_train = torch.tensor(np.stack(train_data['combined_embeddings'].values)).float().to(device)
    X_valid = torch.tensor(np.stack(valid_data['combined_embeddings'].values)).float().to(device)
    X_test = torch.tensor(np.stack(test_data['combined_embeddings'].values)).float().to(device)
    y_train = torch.tensor(train_data['label'].values).float().to(device)
    y_valid = torch.tensor(valid_data['label'].values).float().to(device)

    best_model = train_mlp(X_train, y_train, X_valid, y_valid, device)
    test_data['pred'] = predict(best_model, X_test)
    report_by_phase(test_data)

    # save the predictions as csv
    test_data.to_csv(os.path.join(DATA_DIR, f'{short_model_name}_test_predictions.csv'), index=False)


if __name__ == '__main__':
    main()
