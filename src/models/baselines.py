"""Baseline estimators and CPU LSTM training on already scaled historical windows."""
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def tree_model(name, seed, threads):
    if name == "RF":
        return RandomForestRegressor(n_estimators=800, min_samples_leaf=8, random_state=seed, n_jobs=threads)
    if name == "GBM":
        return GradientBoostingRegressor(n_estimators=600, learning_rate=.1, max_depth=3,
                                         min_samples_leaf=8, random_state=seed)
    if name in ("LightGBM", "Stacking"):
        return LGBMRegressor(n_estimators=300, learning_rate=.05, num_leaves=15, max_depth=5,
                             min_child_samples=20, objective="regression", random_state=seed,
                             n_jobs=threads, verbosity=-1)
    raise ValueError(name)


class LSTMRegressor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.lstm = nn.LSTM(channels, 64, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(.2)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        hidden, _ = self.lstm(x)
        return self.output(self.dropout(hidden[:, -1]))


def sequence_input(measurements, calendar, missing):
    calendar = calendar.copy()
    calendar[:, :, 4] /= 12  # month is known and has fixed range 1..12
    return np.concatenate([measurements, calendar, missing], axis=2).astype(np.float32, copy=False)


def predict_lstm(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch) for batch in torch.from_numpy(x).split(32)]).numpy()


def train_lstm(x, y, train, validation, policy):
    torch.manual_seed(policy["model_seed"])
    model = LSTMRegressor(x.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    criterion = nn.MSELoss()
    dataset = TensorDataset(torch.from_numpy(x[train]), torch.from_numpy(y[train]))
    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=policy["dataloader_workers"])
    best_loss, best_epoch = float("inf"), 0
    log = []
    for epoch in range(1, policy["max_epochs"]+1):
        start = perf_counter()
        model.train()
        total = 0.
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(inputs)
        val_loss = float(np.mean((predict_lstm(model, x[validation]) - y[validation])**2))
        if not np.isfinite(val_loss):
            raise ValueError("Nonfinite LSTM validation loss")
        if val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            weights = deepcopy(model.state_dict())
        log.append({"epoch": epoch, "train_mse_scaled": total/len(dataset), "validation_mse_scaled": val_loss,
                    "elapsed_seconds": perf_counter()-start})
        if epoch-best_epoch >= policy["patience"]:
            break
    model.load_state_dict(weights)
    return model, best_epoch, log
