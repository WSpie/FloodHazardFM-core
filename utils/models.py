"""Terrain -> max-depth baseline GNN, with a switchable encoder so GraphSAGE and an edge-aware GAT can be compared head to head."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv


class FloodGNN(nn.Module):
    # one encoder, two flavors: "sage" ignores edge_attr, "gat" reads the elevation/HAND drop on each edge
    def __init__(self, in_dim=8, hidden=64, layers=4, conv="sage", edge_dim=2, heads=4):
        super().__init__()
        self.conv = conv
        self.convs = nn.ModuleList()
        for l in range(layers):
            i = in_dim if l == 0 else hidden
            if conv == "sage":
                self.convs.append(SAGEConv(i, hidden))
            elif conv == "gat":
                self.convs.append(GATConv(i, hidden // heads, heads=heads, edge_dim=edge_dim))
            else:
                raise ValueError(f"unknown conv: {conv}")
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, edge_index, edge_attr=None):
        for conv in self.convs:
            x = conv(x, edge_index, edge_attr=edge_attr) if self.conv == "gat" else conv(x, edge_index)
            x = F.relu(x)
        return self.head(x).squeeze(-1)


class RainEncoder(nn.Module):
    # hourly rainfall series -> small embedding; two strided convs then mean+max pool
    def __init__(self, emb=16):
        super().__init__()
        self.c1 = nn.Conv1d(1, 16, kernel_size=7, stride=4, padding=3)
        self.c2 = nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3)
        self.out = nn.Linear(64, emb)

    def forward(self, s):                      # s: (N, H)
        h = F.relu(self.c2(F.relu(self.c1(s.unsqueeze(1)))))
        h = torch.cat([h.mean(dim=2), h.max(dim=2).values], dim=1)
        return F.relu(self.out(h))


class FloodGNN2(nn.Module):
    # SAGE backbone with two heads (wet logit + depth) and an optional rain-series encoder
    def __init__(self, static_dim, scalar_dim=0, series=False, emb=16, hidden=64, layers=4):
        super().__init__()
        self.enc = RainEncoder(emb) if series else None
        in_dim = static_dim + scalar_dim + (emb if series else 0)
        self.convs = nn.ModuleList(
            [SAGEConv(in_dim if l == 0 else hidden, hidden) for l in range(layers)])
        self.head_depth = nn.Linear(hidden, 1)
        self.head_wet = nn.Linear(hidden, 1)

    def forward(self, x_static, edge_index, rain_scalar=None, rain_series=None):
        parts = [x_static]
        if rain_scalar is not None:
            parts.append(rain_scalar)
        if self.enc is not None:
            parts.append(self.enc(rain_series))
        h = torch.cat(parts, dim=1)
        for conv in self.convs:
            h = F.relu(conv(h, edge_index))
        return self.head_depth(h).squeeze(-1), self.head_wet(h).squeeze(-1)


def train_eval2(x_static, edge_index, target, train_mask, val_mask,
                rain_scalar=None, rain_series=None, series=False,
                layers=4, hidden=64, emb=16, lr=1e-3, epochs=200, seed=0, eval_every=5):
    # two-head training: BCE on wet/dry + MSE on wet-cell depth; returns hard-gated log-depth
    torch.manual_seed(seed)
    device = x_static.device
    model = FloodGNN2(x_static.size(1), rain_scalar.size(1) if rain_scalar is not None else 0,
                      series=series, emb=emb, hidden=hidden, layers=layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y = target.to(device)
    wet = (y > 0).float()
    tr = torch.as_tensor(train_mask, device=device)
    va = torch.as_tensor(val_mask, device=device)

    def loss_on(mask, pd_, pw_):
        mse = F.mse_loss(pd_[mask & (wet > 0)], y[mask & (wet > 0)])
        bce = F.binary_cross_entropy_with_logits(pw_[mask], wet[mask])
        return mse + bce

    best_val, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pd_, pw_ = model(x_static, edge_index, rain_scalar, rain_series)
        loss_on(tr, pd_, pw_).backward()
        opt.step()
        if ep % eval_every == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                pd_, pw_ = model(x_static, edge_index, rain_scalar, rain_series)
                vloss = loss_on(va, pd_, pw_).item()
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pd_, pw_ = model(x_static, edge_index, rain_scalar, rain_series)
        pred = torch.where(torch.sigmoid(pw_) > 0.5, F.relu(pd_), torch.zeros_like(pd_))
    return pred.cpu(), best_val


def spatial_folds(lat, lng, k=5, grid=10, seed=0):
    # assign every cell to one of k folds by spatial block, so each fold is tested exactly once
    rng = np.random.default_rng(seed)
    bx = np.clip(((lng - lng.min()) / (np.ptp(lng) + 1e-9) * grid).astype(int), 0, grid - 1)
    by = np.clip(((lat - lat.min()) / (np.ptp(lat) + 1e-9) * grid).astype(int), 0, grid - 1)
    block = bx * grid + by
    ids = np.unique(block)
    rng.shuffle(ids)
    block_fold = {b: i % k for i, b in enumerate(ids)}  # round-robin shuffled blocks -> balanced, area-wide folds
    return np.array([block_fold[b] for b in block])


def train_eval(data, target, train_mask, val_mask, conv="sage",
               layers=4, hidden=64, lr=1e-3, epochs=200, seed=0, eval_every=5):
    # full-graph training; keep the weights with the lowest val loss (best checkpoint), then predict every node
    torch.manual_seed(seed)
    device = data.x.device
    model = FloodGNN(in_dim=data.x.size(1), hidden=hidden, layers=layers, conv=conv).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y = target.to(device)
    tr = torch.as_tensor(train_mask, device=device)
    va = torch.as_tensor(val_mask, device=device)
    best_val, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pred = model(data.x, data.edge_index, data.edge_attr)
        F.mse_loss(pred[tr], y[tr]).backward()
        opt.step()
        if ep % eval_every == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vloss = F.mse_loss(model(data.x, data.edge_index, data.edge_attr)[va], y[va]).item()
            if vloss < best_val or best_state is None:  # always keep a state, even if every vloss is nan
                best_val = vloss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, data.edge_index, data.edge_attr).cpu()
    return pred, best_val


def metrics(pred_log, true_log, mask):
    # error both in feet (undo log1p) and in the log space the model trains on; ft RMSE is tail-driven, log is steadier
    # r2 normalizes by the local variance, so scores are comparable across areas with different depth spread
    pl = np.asarray(pred_log)[mask]
    tl = np.asarray(true_log)[mask]
    p, t = np.expm1(pl), np.expm1(tl)
    def r2(a, b):
        return float(1.0 - np.sum((a - b) ** 2) / np.sum((b - b.mean()) ** 2))
    return {
        "rmse_ft": float(np.sqrt(np.mean((p - t) ** 2))),
        "mae_ft": float(np.mean(np.abs(p - t))),
        "r2_ft": r2(p, t),
        "rmse_log": float(np.sqrt(np.mean((pl - tl) ** 2))),
        "mae_log": float(np.mean(np.abs(pl - tl))),
        "r2_log": r2(pl, tl),
    }
