"""Train compact CNN, Transformer, and GNN models in JAX/Flax (CPU-tractable).
Resumable: skips fold-tuples already present in results/deep_metrics.csv."""
from __future__ import annotations
import sys, time, shutil
from pathlib import Path
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
import flax.linen as nn
import optax
from sklearn.metrics import balanced_accuracy_score, f1_score

DATA_DIR = Path("/sessions/exciting-admiring-albattani/mnt/Second_dataset")
CACHE = DATA_DIR / "cache_v2"; RESULTS = DATA_DIR / "results"; RESULTS.mkdir(exist_ok=True)
N_CLASSES = 3; N_EEG = 32; N_EMG = 5; WIN = 100

class EEGNet(nn.Module):
    n_classes: int = N_CLASSES; F1: int = 4; D: int = 2; F2: int = 8; dropout: float = 0.3
    @nn.compact
    def __call__(self, x, train=True):
        B = x.shape[0]
        x = nn.Conv(self.F1, (1, 16), padding="SAME")(x)
        x = nn.LayerNorm()(x)
        x = nn.Conv(self.F1*self.D, (N_EEG+N_EMG, 1), padding="VALID", feature_group_count=self.F1)(x)
        x = nn.LayerNorm()(x); x = nn.elu(x)
        x = nn.avg_pool(x, (1, 4), strides=(1, 4))
        x = nn.Dropout(self.dropout, deterministic=not train)(x)
        x = nn.Conv(self.F2, (1, 8), padding="SAME")(x)
        x = nn.LayerNorm()(x); x = nn.elu(x)
        x = nn.avg_pool(x, (1, 4), strides=(1, 4))
        x = nn.Dropout(self.dropout, deterministic=not train)(x)
        x = x.reshape(B, -1)
        return nn.Dense(self.n_classes)(x)

class TransformerEncoder(nn.Module):
    n_classes: int = N_CLASSES; n_tokens: int = 10; embed_dim: int = 32; n_heads: int = 2; n_layers: int = 2; dropout: float = 0.2
    @nn.compact
    def __call__(self, x, train=True):
        B, C, T, _ = x.shape
        x = jnp.squeeze(x, -1); x = jnp.transpose(x, (0, 2, 1))
        stride = T // self.n_tokens
        x = nn.Conv(self.embed_dim, (stride,), strides=(stride,), padding="VALID")(x)
        cls = self.param("cls", nn.initializers.normal(0.02), (1, 1, self.embed_dim))
        cls = jnp.broadcast_to(cls, (B, 1, self.embed_dim))
        x = jnp.concatenate([cls, x], axis=1)
        pos = jnp.arange(x.shape[1])[None, :, None]
        div = jnp.exp(jnp.arange(0, self.embed_dim, 2) * -(jnp.log(10000.0) / self.embed_dim))
        pe = jnp.zeros((1, x.shape[1], self.embed_dim))
        pe = pe.at[:, :, 0::2].set(jnp.sin(pos * div))
        pe = pe.at[:, :, 1::2].set(jnp.cos(pos * div))
        x = x + pe
        for _ in range(self.n_layers):
            y = nn.LayerNorm()(x)
            y = nn.MultiHeadDotProductAttention(num_heads=self.n_heads, qkv_features=self.embed_dim, dropout_rate=self.dropout, deterministic=not train)(y, y)
            x = x + y
            y = nn.LayerNorm()(x)
            y = nn.Dense(self.embed_dim*2)(y); y = nn.gelu(y); y = nn.Dropout(self.dropout, deterministic=not train)(y); y = nn.Dense(self.embed_dim)(y)
            x = x + y
        x = nn.LayerNorm()(x)
        return nn.Dense(self.n_classes)(x[:, 0])

class GNN(nn.Module):
    n_classes: int = N_CLASSES; embed_dim: int = 16; n_heads: int = 2; n_layers: int = 2; dropout: float = 0.2
    @nn.compact
    def __call__(self, x, train=True):
        B, C, T, _ = x.shape
        x = jnp.squeeze(x, -1)[..., None]
        x = nn.Conv(8, (5,), strides=(2,), padding="VALID")(x); x = nn.elu(x)
        x = nn.Conv(16, (5,), strides=(2,), padding="VALID")(x); x = nn.elu(x)
        x = jnp.mean(x, axis=2)
        x = nn.Dense(self.embed_dim)(x)
        for _ in range(self.n_layers):
            y = nn.LayerNorm()(x)
            y = nn.MultiHeadDotProductAttention(num_heads=self.n_heads, qkv_features=self.embed_dim, dropout_rate=self.dropout, deterministic=not train)(y, y)
            x = x + y
            y = nn.LayerNorm()(x); y = nn.Dense(self.embed_dim*2)(y); y = nn.gelu(y); y = nn.Dense(self.embed_dim)(y)
            x = x + y
        x = nn.LayerNorm()(x)
        graph = jnp.mean(x, axis=1)
        return nn.Dense(self.n_classes)(graph)

MODELS = {"cnn": EEGNet, "transformer": TransformerEncoder, "gnn": GNN}

def cross_entropy(logits, labels):
    one_hot = jax.nn.one_hot(labels, N_CLASSES)
    return -jnp.sum(jax.nn.log_softmax(logits) * one_hot, axis=-1).mean()

def downsample(X, factor=5):
    N, C, T = X.shape
    Tk = (T // factor) * factor
    return X[:, :, :Tk].reshape(N, C, Tk // factor, factor).mean(axis=-1)

def load_all_data(task):
    Xs, ys, subj = [], [], []
    for p in range(1, 13):
        d = np.load(CACHE / ("P" + str(p) + ".npz"))
        v = d["valid_mask"]
        eeg = d["eeg"][v]; emg = d["emg"][v]
        x = np.concatenate([eeg, emg], axis=1).astype(np.float32)
        x = downsample(x, factor=5)
        y = d["y_weight"][v] if task == "weight" else d["y_surface"][v]
        Xs.append(x); ys.append(y); subj.append(np.full(len(x), p, dtype=np.int8))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(subj)

def run_fold(model_name, task, heldout, X, y, subj, n_epochs=4, batch_size=1024, seed=0):
    Model = MODELS[model_name]
    model = Model()
    test_mask = subj == heldout
    Xtr, ytr = X[~test_mask], y[~test_mask]
    Xte, yte = X[test_mask], y[test_mask]
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-6
    Xtr_n = ((Xtr - mu)/sd)[..., None].astype(np.float32)
    Xte_n = ((Xte - mu)/sd)[..., None].astype(np.float32)
    Xtr_j = jnp.asarray(Xtr_n); ytr_j = jnp.asarray(ytr.astype(np.int32))
    key = jax.random.PRNGKey(seed)
    params = model.init(key, Xtr_j[:2])["params"]
    opt = optax.adamw(1e-3, weight_decay=1e-4)
    opt_state = opt.init(params)
    @jax.jit
    def step(params, opt_state, xb, yb, key):
        def loss_fn(p):
            logits = model.apply({"params": p}, xb, train=True, rngs={"dropout": key})
            return cross_entropy(logits, yb)
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss
    n_full = (len(Xtr_j) // batch_size) * batch_size
    for ep in range(n_epochs):
        key, perm_key, drop_key = jax.random.split(key, 3)
        order = np.asarray(jax.random.permutation(perm_key, len(Xtr_j)))[:n_full]
        for i in range(0, n_full, batch_size):
            sel = order[i:i+batch_size]
            xb = Xtr_j[sel]; yb = ytr_j[sel]
            params, opt_state, loss = step(params, opt_state, xb, yb, drop_key)
        loss.block_until_ready()
    Xte_j = jnp.asarray(Xte_n)
    @jax.jit
    def fwd(params, xb): return model.apply({"params": params}, xb, train=False)
    preds = []
    for i in range(0, len(Xte_j), batch_size):
        xb = Xte_j[i:i+batch_size]
        logits = fwd(params, xb)
        preds.append(np.asarray(jnp.argmax(logits, axis=-1)))
    yp = np.concatenate(preds)
    return dict(model=model_name, task=task, held_out_subject=int(heldout),
                n_test=int(test_mask.sum()),
                balanced_accuracy=float(balanced_accuracy_score(yte, yp)),
                f1_macro=float(f1_score(yte, yp, average="macro")))

def main():
    if len(sys.argv) < 3:
        print("usage: 03_deep_models.py <cnn|transformer|gnn> <weight|surface> [<subj|all>]")
        return
    model_name, task = sys.argv[1], sys.argv[2]
    fold_arg = sys.argv[3] if len(sys.argv) > 3 else "all"
    out_csv = RESULTS / "deep_metrics.csv"
    done_folds = set()
    if out_csv.exists():
        df_old = pd.read_csv(out_csv)
        done_folds = set(zip(df_old["model"].astype(str), df_old["task"].astype(str), df_old["held_out_subject"].astype(int)))
    print("loading", task, model_name, fold_arg, "done=" + str(len(done_folds)), flush=True)
    X, y, subj = load_all_data(task)
    print("X", X.shape, flush=True)
    folds = list(range(1, 13)) if fold_arg == "all" else [int(fold_arg)]
    for h in folds:
        if (model_name, task, h) in done_folds:
            print("skip P" + str(h), flush=True)
            continue
        t = time.time()
        r = run_fold(model_name, task, h, X, y, subj)
        print("P" + str(h) + ": bal=" + format(r["balanced_accuracy"], ".3f") + " f1=" + format(r["f1_macro"], ".3f") + " (" + format(time.time()-t, ".1f") + "s)", flush=True)
        df_new = pd.DataFrame([r])
        if out_csv.exists():
            df_combined = pd.concat([pd.read_csv(out_csv), df_new], ignore_index=True)
        else:
            df_combined = df_new
        tmp = Path("/tmp") / "deep_metrics.csv"
        df_combined.to_csv(tmp, index=False)
        shutil.move(str(tmp), str(out_csv))
        done_folds.add((model_name, task, h))
    if out_csv.exists():
        n_total = len(pd.read_csv(out_csv))
        print("done; total rows in CSV:", n_total, flush=True)

if __name__ == "__main__":
    main()
