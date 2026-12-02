"""
Particle Swarm Optimization (PSO) untuk tuning hyperparameter 1D-CNN.

Partikel  : vektor kontinu 7 dimensi di ruang pencarian ternormalisasi.
Decoding  : setiap dimensi dipetakan ke hyperparameter (integer dibulatkan, learning rate skala log10,
            batch size dipilih dari daftar diskret).
Fitness   : Macro-F1 pada VALIDATION set (test set tidak pernah dipakai selama optimasi).
Update    : v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x);  x <- x + v
            inertia w menurun linear (w_max -> w_min), velocity clamping, posisi di-clip ke batas.
Stopping  : max_iter tercapai ATAU gbest tidak membaik > tol selama `patience` iterasi.
"""
import time
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from tensorflow.keras import callbacks
from src.model_cnn import build_1d_cnn

BATCH_CHOICES = [16, 32, 64, 128]

# name, low, high, type
SEARCH_SPACE = [
    ("filters_1", 16, 128, "int"),
    ("filters_2", 16, 128, "int"),
    ("kernel_size", 2, 7, "int"),
    ("dense_units", 16, 256, "int"),
    ("dropout_rate", 0.0, 0.5, "float"),
    ("log10_lr", -4.0, -2.0, "float"),
    ("batch_idx", 0, len(BATCH_CHOICES) - 1, "int"),
]


def decode_position(pos: np.ndarray) -> dict:
    hp = {}
    for (name, lo, hi, typ), val in zip(SEARCH_SPACE, pos):
        val = float(np.clip(val, lo, hi))
        if typ == "int":
            val = int(round(val))
        hp[name] = val
    return {
        "filters_1": hp["filters_1"],
        "filters_2": hp["filters_2"],
        "kernel_size": hp["kernel_size"],
        "dense_units": hp["dense_units"],
        "dropout_rate": round(hp["dropout_rate"], 3),
        "learning_rate": float(10 ** round(hp["log10_lr"], 3)),
        "batch_size": BATCH_CHOICES[hp["batch_idx"]],
    }


class PSOHyperparameterOptimizer:
    def __init__(
        self,
        n_particles: int = 8,
        max_iter: int = 10,
        w_max: float = 0.9,
        w_min: float = 0.4,
        c1: float = 1.5,
        c2: float = 1.5,
        v_max_frac: float = 0.2,
        eval_epochs: int = 20,
        eval_patience: int = 5,
        patience: int = 4,
        tol: float = 1e-4,
        seed: int = 42,
    ):
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w_max, self.w_min = w_max, w_min
        self.c1, self.c2 = c1, c2
        self.eval_epochs = eval_epochs
        self.eval_patience = eval_patience
        self.patience = patience
        self.tol = tol
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.lo = np.array([s[1] for s in SEARCH_SPACE], dtype=float)
        self.hi = np.array([s[2] for s in SEARCH_SPACE], dtype=float)
        self.v_max = v_max_frac * (self.hi - self.lo)
        self.cache = {}
        self.n_model_trainings = 0

    def config(self) -> dict:
        return {
            "n_particles": self.n_particles, "max_iter": self.max_iter,
            "w_max": self.w_max, "w_min": self.w_min, "c1": self.c1, "c2": self.c2,
            "v_max": self.v_max.round(4).tolist(), "eval_epochs": self.eval_epochs,
            "eval_patience": self.eval_patience, "stagnation_patience": self.patience,
            "tol": self.tol, "seed": self.seed,
            "max_evaluation_budget": self.n_particles * self.max_iter,
        }

    def _fitness(self, pos, X_tr, y_tr, X_va, y_va):
        hp = decode_position(pos)
        key = tuple(sorted(hp.items()))
        if key in self.cache:
            return self.cache[key], hp
        tf.keras.backend.clear_session()
        model = build_1d_cnn(
            input_shape=(X_tr.shape[1], X_tr.shape[2]),
            filters_1=hp["filters_1"], filters_2=hp["filters_2"], kernel_size=hp["kernel_size"],
            dense_units=hp["dense_units"], dropout_rate=hp["dropout_rate"],
            learning_rate=hp["learning_rate"], seed=self.seed,
        )
        es = callbacks.EarlyStopping(monitor="val_loss", patience=self.eval_patience, restore_best_weights=True)
        model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=self.eval_epochs,
                  batch_size=hp["batch_size"], callbacks=[es], verbose=0)
        preds = np.argmax(model.predict(X_va, verbose=0), axis=1)
        f1 = float(f1_score(y_va, preds, average="macro", zero_division=0))
        self.cache[key] = f1
        self.n_model_trainings += 1
        return f1, hp

    def optimize(self, X_tr, y_tr, X_va, y_va, label: str = ""):
        t0 = time.time()
        dim = len(SEARCH_SPACE)
        X = self.rng.uniform(self.lo, self.hi, size=(self.n_particles, dim))
        V = self.rng.uniform(-self.v_max, self.v_max, size=(self.n_particles, dim))

        pbest_pos = X.copy()
        pbest_fit = np.full(self.n_particles, -np.inf)
        gbest_pos, gbest_fit, gbest_hp = None, -np.inf, None
        history, particle_log = [], []
        stagnant = 0

        for it in range(1, self.max_iter + 1):
            fits = []
            for i in range(self.n_particles):
                f, hp = self._fitness(X[i], X_tr, y_tr, X_va, y_va)
                fits.append(f)
                particle_log.append({"iteration": it, "particle": i, "fitness": f, **hp})
                if f > pbest_fit[i]:
                    pbest_fit[i], pbest_pos[i] = f, X[i].copy()
            fits = np.array(fits)

            improved = False
            ib = int(np.argmax(pbest_fit))
            if pbest_fit[ib] > gbest_fit + self.tol:
                gbest_fit, gbest_pos = float(pbest_fit[ib]), pbest_pos[ib].copy()
                gbest_hp = decode_position(gbest_pos)
                improved = True
            stagnant = 0 if improved else stagnant + 1

            w = self.w_max - (self.w_max - self.w_min) * (it - 1) / max(1, self.max_iter - 1)
            history.append({
                "iteration": it, "gbest_fitness": gbest_fit,
                "iter_best_fitness": float(fits.max()), "iter_mean_fitness": float(fits.mean()),
                "iter_std_fitness": float(fits.std()), "inertia_w": round(w, 4),
                "n_model_trainings": self.n_model_trainings,
                "elapsed_sec": round(time.time() - t0, 1),
            })
            print(f" [PSO {label} seed {self.seed}] Iter {it:02d}/{self.max_iter} | gbest F1={gbest_fit:.4f} | "
                  f"iter best={fits.max():.4f} mean={fits.mean():.4f} | w={w:.3f} | {gbest_hp}", flush=True)

            if stagnant >= self.patience:
                print(f" [PSO {label} seed {self.seed}] Stop: gbest stagnan {self.patience} iterasi.", flush=True)
                break

            # Velocity-position update
            r1 = self.rng.random((self.n_particles, dim))
            r2 = self.rng.random((self.n_particles, dim))
            V = w * V + self.c1 * r1 * (pbest_pos - X) + self.c2 * r2 * (gbest_pos - X)
            V = np.clip(V, -self.v_max, self.v_max)
            X = X + V
            # batas: clip + pantulkan kecepatan
            out = (X < self.lo) | (X > self.hi)
            V[out] *= -0.5
            X = np.clip(X, self.lo, self.hi)

        return {
            "seed": self.seed, "label": label,
            "best_fitness": round(gbest_fit, 4), "best_hparams": gbest_hp,
            "best_position": gbest_pos.round(4).tolist(),
            "iterations_run": len(history), "n_model_trainings": self.n_model_trainings,
            "elapsed_sec": round(time.time() - t0, 2),
            "history": history, "particles": particle_log, "config": self.config(),
        }
