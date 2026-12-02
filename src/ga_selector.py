import time
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from src.model_cnn import build_1d_cnn


class GeneticSensorSelector:
    """GA biner 17-bit untuk seleksi channel sensor (kode Minggu 13, tidak diubah secara logika)."""

    def __init__(
        self,
        n_channels: int = 17,
        pop_size: int = 14,
        n_generations: int = 15,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        elitism_count: int = 2,
        alpha_penalty: float = 0.05,
        eval_epochs: int = 12,
        min_channels: int = 2,
        seed: int = 42
    ):
        self.n_channels = n_channels
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism_count = elitism_count
        self.alpha_penalty = alpha_penalty
        self.eval_epochs = eval_epochs
        self.min_channels = min_channels
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def _repair(self, chrom: np.ndarray) -> np.ndarray:
        if chrom.sum() < self.min_channels:
            zero_idx = np.where(chrom == 0)[0]
            chosen = self.rng.choice(zero_idx, size=self.min_channels - int(chrom.sum()), replace=False)
            chrom[chosen] = 1
        return chrom

    def _evaluate_fitness(self, chrom: np.ndarray, X_train, y_train, X_val, y_val) -> tuple:
        key = tuple(chrom.tolist())
        if key in self.cache:
            return self.cache[key]

        selected_idx = np.where(chrom == 1)[0]
        X_tr_sub = X_train[:, :, selected_idx]
        X_va_sub = X_val[:, :, selected_idx]

        tf.keras.backend.clear_session()
        model = build_1d_cnn(input_shape=(X_tr_sub.shape[1], len(selected_idx)), seed=self.seed)
        model.fit(X_tr_sub, y_train, epochs=self.eval_epochs, batch_size=64, verbose=0)
        preds = np.argmax(model.predict(X_va_sub, verbose=0), axis=1)
        val_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
        ratio = len(selected_idx) / self.n_channels

        fitness = val_f1 - self.alpha_penalty * ratio
        self.cache[key] = (fitness, val_f1, int(len(selected_idx)))
        return self.cache[key]

    def _tournament_select(self, pop, fitnesses, k: int = 3):
        idx = self.rng.choice(len(pop), size=k, replace=False)
        best = idx[np.argmax(fitnesses[idx])]
        return pop[best].copy()

    def _crossover(self, p1, p2):
        if self.rng.random() < self.crossover_rate:
            mask = self.rng.integers(0, 2, size=self.n_channels)
            c1 = np.where(mask == 1, p1, p2)
            c2 = np.where(mask == 1, p2, p1)
            return self._repair(c1), self._repair(c2)
        return p1.copy(), p2.copy()

    def _mutate(self, chrom):
        for i in range(self.n_channels):
            if self.rng.random() < self.mutation_rate:
                chrom[i] = 1 - chrom[i]
        return self._repair(chrom)

    def fit(self, X_train, y_train, X_val, y_val):
        start_time = time.time()
        pop = self.rng.integers(0, 2, size=(self.pop_size, self.n_channels))
        pop = np.array([self._repair(ind) for ind in pop])

        history = []
        best_chrom = None
        best_fitness = -np.inf
        best_val_f1 = 0.0
        stagnant_gens = 0

        for gen in range(1, self.n_generations + 1):
            eval_results = [self._evaluate_fitness(ind, X_train, y_train, X_val, y_val) for ind in pop]
            fitnesses = np.array([r[0] for r in eval_results])
            val_f1s = np.array([r[1] for r in eval_results])
            n_feats = np.array([r[2] for r in eval_results])

            gen_best_idx = int(np.argmax(fitnesses))
            if fitnesses[gen_best_idx] > best_fitness + 1e-4:
                best_fitness = float(fitnesses[gen_best_idx])
                best_val_f1 = float(val_f1s[gen_best_idx])
                best_chrom = pop[gen_best_idx].copy()
                stagnant_gens = 0
            else:
                stagnant_gens += 1

            print(
                f" [Seed {self.seed}] Gen {gen:02d}/{self.n_generations:02d} | "
                f"Best Fit: {fitnesses[gen_best_idx]:.4f} (Val F1: {val_f1s[gen_best_idx]:.4f}, "
                f"Sensor: {n_feats[gen_best_idx]}/{self.n_channels}) | Mean Fit: {np.mean(fitnesses):.4f}",
                flush=True
            )
            history.append({
                "generation": gen,
                "best_fitness": float(fitnesses[gen_best_idx]),
                "mean_fitness": float(np.mean(fitnesses)),
                "std_fitness": float(np.std(fitnesses)),
                "best_val_f1": float(val_f1s[gen_best_idx]),
                "selected_count": int(n_feats[gen_best_idx])
            })

            if stagnant_gens >= 5:
                print(f" [Seed {self.seed}] Early stopping pada generasi ke-{gen} (5 generasi stagnan).", flush=True)
                break

            elite_indices = np.argsort(fitnesses)[::-1][:self.elitism_count]
            new_pop = [pop[i].copy() for i in elite_indices]
            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(pop, fitnesses)
                p2 = self._tournament_select(pop, fitnesses)
                c1, c2 = self._crossover(p1, p2)
                new_pop.append(self._mutate(c1))
                if len(new_pop) < self.pop_size:
                    new_pop.append(self._mutate(c2))
            pop = np.array(new_pop)

        elapsed = time.time() - start_time
        return {
            "seed": self.seed,
            "best_chromosome": best_chrom.tolist(),
            "best_fitness": round(best_fitness, 4),
            "best_val_f1": round(best_val_f1, 4),
            "n_selected": int(best_chrom.sum()),
            "n_evaluations": len(self.cache),
            "elapsed_sec": round(elapsed, 2),
            "history": history
        }
