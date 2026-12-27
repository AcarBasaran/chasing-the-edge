"""Mock harness v2: per-level skill with spill-over, fitted to the real fixed-grader runs.

Why a second mock: in samplers/mock.py one global skill rises with any training, so training level L helps
every level equally. That cannot reproduce the bandit's self-reward loop, where the trained level rises
most. Here every level has its own competence c_L:

    a_L      = logit of the level's mean success (in units of pmax), problems spread around it by sd
    p_L      = pmax * mean_i sigmoid(a_L - sd * z_i)
    phi_j    = mean_i [1 - p^G - (1 - p)^G]                   (share of GRPO groups with a gradient at level j)
    D_L      = min(1, sum_j q_j * phi_j * K(L - j))           (q_j = share of the batch at level j)
    a_L     += eta * D_L * (A_L - a_L)                         (move toward the level's ceiling A_L)
    A_L      = A_11 - slope_A * (L - 11)                       (harder levels level off lower)
    K(0) = 1,  K(d) = k_up^d (d > 0, trained level below L),  K(-d) = k_dn^d

Why this form: in the real runs a trained level rises fast and then levels off at a level-specific value
(fixed band, last 10 steps: op 11 0.86, op 12 0.80, op 13 0.67, op 14 0.57), and a level at ~0 success
still rises quickly from training on its neighbours (fixed band op 13: 0.01 -> 0.28 in 5 steps). A first
version with one shared ceiling and unbounded growth could not fit this (RMSE 0.10-0.19; kept in git history).

The parameters are FITTED, open loop, to the logged per-step success rates of the seven column-B runs
(fixed band, tau=0.1/0.3/0.5, window, uniform op 2-20, range control): we feed each run's real batch
composition q_j(t) and minimise the error between predicted and logged p_L(t). No bandit run is used in
the fit, so the bandit replays are out-of-sample. Validation: the threshold samplers are then run CLOSED
loop through the real verl adapter and their level-vs-step traces are compared with the real runs.

Simulation (closed loop) uses the real adapter (samplers/verl_adapter.py) like samplers/mock.py: each
prompt gets its own difficulty offset b_i, G = 6 Bernoulli rollouts, the adapter's update() sees the
batch, then every level's competence moves by the formula above with the realised batch shares.

    $EDGE_PY -m samplers.mock_spill fit      --out results/mock_spill
    $EDGE_PY -m samplers.mock_spill replay   --out results/mock_spill --seeds 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from samplers.mock import FakeBatch, FakePool  # noqa: E402
from samplers.verl_adapter import EdgeCurriculumSampler  # noqa: E402

LEVELS = np.arange(2, 21)
RUNS_DIR = Path("/scratch/ebasaran22/chasing-the-edge/outputs/runs")
FIT_RUNS = ["fixed_band_fixedreward_s0", "threshold_tau1_fixedreward_s0", "threshold_tau3_s0_fixedreward",
            "threshold_tau5_s0_fixedreward", "window_next_fixedreward_s0", "uniform_s0_fixedreward",
            "uniform_11_19_fixedreward_s0"]
G = 6
QUAD = np.linspace(-3, 3, 25)                      # standard-normal quadrature for the problem spread
QW = np.exp(-QUAD ** 2 / 2); QW /= QW.sum()


@dataclass
class Dyn:
    eta: float = 0.5
    k_up: float = 0.5
    k_dn: float = 0.5
    gap: float = 1.0          # logit drop per level above the last level with measurable step-0 success
    A11: float = 2.5          # ceiling logit at op 11
    slope_A: float = 0.7      # ceiling drop per level
    pmax: float = 0.92
    sd: float = 1.0           # problem spread within a level (logit units)
    c0: dict = field(default_factory=dict)

    def p_phi(self, a: np.ndarray):
        pi = self.pmax / (1.0 + np.exp(-(a[:, None] - self.sd * QUAD[None, :])))
        p = (pi * QW).sum(1)
        phi = ((1 - pi ** G - (1 - pi) ** G) * QW).sum(1)
        return p, phi

    def ceiling(self) -> np.ndarray:
        return self.A11 - self.slope_A * (LEVELS - 11)

    def kernel(self) -> np.ndarray:
        d = LEVELS[:, None] - LEVELS[None, :]          # rows: level L, cols: trained level j
        return np.where(d > 0, self.k_up ** np.abs(d), np.where(d < 0, self.k_dn ** np.abs(d), 1.0))

    def step(self, a: np.ndarray, q: np.ndarray, phi: np.ndarray, K: np.ndarray) -> np.ndarray:
        D = np.minimum(1.0, K @ (q * phi))
        return a + self.eta * D * (self.ceiling() - a)


def load_run(name: str):
    rows = [json.loads(l) for l in open(RUNS_DIR / name / "sampler_log.jsonl")]
    st = [r for r in rows if r.get("event") == "step"]
    q = np.zeros((len(st), len(LEVELS)))
    p = np.full_like(q, np.nan)
    n = np.zeros_like(q)
    for t, r in enumerate(st):
        tot = sum(r["chosen"].values())
        for k, v in r["chosen"].items():
            q[t, int(k) - 2] = v / tot
        for k, v in r["p"].items():
            p[t, int(k) - 2] = v
            n[t, int(k) - 2] = r["n"][k]
    return q, p, n


def base_competence(dyn: Dyn, runs) -> np.ndarray:
    """Initial c_L: invert the step-0 success rate (pooled over runs) where it is informative (0.02-0.85),
    then extrapolate up with `gap` per level (op 13+ are ~0 at step 0) and down with 1 per level."""
    num = np.zeros(len(LEVELS)); den = np.zeros(len(LEVELS))
    for q, p, n in runs:
        m = ~np.isnan(p[0])
        num[m] += p[0][m] * n[0][m]; den[m] += n[0][m]
    p0 = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    grid = np.linspace(-12, 12, 4801)
    pg, _ = dyn.p_phi(grid)
    c = np.full(len(LEVELS), np.nan)
    for i, L in enumerate(LEVELS):
        if 0.005 <= (p0[i] if not np.isnan(p0[i]) else -1) <= 0.85:
            c[i] = grid[np.argmin(np.abs(pg - p0[i]))]
    anchor = max(i for i in range(len(LEVELS)) if not np.isnan(c[i]))
    for i in range(anchor + 1, len(LEVELS)):
        c[i] = c[anchor] - dyn.gap * (i - anchor)
    first = min(i for i in range(len(LEVELS)) if not np.isnan(c[i]))
    for i in range(first - 1, -1, -1):
        c[i] = c[first] + 1.0 * (first - i)
    for i in range(len(LEVELS)):
        if np.isnan(c[i]):
            c[i] = np.interp(i, [j for j in range(len(LEVELS)) if not np.isnan(c[j])],
                             [c[j] for j in range(len(LEVELS)) if not np.isnan(c[j])])
    return c


PMAX = 0.92                   # observed plateau of a trained level at T = 1 (fixed band op 11: 0.86-0.89)
FIT_LEVELS = slice(9, 19)     # op 11-20: the levels the bandits choose among


EVAL_ARM = {"fixed_band_fixedreward_s0": "fixed_band", "threshold_tau1_fixedreward_s0": "tau1",
            "threshold_tau3_s0_fixedreward": "tau3", "threshold_tau5_s0_fixedreward": "tau5",
            "window_next_fixedreward_s0": "window", "uniform_s0_fixedreward": "uniform",
            "uniform_11_19_fixedreward_s0": "control"}


def eval_differences() -> np.ndarray:
    """End-of-training test pass@1 per level (op 11-20, medium + hard sets, fixed grader), each arm MINUS the
    fixed band. Differences cancel per-level test-set difficulty and the T = 0.7 (eval) vs 1.0 (train) gap,
    and they measure every level for every arm, which the training logs do not (an arm's log only has the
    levels it trained). Rows follow FIT_RUNS."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    import deck_style as ds
    tab = {}
    for run, arm in EVAL_ARM.items():
        df = ds.per_problem("B", arm)
        df = df[df.split.isin(["test_medium", "test_hard"])]
        tab[run] = (df.c_eval / df.n).groupby(df.op).mean().reindex(range(11, 21)).to_numpy()
    band = tab["fixed_band_fixedreward_s0"]
    return np.array([tab[r] - band for r in FIT_RUNS])


EVAL_WEIGHT = 1.0            # the end-of-run difference term counts as much as the whole training-log term


def open_loop_loss(theta, runs, return_pred=False, ediff=None):
    eta, k_up, k_dn, gap, A11, slope_A = theta
    dyn = Dyn(eta=eta, k_up=k_up, k_dn=k_dn, gap=gap, A11=A11, slope_A=slope_A)
    c0 = base_competence(dyn, runs)
    K = dyn.kernel()
    loss = 0.0; wsum = 0.0; preds = []; finals = []
    for q, p, n in runs:
        c = c0.copy(); pr = np.zeros_like(p)
        for t in range(len(q)):
            pt, phi = dyn.p_phi(c)
            pr[t] = pt
            c = dyn.step(c, q[t], phi, K)
        finals.append(dyn.p_phi(c)[0][FIT_LEVELS])
        m = (~np.isnan(p)) & (n >= 60)
        m[:, :FIT_LEVELS.start] = False
        loss += float((n[m] * (pr[m] - p[m]) ** 2).sum()); wsum += float(n[m].sum())
        preds.append(pr)
    mse_log = loss / wsum
    mse_eval = 0.0
    if ediff is not None:
        F = np.array(finals)
        mse_eval = float(np.mean(((F - F[0]) - ediff) ** 2))
    total = mse_log + EVAL_WEIGHT * mse_eval
    return (total, preds, c0, mse_log, mse_eval, np.array(finals)) if return_pred else total


def fit(out: Path):
    from scipy.optimize import differential_evolution
    runs = [load_run(r) for r in FIT_RUNS]
    bounds = [(0.0, 3.0), (0, 1), (0, 1), (0.1, 4.0), (-2.0, 6.0), (0.0, 2.0)]
    ediff = eval_differences()
    best = differential_evolution(open_loop_loss, bounds, args=(runs, False, ediff), seed=0, popsize=20,
                                  maxiter=300, tol=1e-8, polish=True, workers=1)
    mse, preds, c0, mse_log, mse_eval, finals = open_loop_loss(best.x, runs, return_pred=True, ediff=ediff)
    eta, k_up, k_dn, gap, A11, slope_A = (float(v) for v in best.x)
    params = {"eta": eta, "k_up": k_up, "k_dn": k_dn, "gap": gap, "A11": A11, "slope_A": slope_A,
              "rmse_train_logs": float(np.sqrt(mse_log)), "rmse_eval_differences": float(np.sqrt(mse_eval)), "c0": {int(L): float(v) for L, v in zip(LEVELS, c0)}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "fit_params.json").write_text(json.dumps(params, indent=2))
    # per-run fit quality, on levels with >= 60 rollouts
    with (out / "fit_by_run.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run", "rmse", "points"])
        for name, (q, p, n), pr in zip(FIT_RUNS, runs, preds):
            m = (~np.isnan(p)) & (n >= 60)
            m[:, :FIT_LEVELS.start] = False
            w.writerow([name, round(float(np.sqrt(np.average((pr[m] - p[m]) ** 2, weights=n[m]))), 4), int(m.sum())])
    _plot_fit(runs, preds, out)
    with (out / "fit_eval_differences.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run"] + [f"op{L}_mock" for L in range(11, 21)] + [f"op{L}_eval" for L in range(11, 21)])
        F = finals - finals[0]
        for name, fm, fe in zip(FIT_RUNS, F, ediff):
            w.writerow([name] + [round(float(x), 3) for x in fm] + [round(float(x), 3) for x in fe])
    print(json.dumps(params, indent=2))
    return params


def _plot_fit(runs, preds, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(FIT_RUNS), 1, figsize=(8, 2.3 * len(FIT_RUNS)), sharex=True)
    for ax, name, (q, p, n), pr in zip(axes, FIT_RUNS, runs, preds):
        for L in (11, 13, 15, 17, 19):
            i = L - 2
            m = (~np.isnan(p[:, i])) & (n[:, i] >= 60)
            line, = ax.plot(np.flatnonzero(m), p[m, i], ".", ms=2.5, label=f"op {L} logged")
            ax.plot(np.arange(len(pr)), pr[:, i], "-", color=line.get_color(), lw=1)
        ax.set_ylabel(name.replace("_fixedreward", "").replace("_s0", ""), fontsize=7)
        ax.set_ylim(-0.02, 1.0)
    axes[0].legend(fontsize=6, ncol=5)
    axes[-1].set_xlabel("step (dots: logged success; lines: fitted mock, open loop)")
    fig.tight_layout(); fig.savefig(out / "fit_open_loop.png", dpi=110); plt.close(fig)


# ---------------------------------------------------------------------------------------------- closed loop
@dataclass
class SimConfig:
    steps: int = 100
    batch_size: int = 1024
    per_level: int = 4000
    seed: int = 0


def simulate(dyn: Dyn, c0: np.ndarray, method: str, kwargs: dict, probe_every: int, sc: SimConfig,
             log_path: Path | None = None):
    rng = np.random.default_rng(sc.seed)
    pool = FakePool(sc.per_level, dyn.sd, rng)        # per-problem offsets b_i ~ N(0, sd)
    cfg = {"train_batch_size": sc.batch_size,
           "sampler": {"method": method, "method_kwargs": kwargs, "total_steps": sc.steps,
                       "probe_every": probe_every, "probe_prompts_per_level": 4, "seed": sc.seed,
                       "log_path": None}}
    sampler = EdgeCurriculumSampler(pool, cfg)
    recs = []
    sampler._log = lambda rec: recs.append(rec)
    it = iter(sampler)
    c = c0.copy(); K = dyn.kernel()
    traj = []
    for step in range(sc.steps):
        idx = np.array([next(it) for _ in range(sc.batch_size)])
        lv = pool.levels[idx]
        cl = c[lv - 2]
        pi = dyn.pmax / (1.0 + np.exp(-(cl - pool.offset[idx])))
        succ = rng.random((sc.batch_size, G)) < pi[:, None]
        batch = FakeBatch(succ.reshape(-1).astype(float), np.repeat(lv, G),
                          np.repeat(np.arange(sc.batch_size) + step * sc.batch_size, G).astype(str))
        sampler.update(batch)
        q = np.bincount(lv - 2, minlength=len(LEVELS)) / sc.batch_size
        _, phi = dyn.p_phi(c)
        ptrue, _ = dyn.p_phi(c)
        traj.append({"step": step, "q": q, "p_true": ptrue.copy(), "state": sampler.core.state()})
        c = dyn.step(c, q, phi, K)
    if log_path is not None:
        with open(log_path, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r, default=float) + "\n")
    return traj, c


def headroom_score(c_final: np.ndarray, dyn: Dyn) -> dict:
    """Mock stand-in for reach: true success at op 15-20 at the end (the mock has no test set)."""
    p, _ = dyn.p_phi(c_final)
    return {"p15_20_mean": float(p[13:].mean()), "p11_14_mean": float(p[9:13].mean()),
            **{f"p{L}": float(p[L - 2]) for L in (11, 13, 15, 17, 19)}}


def summarise(name: str, traj, c_final, dyn: Dyn) -> dict:
    Q = np.array([t["q"] for t in traj])
    top = Q.argmax(1) + 2
    hi = Q[:, 13:].sum(1)                               # share of batch at op 15-20
    lock = None
    for t0 in range(len(top)):
        if (top[t0:] >= 12).all() and (top[t0:] <= 14).all() and len(top) - t0 >= 50:
            lock = t0; break
    ent = -(np.where(Q > 0, Q * np.log(Q), 0)).sum(1)  # entropy of the batch over levels (nats)
    return {"arm": name, "share_op15plus_all": round(float(hi.mean()), 3),
            "share_op15plus_last50": round(float(hi[50:].mean()), 3),
            "top_level_at_25/50/75/99": "/".join(str(int(top[s])) for s in (25, 50, 75, 99)),
            "max_top_level": int(top.max()),
            "locked_on_12_14_from_step": lock if lock is not None else "",
            "mean_top_share": round(float(Q.max(1).mean()), 3),
            "batch_entropy_nats": round(float(ent[10:].mean()), 2),
            **{k: round(v, 3) for k, v in headroom_score(c_final, dyn).items()}}


ARMS = {
    "fixed_band": ("fixed_band", {}, 0),
    "threshold_tau0.1": ("threshold", {"tau": 0.1, "start_level": 11}, 0),
    "threshold_tau0.3": ("threshold", {"tau": 0.3, "start_level": 11}, 0),
    "uniform_op2_20": ("uniform_random", {}, 0),
    "bandit_old": ("bandit", {"alpha": 0.3, "epsilon": 0.1}, 25),
    "bandit_exp3": ("bandit_exp3", {}, 0),
    "bandit_exp3_cap": ("bandit_exp3", {"cap": 0.3}, 0),
}


def replay(out: Path, seeds: int, overrides: dict | None = None, tag: str = ""):
    params = json.loads((out / "fit_params.json").read_text())
    dyn = Dyn(**{k: params[k] for k in ("eta", "k_up", "k_dn", "gap", "A11", "slope_A")})
    for k, v in (overrides or {}).items():
        setattr(dyn, k, v)
    c0 = np.array([params["c0"][str(L)] for L in LEVELS])
    rows = []; trajs = {}
    logdir = out / f"logs{tag}"; logdir.mkdir(parents=True, exist_ok=True)
    for name, (m, kw, pe) in ARMS.items():
        for s in range(seeds):
            sc = SimConfig(seed=s)
            traj, cf = simulate(dyn, c0, m, dict(kw), pe, sc, log_path=logdir / f"{name}_s{s}.jsonl")
            r = summarise(name, traj, cf, dyn); r["seed"] = s; rows.append(r)
            trajs.setdefault(name, []).append(traj)
    with (out / f"replay{tag}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    _plot_replay(trajs, out, tag)
    for r in rows:
        print(r)
    return rows


def _plot_replay(trajs, out, tag):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(trajs)
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 1.9 * len(names)), sharex=True)
    for ax, name in zip(axes, names):
        Q = np.array([t["q"] for t in trajs[name][0]])          # seed 0: batch share heat map
        ax.imshow(Q.T, aspect="auto", origin="lower", cmap="Greys", vmin=0, vmax=1,
                  extent=(-0.5, Q.shape[0] - 0.5, 1.5, 20.5))
        ax.set_ylabel(name, fontsize=7); ax.set_yticks([5, 10, 15, 20])
    axes[-1].set_xlabel("step (seed 0; darker = larger batch share at that level)")
    fig.tight_layout(); fig.savefig(out / f"replay_shares{tag}.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "replay"])
    ap.add_argument("--out", type=Path, default=Path("results/mock_spill"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--override", type=str, default="", help='JSON, e.g. {"k_up": 0.3} (sensitivity runs)')
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()
    if a.cmd == "fit":
        fit(a.out)
    else:
        replay(a.out, a.seeds, json.loads(a.override) if a.override else None, a.tag)


if __name__ == "__main__":
    main()
