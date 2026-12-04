# Discrete-Time Markov Chains: Reproducibility & Extension Study (MI5040)

Standalone Python codebase reproducing 4 recent top-tier (A\*) Discrete-Time Markov Chain papers plus the proposed **Online Fair-EvePPR** extension, directly aligned with Weeks 1–6 of *Stochastic Processes and Applications (MI5040)*.

## Modules

| Folder | Paper (Venue, Year) | Core Week 1–6 Concepts | Run Command |
| :--- | :--- | :--- | :--- |
| `hitting_time/` | Haris et al., *Estimating Hitting Times Locally At Scale* (**NeurIPS 2025**) | Hitting time, fundamental matrix $N=(I-Q)^{-1}$, random walks, coupling/meeting time | `cd hitting_time && python3 run.py` |
| `fair_pagerank/` | Wang et al., *Fairness-aware PageRank via Edge Reweighting* (**WSDM 2026**) | Transition matrix $P$, PageRank stationary distribution $\pi P=\pi$, $\|\lambda_2\|$ | `cd fair_pagerank && python3 run.py` |
| `eveppr/` | Li, Fu & He, *Everything Evolves in Personalized PageRank* (**WWW 2023**) | Dynamic $P_t$, Neumann series / Offset Propagation, power iteration convergence | `cd eveppr && python3 run.py` |
| `mdpmix/` | Kausik, Tan & Tewari, *Learning Mixtures of Markov Chains and MDPs* (**ICML 2023 Short Oral**) | Estimating $P^{(k)}$ from trajectories, stationary $\pi^{(k)}$, mixing time $t_{\text{mix}}$ | `cd mdpmix && python3 run.py` |
| `proposed/` | **Online Fair-EvePPR** (Proposed Extension) | Warm-start $P_t$ + primal & adjoint OSP + hitting-time & spectral-gap diagnostics | `cd proposed && python3 run.py` |

## Verification Tests

```bash
pytest -v tests/test_markov_invariants.py
```
