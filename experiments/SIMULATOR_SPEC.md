# Simulator generative specification (for paper transparency)

Addresses reviewer A-Q3 and reviewer B (soundness #1 / Q2): make the synthetic
benchmark fully auditable in the paper, not only in code. All values below are
read directly from the generator source; nothing is hand-edited.

Sources:
- `conf/experiments.yaml` (run/workload/fault config, seeds)
- `src/state_triage/collectors/synthetic_collector.py` (telemetry + latent factors)
- `src/state_triage/pipeline/collect.py::_fault_effect` (fault → metric perturbations)
- `src/state_triage/injectors/synthetic_fault_injector.py` (severity sampling)

## 1. Global configuration (from `experiments.yaml`)

| Setting | Value |
|---|---|
| Master random seed | **42** |
| Total primary runs | 12,000 (→ 3,680 labeled *failed* runs) |
| Telemetry cadence | 30 s, 3 nodes (n1,n2,n3) |
| Workloads (ratio, factor) | read_heavy (0.34, 0.95), write_heavy (0.33, 1.15), mixed (0.33, 1.05) |
| DB versions | v7.1.0, v7.5.1, v8.0.0 |
| Fault weights | none 0.28, network_delay 0.17, packet_loss 0.13, cpu_pressure 0.16, disk_io_noise 0.16, leader_change 0.10 |
| Severity level | integer ∈ {1,2,3}, uniform (`rng.integers(1,4)`) |
| Rerun budget (label) | **R = 8**, any-pass labeling; shadow R=3 on 10% sample |
| Invalid-label rate | 0.01 |

## 2. Telemetry model

For each run, draw `load_level = max(0.5, workload_factor + N(0, 0.1))`.
Each of the 14 metric families has a load-dependent baseline `b_m(load, noise)`
(e.g. `cpu_usage_pct = 35 + 25·load + 3·noise`, `lock_wait_ratio = 0.03 + 0.05·load + 0.01·noise`,
`queue_wait_ms = 120 + 180·load + 40·noise`; full list in `_baseline_value`),
with per-node `noise = N(0, 0.08)`. Faults add a per-metric additive effect:

    metric_value = baseline + fault_effect[metric] + node_noise · baseline   (clipped ≥ 0)

then aggregated over the pre-failure window by {mean, max, std, p95} → 56 dense dims.

## 3. Two latent factors (the auditable core)

**Transient score** `t ∈ [0,1]` — a logistic of a weighted sum of aggregated
pre-failure telemetry:

    score_raw = Σ_m  w_m · agg_m  +  N(0, 0.5)
    t = σ( (score_raw − 8.0) / 3.5 )

with weights `w_m` (`SIGMOID_SCALE`):

| metric | w_m | metric | w_m |
|---|---|---|---|
| txn_retry_rate | 0.25 | lock_wait_ratio | 0.18 |
| raft_leader_changes | 0.14 | lsm_write_stall_count | 0.08 |
| deadlock_count | 0.05 | network_rtt_p95_ms | 0.03 |
| raft_proposal_latency_p95_ms | 0.03 | raft_apply_latency_p95_ms | 0.025 |
| disk_latency_p95_ms | 0.025 | io_wait_pct | 0.02 |
| lsm_flush_duration_p95_ms | 0.02 | lsm_compaction_pending_mb | 0.015 |
| cpu_usage_pct | 0.015 | queue_wait_ms | 0.001 |

**Severity** `s = global_severity = severity_level ∈ {1,2,3}`.

## 4. Outcome model (the labels)

    P(fail)          = clip( 0.04 + 0.28·t + 0.09·s ,  0.03, 0.92 )
    P(pass on rerun) = clip( 0.05 + 0.55·t − 0.17·s + N(0,0.05) , 0.01, 0.97 )

Interpretation (this is the key face-validity argument vs reviewer B's "baked-in"
worry): a higher transient load `t` raises **both** failure and rerun-pass
probability → **flaky**; higher severity `s` raises failure but **lowers**
rerun-pass → **persistent**. The same telemetry that drives failure also drives
recoverability, exactly as in real transient contention — this is mechanism, not
a shortcut planted for the telemetry model. Crucially, `t` enters the outcome
only through `score_raw`, which is a noisy (`N(0,0.5)`) weighted sum, so the
mapping from observed features to the label is *not* linearly separable.

## 5. Fault → metric perturbation map (`_fault_effect`)

Every fault scales a base per-metric vector by `s` and then adds extra,
mechanistically-correct perturbations to the affected subsystem only:

- **network_delay**: network_rtt_p95 += 4.0·s, raft_proposal_latency_p95 += 1.5·s
- **packet_loss**: txn_retry_rate += 0.03·s, network_rtt_p95 += 2.2·s
- **cpu_pressure**: cpu_usage_pct += 9.0·s, io_wait_pct += 1.2·s
- **disk_io_noise**: disk_latency_p95 += 4.0·s, lsm_flush_duration_p95 += 2.8·s
- **leader_change**: raft_leader_changes += 1.7·s, raft_apply_latency_p95 += 2.5·s

(base effect vector for all faults: deadlock_count 0.2·s, raft_leader_changes 0.4·s,
lsm_compaction_pending_mb 3.0·s, queue_wait_ms 30·s, cpu_usage_pct 2.5·s, … — see source.)

## 6. Paper-ready LaTeX (drop into Problem Setup / Methodology)

```latex
We sample two latent factors from strict-causal telemetry: a transient score
$t=\sigma((\sum_m w_m\,\bar{x}_m - 8.0)/3.5)$ with metric weights $w_m$
(Table~\ref{tab:simweights}) and additive noise $\mathcal{N}(0,0.5)$, and a
severity $s\in\{1,2,3\}$. The outcome model is
\[
P(\text{fail})=\mathrm{clip}(0.04+0.28t+0.09s,\,0.03,0.92),\quad
q=\mathrm{clip}(0.05+0.55t-0.17s+\epsilon,\,0.01,0.97),
\]
$\epsilon\sim\mathcal{N}(0,0.05)$: higher transient load raises both failure and
rerun-pass probability (flaky), while higher severity raises failure but lowers
rerun-pass (persistent). All weights, fault perturbations, and seed ($=42$) are
released in \texttt{conf/experiments.yaml} and the generator code.
```
