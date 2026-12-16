# Response Letter Draft

Manuscript: `[MANUSCRIPT ID]`  
Title: `[TITLE]`  
Date: `[DATE]`

Dear Editor and Reviewers,

We thank the editor and all reviewers for the constructive comments. The revision has two goals: (i) make the experimental protocol auditable and reproducible, and (ii) separate the effect of *dynamic grouping* from the effect of *complex migration*, so that the paper's claims match the evidence.

Because the actual review text is not reproduced here, this draft groups the response around the three central questions that motivated the revision:

1. Does drift actually change client-expert assignment?
2. Is dynamic grouping better than keeping the initial grouping?
3. Is complex migration better than hard switching?

We also summarize the new controls for reproducibility and communication accounting.

---

## Summary of major revisions

1. **Reimplemented the method into six isolated modules.**
   Data/protocol, client training, topology refresh, server aggregation, metrics, and the training loop are now separated. A/B/C/P are configuration switches over one code path, not three copied scripts.

2. **Introduced immutable manifests.**
   Client shards, per-round participant lists, drift phases, and the fixed evaluation roster are materialised once, hashed, and stored read-only. Every method for a given seed reads the same manifest, so a method cannot change the participant list by consuming an extra random number.

3. **Removed drift leakage from the algorithm path.**
   The algorithm-facing manifest payload does not expose the true drift events or phase boundaries. Refresh code receives only a round-stamped descriptor cache. The true drift schedule is reachable only through an explicit post-hoc analysis API.

4. **Corrected the evaluation protocol.**
   The evaluation roster is fixed, but each evaluation client's held-out test distribution now follows its current data phase. This is necessary because the previous fixed-to-initial-group evaluation masked the effect of drift.

5. **Added first-round alignment reports.**
   For both the SmallCNN and ResNet18-GN settings, repeated runs and a stored reference report are bitwise identical on the first round. This covers the initial model, initial descriptors, initial grouping, first downlink payloads, local updates, aggregation, and evaluation output.

6. **Separated refresh, re-clustering, and client migration counters.**
   We now log `detector_triggers`, `recluster_runs`, `accepted_candidates`, and `client_expert_changes` separately. These quantities are no longer merged into a single "refresh count".

7. **Separated server-side and client-side transition costs.**
   If the server blends old/new experts and sends one model, the payload is counted as one object. If the client downloads two experts and blends locally, both objects are counted. The same blend formula therefore does not imply the same communication cost.

8. **Added B-event replay support.**
   For feature-dependent descriptors, C can replay B's grouping changes while applying C's own migration policy. This is implemented as a secondary control and is explicitly not a replacement for the closed-loop C experiment.

---

## Response to the three central questions

### Q1. Does drift actually change client-expert assignment?

Yes, when refresh is enabled.

On CIFAR-10 with seed 9301, using the fixed initial grouping and the same initial S0:

| Method | Refresh triggers | Clients that changed expert | Detection delay |
|---|---:|---:|---|
| A: fixed grouping | 0 | 0 | - |
| B: original online + hard switch | 4 | 18 | 2 rounds after drift 20; 4 rounds after drift 40 |
| P: periodic + hard switch | 6 | 18 | 0 rounds at 20/40 by schedule |
| O1: improved online + hard switch | 9 | 18 | 0 rounds at 20/40 |

The important distinction is that B does trigger and migrate clients, but not immediately. O1 triggers at the drift round and still ends with the same 18 changed clients. This supports the reviewer's concern that "trigger count" alone is not informative: detection delay and actual client movement must be reported separately.

### Q2. Is dynamic grouping better than keeping the initial grouping?

Yes. The effect is consistent across three settings.

We report paired differences over independent seeds. Each pair shares the manifest, initial S0, participant list, and parameter exchange scope. Numbers below are percentage points (pp) of accuracy; a positive value means the dynamic method is better.

| Setting | final A -> B | Delta final | 95% CI | Wins | average A -> B | Delta average | 95% CI | Wins |
|---|---|---:|---|---:|---|---:|---|---:|
| Synthetic, 5 seeds | 0.9002 -> 0.9750 | +7.47 pp | [-7.77, +22.72] | 4/5 | 0.7758 -> 0.8780 | +10.22 pp | [+1.22, +19.21] | 5/5 |
| CIFAR-100 + SmallCNN, 5 seeds | 0.3823 -> 0.5642 | +18.19 pp | [+9.83, +26.55] | 5/5 | 0.3866 -> 0.4575 | +7.09 pp | [+4.55, +9.63] | 5/5 |
| CIFAR-10 + SmallCNN, 5 seeds | 0.5802 -> 0.8063 | +22.61 pp | [+11.16, +34.07] | 5/5 | 0.6163 -> 0.7190 | +10.27 pp | [+5.49, +15.05] | 5/5 |
| CIFAR-10 + ResNet18-GN, 5 seeds | 0.5514 -> 0.6939 | +14.25 pp | [+3.6, +24.9] | 5/5 | 0.5062 -> 0.5730 | +6.68 pp | [+2.5, +10.9] | 5/5 |

The strongest evidence is CIFAR-10, where both final and average paired intervals exclude zero and B wins on all five seeds for both SmallCNN and ResNet18-GN. The paired t-test p-values are 0.0054 (final) and 0.0040 (average) for CIFAR-10 SmallCNN, 0.0203 (final) and 0.0116 (average) for CIFAR-10 ResNet18-GN, and 0.0038 (final) and 0.0015 (average) for CIFAR-100 SmallCNN. The synthetic setting shows a ceiling effect in final accuracy but a clear average-accuracy gain (p = 0.0344).

We therefore revise the claim to: **dynamic grouping itself provides a consistent benefit under label-distribution drift**, rather than attributing the effect to the transition mechanism.

### Q3. Is complex migration better than hard switching?

Not in the current setting. We report this as a neutral/negative ablation rather than a positive claim.

CIFAR-10 + SmallCNN, 5 seeds:

| Comparison | Delta final | Delta average | Delta drift-window | Wins (average) |
|---|---:|---:|---:|---:|
| C (blend) - B (hard), CIFAR SmallCNN, 5 seeds | -0.55 pp | -0.15 pp | -0.16 pp | 1/5 |
| C (blend) - B (hard), CIFAR ResNet18-GN, 5 seeds | +0.22 pp | -0.07 pp | -0.15 pp | 2/5 |
| C (blend) - B (hard), CIFAR-100 SmallCNN, 5 seeds | -0.28 pp | -0.40 pp | -0.52 pp | 0/5 |

Most 95% paired intervals for C-B cross zero (CIFAR-10 SmallCNN final `[-1.56, +0.45] pp`, average `[-0.39, +0.09] pp`; ResNet18-GN average `[-0.38, +0.24] pp`). On CIFAR-100 SmallCNN, the average difference is slightly negative (`-0.40 pp`, p = 0.0332, 0/5 seeds positive). Across all settings, blend never produces a consistent positive gain. On synthetic data C-B is also effectively zero. This is expected to some extent because the current descriptors are label histograms, so B and C naturally produce the same grouping events; the comparison isolates the transition handling itself.

We therefore no longer present complex migration as a main contribution. It is retained as an ablation and as a negative result: under the tested label-distribution drift, hard switching is sufficient.

---

## Drift-window resolution and bytes-to-target

The earlier evaluation used every 10 rounds, so a 5-round drift window often collapsed to the drift round itself. We therefore reran CIFAR-10 + SmallCNN seed 9301 with dense evaluation at rounds 15-25 and 35-45. The resulting six-point windows are:

| Method | drift 20 window | drift 40 window |
|---|---:|---:|
| A fixed | 0.6237 | 0.5427 |
| B original online | 0.6269 | 0.6298 |
| C online + blend | 0.6250 | 0.6176 |
| P periodic | 0.6765 | 0.6690 |
| O1 improved online | **0.7862** | **0.7449** |

O1 improves the drift-window average over B by about 13.7 pp, whereas the original B only improves over A by about 4.5 pp on the same windows. This confirms that detection delay, not grouping itself, was suppressing the earlier drift-window result.

We also report cumulative communication to reach a fixed accuracy:

- CIFAR-10 + SmallCNN, target 0.80: A never reaches it; B and C reach it on 3/5 seeds at a mean of 175.5 MB; O1 reaches it on 5/5 seeds at 158.1 MB; P reaches it on 5/5 seeds at 150.7 MB.
- CIFAR-10 + ResNet18-GN, target 0.60: A reaches it on 1/5 seeds at 94.8 GB; B and C reach it on 5/5 seeds at 72.2 GB; O1 reaches it on 5/5 seeds at 61.0 GB; P reaches it on 5/5 seeds at 57.2 GB.
- CIFAR-100 + SmallCNN, target 0.50: A reaches it on 1/5 seeds at 308.7 MB; B reaches it on 5/5 seeds at 293.4 MB; C on 5/5 at 308.7 MB; O1 on 5/5 at 278.2 MB; P on 5/5 at 262.9 MB.

Thus the accuracy gain is not obtained by spending more communication; with the improved detector it is obtained with fewer bytes to the same target.

---

## Communication accounting

A and B use identical descriptor uploads and identical model parameter scopes. The config tests assert this equality.

For the transition mechanism:

- Server-side blend: one blended model is sent, counted as one downlink object.
- Client-side blend: two experts are sent, counted as two downlink objects.

On CIFAR-10 + SmallCNN, 5 seeds:

- C (server-side) and Cclient (client-side) have exactly the same accuracy on all five seeds;
- Cclient adds 1,400,133 training bytes on average (`+0.66%`), with per-seed increases from 974,776 to 1,683,704 bytes;
- evaluation communication is unchanged.

We also corrected the bookkeeping: per-round pre-training descriptor bytes are now included in the training-upload ledger. Descriptor traffic is small in these runs: removing all descriptor uploads from the fixed baseline saves only 104,000 bytes (about 0.05% of training traffic), because model/update payloads dominate. We report this static no-descriptor baseline separately and do not mix it with the A/B control.

We now state explicitly that the same blending formula does not imply the same communication cost.

Training and evaluation communication are also reported separately. Descriptor uploads are counted from the actual descriptor arrays, model traffic from the actual state dictionaries, and sparse updates only on transmitted coordinates.

---

## Strong baseline: FedCCFA on CIFAR-100

We added the official FedCCFA implementation (arXiv:2410.18478, NeurIPS 2024; source: https://github.com/Chen-Junbao/FedCCFA) as a strong baseline. Because the official repository assumes 10 classes and its own Dirichlet/label-swap protocol, we adapted the client/server logic to the shared manifest protocol: same initial S0, same participant lists, same evaluation roster, 60 rounds, and sparse label support (10 of 100 classes per client). The adaptation preserves FedCCFA's core components: decoupled classifier/representation training, balanced classifier training, prototype-based feature alignment, global representation aggregation, and per-label classifier clustering with the Madd distance.

CIFAR-100 + SmallCNN, 5 paired seeds:

| Method | final | average | drift-window |
|---|---:|---:|---:|
| A fixed | 0.3823 ± 0.0310 | 0.3866 ± 0.0236 | 0.4181 |
| FedCCFA (adapted) | 0.4499 ± 0.0114 | 0.3349 ± 0.0117 | 0.3641 |
| B online + hard | 0.5642 ± 0.0617 | 0.4575 ± 0.0224 | 0.4666 |
| C online + blend | 0.5614 ± 0.0586 | 0.4535 ± 0.0228 | 0.4614 |
| P periodic + hard | 0.6117 ± 0.0222 | 0.4867 ± 0.0091 | 0.5036 |
| O1 improved online | 0.6096 ± 0.0165 | 0.4843 ± 0.0113 | 0.5035 |

Paired comparison:

- FedCCFA - A: final `+6.77 pp` (p = 0.009, 5/5), but average `-5.17 pp` (p = 0.0037) and drift-window `-5.40 pp` (p = 0.0156);
- O1 - FedCCFA: final `+15.96 pp`, average `+14.94 pp`, drift-window `+13.94 pp`, all p < 0.001 and 5/5 seeds;
- Training communication on seed 9301: FedCCFA `680.5 MB` vs FedPDC O1 `435.8 MB` (1.56x).

We interpret this result cautiously. The official FedCCFA code uses 200 rounds and assumes every client has samples of every class; in the shared 60-round manifest protocol each client has 10 of 100 classes and prototype alignment begins after the official 20-round warm-up. Thus the table is a protocol-matched adapted baseline, not a reproduction of FedCCFA's original best-case setting. We report the adaptation and its hyperparameters explicitly, and we do not use it to claim a like-for-like reproduction of the original paper.

---

## Detection timing

The original online detector was slower than periodic refresh:

- CIFAR-10 + SmallCNN, 5 seeds: B-P average = `-4.17 pp`;
- CIFAR-10 + ResNet18-GN, 5 seeds: B-P average = `-2.31 pp`;
- CIFAR-100 + SmallCNN, 5 seeds: B-P average = `-2.93 pp` (p = 0.0410).

After tuning the detector on independent selection seeds 9201-9202, O1 was selected as the best online variant. On the evaluation seeds:

| Setting | O1 - B average | O1 - P average |
|---|---:|---:|
| CIFAR-10 + SmallCNN, 5 seeds | +3.64 pp | -0.53 pp |
| CIFAR-10 + ResNet18-GN, 5 seeds | +2.43 pp | +0.12 pp |
| CIFAR-100 + SmallCNN, 5 seeds | +2.69 pp | -0.24 pp |

Thus the revised conclusion is: online refresh is not inherently worse than periodic refresh; the earlier gap was caused by detector delay. O1 is competitive with P while remaining state-triggered. On CIFAR-100 + SmallCNN, O1-B average = +2.69 pp (p = 0.0273, 5/5 seeds) and O1-P average = -0.24 pp (p = 0.532). On CIFAR-10 + ResNet18-GN, O1-B average = +2.43 pp (p = 0.0222). The O1-P difference is not significant in any setting.

---

## Reproducibility and controls

1. **Shared initial state.** All comparators for a seed start from the same S0 checkpoint and the same initial grouping.
2. **Shared manifests.** Participant lists, client shards, drift phases, and evaluation samples are materialised and hashed.
3. **Alignment report.** First-round deterministic alignment passes for both SmallCNN and ResNet18-GN. Stored reports are in `runs/alignment_first_round/` and `runs/cifar10_resnet18_alignment_first_round/`.
4. **A/B control.** A and B collect the same descriptors and exchange the same parameter scopes; only the refresh policy changes.
5. **B/C control.** Under label-based descriptors, B and C produce the same grouping events, so C-B isolates transition handling. For feature-based descriptors, the replay control is available.
6. **Tests.** The implementation includes tests for manifest determinism, drift-schedule isolation, stable expert IDs, counter separation, blend-object accounting, and first-round repeatability. The current suite has 15 passing tests.
7. **Topology robustness.** On the label-histogram CIFAR-10 setting, varying DBSCAN `eps` in {0.2, 0.3, 0.5}, `min_samples` in {3, 5}, and `min_overlap` in {1, 3} produced identical cluster counts, identical migration lists, and identical accuracy for O1. This indicates that the topology result is stable in the well-separated label-histogram regime, while feature-based descriptors will require a separate calibration study.
8. **Replay validation.** On CIFAR-10, replaying B's grouping events into C reproduced C's closed-loop result exactly under label-histogram descriptors. This is expected because B and C have identical grouping events in that regime; the replay path is therefore validated as an implementation control, not as a replacement for the feature-descriptor experiment.

---

## Remaining work before resubmission

The following items are not yet claimed as final results in this draft:

- Confirm the Figure 6 dataset and the paper's final backbone/local-epoch configuration.
- Reproduce FedCCFA under its own original 200-round, all-class-per-client concept-drift protocol in addition to the manifest-matched adapted baseline reported above; CIFAR-100 ResNet18-GN for FedPDC remains to be run.
- Calibrate and run the feature-descriptor setting with B-event replay. Initial analysis shows that S0 feature descriptors of different clients are close in Euclidean space (median pairwise distance about 0.105), so the current DBSCAN calibration is not transferable; a separate descriptor normalisation/clustering study is required.
- Extend robustness analysis to feature descriptors and noisier cluster structures.
- Add additional FL baselines beyond the current static A control.
- Clarify the checkpoint scope or extend checkpoints to include client-local optimizer state for exact fault recovery.

---

## Closing

We believe the revision makes the paper's evidence substantially more precise: the main empirical claim is now the benefit of dynamic grouping, while the transition mechanism is reported honestly as a neutral ablation. We have also removed drift leakage, fixed the evaluation distribution, and made communication accounting dependent on the actual transmitted objects. We hope the revised version addresses the reviewers' concerns.

Sincerely,

`[AUTHORS]`
