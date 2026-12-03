# Paper 3 Artifact README

Reproducibility entry point for *Two Fixed-Seat Paths to Payload Orphaning in
ePBS*.

The repository is the artifact source of truth; the manuscript's
"Data and Code Availability" cites this file. Every headline number is produced by
one command below and written to a tracked JSON under
`experiments/figures/results/`.

## Snapshot

- Pinned `consensus-specs`: **`5366cb59eb39e4ec1d6c468a79cceb626c14c048`** (`5366cb59e`,
  2026-08-05) — the commit the manuscript quotes line numbers from and the one
  `config.py` and `SPEC_SNAPSHOT.json` track. Audited specification files:
  `specs/gloas/fork-choice.md`, `specs/gloas/beacon-chain.md`, `specs/gloas/validator.md`,
  `specs/gloas/builder.md`, `specs/gloas/p2p-interface.md`, and inherited successor files
  `specs/heze/fork-choice.md`, `specs/heze/beacon-chain.md`, and
  `specs/heze/inclusion-list.md`.
- The load-bearing PTC/timeliness/payment functions are unchanged across the 82-commit
  range from the previous pin `015d72704` (2026-07-02) to this one, verified two ways:
  (i) source-level `git diff` of `payload_timeliness`, `should_build_on_full`,
  `should_extend_payload`, `process_builder_pending_payments` and the same-slot
  payment-weight accrual — the only edits touching them are an explicit `slot` parameter
  on `should_build_on_full` (#5497, every caller passing the value it previously computed
  internally) and the SSZ scalar renames, with no new PTC slashing and no
  orphan-voids-payment coupling; and (ii) the executable differential suite re-run
  against the pyspec generated at each. The functions are inherited unchanged by the
  successor heze / EIP-7805 fork.

## Environment

```bash
PY=/opt/anaconda3/envs/pbs-gym/bin/python
```

The experiments the paper cites need no `torch`; it is imported only by the
superseded `exp85`, which runs under `PROVENANCE=1`. One-shot
reproduction of every headline result:

```bash
bash experiments/reproduce.sh
```

## Claim → command map

Each row is a paper section -- keyed by its LaTeX label, since section numbers shift
as the manuscript is revised -- its command, and the headline it reproduces.

### The Timeliness Predicate, Queried in Both Directions (`sec:mechanism`) — exact two-gate boundary

```bash
$PY experiments/exp92_exact_ptc_payment_boundary.py
```

The paper's primary mechanism evidence, at the real committee size
(`PTC_SIZE = 512`, 1024 validators).  A deterministic executable-predicate matrix
crosses not-present PTC seats `255/256/257/258` with the independent
regular-attestation payment weight `59/60/61 %`.  The parent payload status flips
`FULL` → `EMPTY` strictly above 256 not-present votes (i.e. at 257), while payment
settles at or above the 60 % quorum in the same cell: every settling cell records a
builder debit and proposer credit of `10^8` gwei, every expiring cell records zero.
Output schema `exact-ptc-payment-boundary-v1`, written to
`exp92_exact_ptc_payment_boundary.json` and `.md`.

### The Timeliness Predicate, Queried in Both Directions (`sec:mechanism`) — scaled end-to-end sanity check

```bash
$PY experiments/exp81_ptc_orphan_probe.py --seeds 8 --slots 64
```

Corrupting enough PTC seats to vote "not timely" orphans the honest builder's
revealed payload through the real ported fork-choice, while the settled debit is
unchanged.  Rates are pooled over revealed payloads whose child is observed:
orphan_rate `0.000` (honest) → `0.545`, `0.606`, `0.712`, and `1.000` at false-vote
fractions `0.50`, `0.60`, `0.75`, and `1.00`, respectively.  Under full PTC
corruption, all `66/66` evaluable reveals are orphaned; one final-slot reveal has no
observed child and is reported as right-censored rather than included in the
denominator.  The builder debit remains `259.0M` gwei and
`DECOUPLED (orphan + pay) = True`.  The output uses schema `exp81-v2`, records the
pooled aggregation rule and censoring note, and is written to
`exp81_ptc_orphan_probe_s8_t64.json`.

### The pivotal set and its price (`sec:pivotal`) — break-even frontier

```bash
$PY experiments/exp98_breakeven_frontier.py
```

Sweeps the per-seat reservation price against the panel and reports the ex-post
share of blocks satisfying `rho*B_t > (257 - 512f) * p_seat`, one curve per
re-capture ratio. `B_t` is the delivered builder-to-proposer payment standing in
for the unobserved execution-side value; the frontier is a sensitivity surface
under an assumed price, not a demonstrated profit. Output
`exp98_breakeven_frontier.json` and Figure `breakeven`.

### Block-value calibration over time (Figure `robust`)

```bash
$PY experiments/exp99_temporal_stability.py
```

Daily median, p95 and p99 block value, and the daily share meeting the
break-even inequality at `f=0`, `p_seat=0.001` ETH, `rho=1`. Over the 140 days
that share averages 0.85% and runs from 0.08% to 7.70%, above 2% on six of
them; aggregated by month it stays between 0.52% (May) and 1.02% (June). No
stationarity test is run and the monthly median drifts from 0.0139 ETH
in April to 0.0077 in July. Output Figure `robust`.

### Spec-Faithfulness Audit (`sec:specaudit`) — mutation audit

```bash
$PY experiments/exp101_mutation_audit.py
```

Applies four single-token mutations to the ported predicates -- strict `>`
relaxed, threshold off by one, `None` counted as a vote, short-circuit reversed
-- and checks each is killed. Output `exp101_mutation_audit.json`. The paper's
stronger claim, that the predicate-level differentials kill all four on their
own, is verified by running those tests alone against each mutant.

### Persistence past the boost window (`sec:persistence`)

```bash
$PY experiments/exp102_orphan_persistence.py
```

Advances the ported fork choice past slot `t+1` with proposer boost cleared and
sweeps the fraction of slot-`t+1` attesters following the manipulated head. The
crossover sits at one half: equal weight at 50%, `EMPTY` ahead from 51%. A
control arm in which those attesters vote against the head rescues the payload.
This is a weight comparison in a shared view with votes placed directly, not a
propagation experiment; the signing route only. Output
`exp102_orphan_persistence.json`.

### The pivotal set and its price (`sec:pivotal`) — PTC operator concentration

```bash
$PY experiments/exp95_empirical_operator_concentration.py
```

Uses measured node-operator network shares rather than invented profiles: 51
attributed operators covering 37.22% of stake, the largest at 7.45%. The share
table is embedded in the script; the raw snapshot and its retrieval date should
accompany any reuse. Output `exp95_empirical_operator_concentration.json`.


### Block-value panel (Figures `valuedist` / `breakeven` / `robust`)

```bash
$PY experiments/exp97_block_value_distribution.py
$PY experiments/exp98_breakeven_frontier.py
$PY experiments/exp99_temporal_stability.py
```

All three read `experiments/data/block_value_panel_delivered_2026H1.parquet`, which is
bundled: **935,314 blocks**, 2026-02-21 to 2026-07-10 (UTC), median `0.0103`, mean
`0.0284`, p99.9 `1.366`, max `568.43` ETH. Rebuilding it from scratch is optional:

```bash
$PY experiments/exp103_fetch_delivered_payloads.py   # ~85 min, 8 relays in parallel
$PY experiments/exp104_build_delivered_panel.py      # merge, adjudicate, verify
```

`exp104` prints both cross-checks it runs: `parent_hash` chaining agrees with the
delivered records on 100.0% of 172,088 overlapping block hashes (99.5% on values), and
the archive's `block_fee_recipient` for the delivered hash matches the on-chain coinbase
on 99.995% of the 145,509 blocks where both exist (8 mismatches).
It also reports the 314 reorganised heights, of which 216 are adjudicated by the
chaining reconstruction and 98 dropped.

### Spec-Faithfulness Audit (`sec:specaudit`)

```bash
$PY -m pytest difftest/ -q                       # 293 passed, 0 skipped
# the two predicate-level differentials the paper's boundary claims rest on:
$PY -m pytest \
  difftest/test_primitives.py::TestTimelinessPredicatesAgainstPyspec \
  difftest/test_forkchoice.py::TestPayloadGateConsumersAgainstPyspec \
  -q -rs                                         # 160 passed, 257/256 boundary vs pyspec
```

Of the 293 tests, 206 execute the generated gloas spec. The four functions the paper's
claims rest on — `payload_timeliness`, `payload_data_availability`,
`should_build_on_full`, `should_extend_payload` (plus `get_payload_status_tiebreaker`) —
are executed side by side with the spec on vote vectors built from shared parameters, at
the mainnet committee size. The sweep is exhaustive over the seat count: for every
not-present count in 0–512 the port and the spec agree, the least count satisfying
`timely=False` is 257 in both, and the least number of withheld affirmations that
defeats `timely=True` is 256 in both.

The differential layer requires the executable gloas pyspec. Build it once:

```bash
cd $CONSENSUS_SPECS            # $CONSENSUS_SPECS
pip install uv && PATH="$(dirname $(which python)):$PATH" make _pyspec
# runtime deps for importing the generated gloas spec into pbs-gym (py3.10):
$PY -m pip install eth-remerkleable==0.1.31 trie==3.1.0 lru-dict==1.4.1 \
    frozendict==2.4.7 eth-typing eth-utils eth-hash hexbytes rlp cytoolz toolz \
    sortedcontainers ckzg cachebox pycryptodome py-arkworks-bls12381
```

If the pyspec is absent, the `TestAgainstPyspec` layer self-skips with
`gloas pyspec not importable`; the sim-internal behavioral tests still run. Override
the generated-spec path with `EPBS_PYSPEC_DIR`.

### Mitigations and Defenses (`sec:mitigations`)

```bash
$PY experiments/exp86_mitigation_eval.py
```

Mitigations that re-couple the two gates address different links of the attack chain:
`exp86_mitigation_eval.py` evaluates M1 (coupling payment to verified delivery) as an
accounting counterfactual that refunds orphaned bids ex post on the simulated attack
trajectories (raising victim utility from `-258.4`M gwei to `0.0` gwei by eliminating
bid loss, without recovering foregone execution profit or modeling certificate
verification); an accountable-vote penalty (M2) establishes a stake-at-risk per-seat
cost floor on top of the exogenous reservation price on the signing route (a fixed sum
for a fixed 512-seat committee penalized on individual balances); and growing committee
size with the validator set or weighing sampled votes by balance (M3) alters the fixed
257-seat pivotal count toward validator-set or stake scaling.
→ `exp86_mitigation_eval_s16.json`.

## Main artifacts (tracked JSON)

Under `experiments/figures/results/`, produced by the commands above:
`exp81_ptc_orphan_probe_s8_t64.json`, `exp86_mitigation_eval_s16.json`,
`exp92_exact_ptc_payment_boundary.json`,
`exp95_empirical_operator_concentration.json`, `exp98_breakeven_frontier.json`,
`exp101_mutation_audit.json`, `exp102_orphan_persistence.json`, and the three
figures `fig_block_value_distribution`, `fig_breakeven_frontier`,
`fig_temporal_stability`.

Outputs of the superseded experiments remain alongside them under their own
`exp82`/`exp83`/`exp84`/`exp85`/`exp87`/`exp88` names.


## Simulator and spec anchor

- Simulator package: `epbs/` (fork-choice `forkchoice.py`, PTC/timeliness
  `primitives.py`, committee sampling `committee.py`, tier-2 environment
  `env_tier2.py`, payments `builder_payments.py`, rewards `rewards.py`).
- Top-level config: `config.py` (`PTC_SIZE=512`, `PAYLOAD_TIMELY_THRESHOLD=256`,
  `PROPOSER_SCORE_BOOST=40`).
- `exp81` and `exp86` reach `experiments/exp27_epbs_selfish_builder_markout.py`
  for the reveal and markout hooks, and through it `exp14_common` and
  `epbs.rl.coalition_env`; that chain is why `gymnasium` is a dependency of a run
  that trains nothing. The superseded experiments share the same hooks.

## Manuscript

Not distributed with this artifact; it will be linked from the top-level
`README.md` once published. This document is written to stand on its own in the
meantime, mapping each claim to the command that reproduces it.


## Superseded, kept for provenance

These sections mapped earlier drafts and are retained so the record of what was
replaced, and why, stays with the artifact. None of them backs a claim in the
current paper, and `reproduce.sh` does not run them; `exp88`, `exp94`,
`exp96` and `exp100` are not runnable at all, since the panels they read are no
longer distributed. The root `README.md` lists the same set.

### The pivotal set and its price (`sec:pivotal`) — reservation-price sensitivity

```bash
$PY experiments/exp82_ptc_bribe_economics.py
```

The pivotal set is a fixed `257` PTC seats, because the spec uses a strict
`> PAYLOAD_TIMELY_THRESHOLD` test with `PAYLOAD_TIMELY_THRESHOLD=256`.
A validly signed `not present` vote triggers no direct protocol-level penalty,
balance deduction, or slashing under the audited specification. The protocol-implied
direct-cost lower bound is therefore zero, but the specification does not determine
an operator's market reservation price. exp82 consequently treats the per-seat price
`p_seat` as an exogenous sensitivity parameter rather than deriving it from
`SIM_BASE_REWARD_GWEI` or a presumed forgone reward.

For default per-seat prices `0`, `0.00001`, `0.0001`, `0.001`, `0.01`, and `0.1`
ETH, the total 257-seat break-even costs are `0`, `0.00257`, `0.0257`, `0.257`,
`2.57`, and `25.7` ETH. Under the illustrative log-normal block-value distribution
(median 0.05 ETH, σ=1.27), the corresponding shares of profitably attackable blocks
are `100.0%`, `99.0%`, `70.0%`, `9.9%`, `0.096%`, and `0.000044%`. The zero-price
row is a protocol-cost lower bound, not a claim that operators can be recruited for
free; positive prices may reflect coordination, reputation, legal exposure,
counter-bribes, and pivotal-seat holdout power. The `exp82-v3` output is
`exp82_ptc_bribe_economics.json`.

### Victim harm, break-even, and re-capture (`sec:theft`)

Unconditional griefing (default calibration):

```bash
$PY experiments/exp83_ptc_theft_recapture.py
```

Victim: honest util `+59.7M` vs attacked `-256.8M`; loss/episode `316.5M` gwei
(`0.32` ETH), orphan_rate `0.99` — the builder pays for an empty block regardless of
re-capture. → `exp83_ptc_theft_recapture_default_s16_t64.json`.

Conditional theft (high-MEV calibration, mean ≈ 1 ETH):

```bash
$PY experiments/exp83_ptc_theft_recapture.py --expected-profit-gwei 1000000000
```

Selective theft is profitable on the high-value calibration under a conservative
25% re-capture across the three explicitly assumed per-seat prices. At ρ=0.25,
`p_seat = 0.00001 / 0.0001 / 0.001 ETH` (total 257-seat cost
`0.00257 / 0.0257 / 0.257 ETH`) gives
`+2755M / +2586M / +1202M` per episode. These prices are sensitivity inputs, not
protocol-derived validator losses.
→ `exp83_ptc_theft_recapture_highmev_s16_t64.json`.

### What the economics leave open (`sec:feasibility`) — deployment preconditions

The manuscript states four deployment preconditions (recruitment, verifiable
conditional payment, ex-ante targeting, re-capture) and reports **no** learned
deployment policy.  The two scripts below back no table or claim in the paper; they
are retained only so the earlier selective-attack exploration stays reproducible.

```bash
$PY experiments/exp84_selective_attack_oracle.py     # SUPERSEDED: not cited by the paper
$PY experiments/exp85_selective_attack_neural.py     # SUPERSEDED: not cited by the paper
```

exp84 uses `p_seat=0.0014 ETH` by default. Selectivity beats indiscriminate attack
by a wide margin. The cost-aware state-conditional rule has a higher point estimate
than the best fixed signal threshold (`836.3M` versus `793.7M` gwei), but its paired
CI includes zero (`CI_low=-21.0M`), so `sc_beats_signal=False` and no superiority
claim is made. exp85 reports all five neural initializations rather
than selecting the best run. None exceeds the tuned signal or two-feature net-value
threshold: neural mean `-329.6M` gwei (sample SD `122.6M`, range `-411.4M` to
`-114.0M`) versus signal `+812.7M` and net-value `+811.6M`. Because those
thresholds are selected on the evaluation episodes, this is descriptive negative
evidence rather than a formal out-of-sample superiority test: learning does not
strengthen the attack claim. → `exp84_selective_attack_oracle_s*.json`,
`exp85_selective_attack_neural_bf0.3_pseat0p0014.json`.

### Calibration: block value and the re-capture proxy (`sec:calibration`)

```bash
$PY experiments/exp87_empirical_block_value.py
```

Upgrades exp82's log-normal to a cached sample of `n=4800` mainnet relay blocks
(median `0.0087`, mean `0.0317` ETH; top 20% of blocks hold `79.8%` of value).
Because the attack is selective, the load-bearing quantity is *value* attackable, not
*blocks*. At `p_seat=0.0001 ETH`, the total break-even is `0.0257 ETH`; `10.1%`
of blocks clear it and those blocks hold `73.6%` of sampled value. At
`p_seat=0.001 ETH`, only `0.8%` of blocks clear the `0.257 ETH` break-even but
they hold `59.1%` of sampled value. These are ex-post distributional sensitivities,
not evidence of pre-slot identification. Cached sample: `exp87_block_value_sample.json`;
result: `exp87_empirical_block_value.json`.

> **Retired.** `exp88`, `exp94`, `exp96` and `exp100` read the earlier top-bid panels,
> which are no longer distributed: matching a bid's `block_fee_recipient` against the
> on-chain coinbase and taking the maximum does not identify the delivered block, since
> one slot's candidate bids share a fee recipient but carry different block hashes. The
> paper's value side now comes from the relays' own `proposer_payload_delivered` records
> (`exp103` + `exp104`). The scripts are kept for provenance and marked retired in their
> own docstrings; they back no claim in the manuscript.

### The pivotal set and its price (`sec:pivotal`) — PTC operator concentration

```bash
$PY experiments/exp93_ptc_operator_concentration.py
```

`100,000` synthetic 512-seat committees per cell, reporting medians with 5–95 %
intervals: how many additional seats and how many *distinct operators* the 257-seat
predicate requires under different operator-concentration profiles.  With no
pre-owned stake the attacker must add `257` seats; under a `Zipf(128, alpha=1.0)`
operator distribution those seats sit with a median of `8` distinct operators, and at
a `33.3%` pre-owned share only `86` further seats spread over `2` operators.  This is
a synthetic coordination envelope, **not** a mainnet validator-to-operator census and
not evidence that any operator would accept a bribe.
Output: `exp93_ptc_operator_concentration.json` and `.md`.
