"""Experiment 86 -- mitigation evaluation for the PTC-orphan attack.

The attack (exp81-85) exploits the DECOUPLING of the two gates: a bribed PTC
orphans a payload (timeliness gate) while the builder's payment settles anyway
(payment gate). We evaluate three candidate defenses, each cutting a different
link in the chain, and evaluate M1 as an accounting counterfactual over the
simulated attack trajectories.

  M1  void the builder's pending payment on an orphaned payload instead of
      settling it. What is measured here is an accounting counterfactual over
      the timely-delivery attack trajectory: the simulation runs the protocol as
      specified and the refund is added afterwards. No delivery certificate is
      verified and no payment-void transition is implemented. Section 5 is
      explicit that voiding on final canonicality alone would let a builder
      withhold and escape its bid, so a deployable M1 needs a record of timely,
      valid, commitment-consistent and sufficiently available delivery -- which
      this script does not model.
  M2  attach a penalty P to a cast timeliness vote, raising the per-seat
      recruitment cost from p_seat to p_seat + P. Analytic. It binds the signing
      route only: a withheld vote leaves no object to adjudicate. A per-seat
      stake-linked P establishes a stake-at-risk per-seat cost floor (a fixed
      sum across 257 seats for a fixed 512-seat committee penalized on
      individual validator balances), whereas stake-weighted votes alone do not
      put stake at risk.
  M3  make the pivotal mass stake-proportional. Analytic, and conditional on the
      variant: enlarging a still-fixed committee only moves 257 to another fixed
      number; growing committee size with the active validator set restores
      validator-set participant scaling, while balance-weighting sampled votes
      alters pivotal voting mass (concentrating power in 2048-ETH validators)
      without putting stake at risk unless combined with M2 accountability
      (Section 5).

Honest scope: M1 eliminates out-of-pocket bid loss on orphaned slots but NOT the
MEV recapture exposure nor the victim's foregone execution profit (the victim's
block still does not land). M2 establishes a signing-route cost floor (blind to
withholding), while M3 addresses fixed-seat scaling by variant.

M1 accounting: under the mitigation the bid on every orphaned slot is refunded
(never settles), so the victim's realized debit drops by the sum of those bids.
We reuse the exp83 episode runner to identify orphaned slots and read each slot's
bid from the same hook that drives the simulator.

Run: python experiments/exp86_mitigation_eval.py [--seeds 16]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from epbs.committee import MAX_EFFECTIVE_BALANCE_GWEI  # noqa: E402
from epbs.adversary import HonestAdversary  # noqa: E402
from epbs.env_tier2 import Tier2Config, Tier2Environment  # noqa: E402
from epbs.forkchoice import PayloadStatus  # noqa: E402
from experiments.exp27_epbs_selfish_builder_markout import (  # noqa: E402
    MarkoutParams, MarkoutHooks, HONEST_POLICY, SELFISH_BUILDER_INDEX,
    _builder_debit_mark_to_settlement,
)

OUT_DIR = Path(__file__).resolve().parent / "figures" / "results"
GWEI_PER_ETH = 1e9


def _run(seed, params, attack: bool) -> dict:
    """One episode. Returns victim utility plus the bid refunded by mitigation M1
    (the sum of bids the victim paid on orphaned slots)."""
    hooks = MarkoutHooks(seed=seed, params=params, policy=HONEST_POLICY)

    def ptc_vote_hook(ptc_idx, slot, local_view_present):
        if not attack or not local_view_present:
            return None
        return False  # bribed PTC: vote not-present -> orphan

    cfg = Tier2Config(
        num_validators=params.num_validators, num_builders=params.num_builders,
        num_slots=params.slots, committee_size=params.committee_size, enable_ffg=True,
        byzantine_validators=set(), byzantine_builders={SELFISH_BUILDER_INDEX},
        seed=seed.to_bytes(32, "little"),
        bid_value_override_hook=hooks.bid_value_override,
        forced_builder_action_hook=hooks.forced_builder_action,
        ptc_vote_hook=ptc_vote_hook,
    )
    env = Tier2Environment(cfg, HonestAdversary())
    env.reset()
    env.begin_episode()
    events = []
    while not env.episode_done():
        ev, _ = env.advance_one_slot()
        events.append(ev)
    env.finalise_episode()
    debit = _builder_debit_mark_to_settlement(env, SELFISH_BUILDER_INDEX)

    by_parent = {ev.parent_root: ev for ev in events}
    victim_exec = 0.0
    refund_m1 = 0.0            # bids paid on orphaned slots (voided under M1)
    n_rev = n_orph = n_cens = 0
    for ev in events:
        if ev.winner_builder_index != SELFISH_BUILDER_INDEX or not ev.payload_revealed:
            continue
        n_rev += 1
        child = by_parent.get(ev.block_root)
        if child is None:
            # A reveal in the final simulated slot has no observed successor, so
            # neither branch of the payload status is evidence. exp81 records the
            # same case as right-censored; counting it as a surviving payload would
            # credit the victim with execution value it was never observed to keep.
            n_cens += 1
            continue
        v_t = hooks.realised_profit_gwei(SELFISH_BUILDER_INDEX, ev.slot)
        orphaned = child.parent_status == PayloadStatus.EMPTY
        if orphaned:
            n_orph += 1
            refund_m1 += float(hooks.bid_value_override(SELFISH_BUILDER_INDEX, ev.slot))
        else:
            victim_exec += v_t
    return {
        "victim_utility": victim_exec - debit,          # baseline (no mitigation)
        "victim_utility_m1": victim_exec - debit + refund_m1,  # orphaned bids voided
        "refund_m1": refund_m1,
        "n_revealed": n_rev, "n_orphaned": n_orph,
        "n_censored": n_cens, "n_evaluable": n_rev - n_cens,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--num-builders", type=int, default=8)
    ap.add_argument("--expected-profit-gwei", type=float, default=30_000_000.0)
    ap.add_argument("--markout-sigma-frac", type=float, default=1.15)
    # M2/M3 analytic: an exogenous baseline reservation price plus protocol-level
    # accountability penalties. The current audited protocol penalty is zero.
    ap.add_argument("--baseline-per-seat-price-eth", type=float, default=0.0014)
    ap.add_argument("--accountability-penalties-eth", type=str, default="0,0.001,0.01")
    ap.add_argument("--stake-penalty-fracs", type=str, default="0.001,0.01")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    params = MarkoutParams(
        num_builders=args.num_builders, slots=args.slots,
        expected_profit_gwei=args.expected_profit_gwei,
        markout_sigma_frac=args.markout_sigma_frac,
    )
    seeds = list(range(4000, 4000 + args.seeds))
    if args.baseline_per_seat_price_eth < 0:
        ap.error("--baseline-per-seat-price-eth must be non-negative")
    baseline_per_seat_gwei = args.baseline_per_seat_price_eth * GWEI_PER_ETH
    stake_gwei = float(MAX_EFFECTIVE_BALANCE_GWEI)  # 32 ETH validator stake
    pivotal = config.PAYLOAD_TIMELY_THRESHOLD + 1  # strict > threshold false votes

    honest = [_run(s, params, attack=False) for s in seeds]
    atk = [_run(s, params, attack=True) for s in seeds]

    h_util = statistics.mean(r["victim_utility"] for r in honest)
    a_util = statistics.mean(r["victim_utility"] for r in atk)
    a_util_m1 = statistics.mean(r["victim_utility_m1"] for r in atk)
    griefing = a_util - a_util_m1  # negative of the refunded out-of-pocket loss
    refund = statistics.mean(r["refund_m1"] for r in atk)
    # Over evaluable reveals: a censored one is not evidence either way.
    orph_rate = statistics.mean(r["n_orphaned"] / r["n_evaluable"] if r["n_evaluable"] else 0
                                for r in atk)
    n_cens_total = sum(r["n_censored"] for r in atk)
    n_eval_total = sum(r["n_evaluable"] for r in atk)

    print("=== M1: couple payment to verified delivery (accounting counterfactual) ===")
    print(f"victim util  honest        = {h_util/1e6:+8.1f}M gwei")
    print(f"victim util  attack, no M1 = {a_util/1e6:+8.1f}M gwei  (orphan_rate={orph_rate:.2f} "
          f"over {n_eval_total} evaluable reveals; {n_cens_total} right-censored)")
    print(f"victim util  attack, M1 counterfactual (ex-post bid refund) = {a_util_m1/1e6:+8.1f}M gwei")
    print(f"  -> out-of-pocket bid loss removed by M1 = {refund/1e6:.1f}M gwei/episode "
          f"({refund/GWEI_PER_ETH:.4f} ETH)")
    print(f"  -> residual (foregone execution profit + MEV recapture exposure) NOT fixed by M1 alone\n")

    print("=== M2: accountable PTC vote (signing route only; raises per-seat cost floor) ===")
    print(f"exogenous baseline p_seat={args.baseline_per_seat_price_eth:.6f} ETH; "
          f"current protocol penalty=0; pivotal={pivotal} (fixed)")
    # Section 5 quotes the protocol-implied lower bound, which sets the unknown
    # external price to zero and leaves 257P. The sweep below starts from this
    # script's non-zero baseline instead, so the two do not line up unless the
    # baseline is passed as 0; print the bound so the difference is visible
    # rather than looking like an arithmetic error.
    print(f"  protocol-implied lower bound (baseline p_seat=0, the figure Section 5 "
          f"quotes): P=0.001 -> {pivotal * 0.001:.3f} ETH; "
          f"stake-scaled 0.1% of 32 ETH -> {pivotal * 0.001 * 32:.2f} ETH; "
          f"1% -> {pivotal * 0.01 * 32:.2f} ETH")
    m2_rows = []
    for penalty_eth in (float(x) for x in args.accountability_penalties_eth.split(",")):
        if penalty_eth < 0:
            ap.error("--accountability-penalties-eth must contain non-negative values")
        per_seat_eth = args.baseline_per_seat_price_eth + penalty_eth
        total_cost_eth = pivotal * per_seat_eth
        m2_rows.append({
            "accountability_penalty_per_seat_eth": penalty_eth,
            "total_per_seat_cost_eth": per_seat_eth,
            "total_recruitment_cost_eth": total_cost_eth,
        })
        print(f"  P={penalty_eth:.4f} ETH/seat -> total recruitment cost "
              f"(break-even MEV)={total_cost_eth:.4f} ETH")
    m3_rows = []
    print("  per-seat stake-linked penalty (stake-at-risk cost floor on 257 distinct 32-ETH seats):")
    for sf in (float(x) for x in args.stake_penalty_fracs.split(",")):
        per_seat_gwei = baseline_per_seat_gwei + sf * stake_gwei
        total_cost_eth = pivotal * per_seat_gwei / GWEI_PER_ETH
        m3_rows.append({
            "stake_penalty_frac": sf,
            "total_per_seat_cost_eth": per_seat_gwei / GWEI_PER_ETH,
            "total_recruitment_cost_eth": total_cost_eth,
        })
        print(f"  P = {sf:.3f} x 32ETH -> signing-route cost floor = {total_cost_eth:.2f} ETH "
              f"(fixed sum across 257 seats unless committee size or penalty rate scales with total stake)")

    print("\n=== M3: validator-set-scaled / balance-weighted PTC ===")
    print("  growing committee size with active validator count scales both routes' seat counts")
    print("  with the validator set; balance-weighting sampled votes alters pivotal mass without")
    print("  putting stake at risk unless combined with M2 accountability.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"exp86_mitigation_eval_s{args.seeds}.json"
    out.write_text(json.dumps({
        "schema": "exp86-v3",
        "m1_victim_honest_gwei": h_util,
        "m1_victim_attack_no_mit_gwei": a_util,
        "m1_victim_attack_mit_gwei": a_util_m1,
        "m1_griefing_removed_gwei": refund,
        "orphan_rate": orph_rate,
        "n_evaluable_reveals": n_eval_total,
        "n_right_censored_reveals": n_cens_total,
        "pivotal_members": pivotal,
        "protocol_direct_penalty_eth": 0.0,
        "reservation_price_model": "exogenous_per_seat",
        "baseline_per_seat_price_eth": args.baseline_per_seat_price_eth,
        "stake_gwei": stake_gwei,
        "m2_penalty_rows": m2_rows, "m3_stake_penalty_rows": m3_rows,
        "note": "M1 accounting counterfactual removes out-of-pocket bid loss without recovering foregone profit or preventing orphaning/recapture; M2 sets a signing-route per-seat cost floor; M3 alters fixed-seat scaling by variant.",
    }, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
