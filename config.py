"""Global configuration for the ePBS Tier 1 simulation.

Timing constants mirror consensus-specs/specs/gloas. The basis-point (BPS)
values are fractions of one slot; exact values must be taken from the pinned
consensus-specs commit at differential-test time (see difftest/).
"""
from __future__ import annotations

from dataclasses import dataclass

# --- slot timing (gloas) ---------------------------------------------------
SECONDS_PER_SLOT: int = 12
MILLIS_PER_SLOT: int = SECONDS_PER_SLOT * 1000

# Basis-point fractions of a slot. Values pinned to consensus-specs gloas
# (eth_consensus_specs.gloas.mainnet config). 10_000 BPS == one full slot.
PAYLOAD_DUE_BPS: int = 5_000              # builder payload-reveal deadline
PAYLOAD_ATTESTATION_DUE_BPS: int = 7_500  # PTC attestation deadline
ATTESTATION_DUE_BPS_GLOAS: int = 2_500    # regular beacon attestation deadline

# PTC
PTC_SIZE: int = 512
# > PAYLOAD_TIMELY_THRESHOLD votes needed for a payload to count as timely.
PAYLOAD_TIMELY_THRESHOLD: int = PTC_SIZE // 2
DATA_AVAILABILITY_TIMELY_THRESHOLD: int = PTC_SIZE // 2

# --- epoch / committee structure (gloas) ----------------------------------
# Mainnet defaults; difftest cross-checks against pyspec minimal preset
# (which uses SLOTS_PER_EPOCH=8, PTC_SIZE=16).
SLOTS_PER_EPOCH: int = 32
MAX_COMMITTEES_PER_SLOT: int = 64
MIN_SEED_LOOKAHEAD: int = 1

# --- fork-choice thresholds (gloas) ---------------------------------------
# `REORG_*_WEIGHT_THRESHOLD` and `PROPOSER_SCORE_BOOST` are used by
# `calculate_committee_fraction(state, pct)` as percentage multipliers of one
# slot's committee weight. Values pinned to pyspec; diff-tested in Tier 2a.
REORG_HEAD_WEIGHT_THRESHOLD: int = 20      # %; weak head iff < 20% of slot committee
REORG_PARENT_WEIGHT_THRESHOLD: int = 160   # %; strong parent iff > 160% of slot committee
PROPOSER_SCORE_BOOST: int = 40             # %; proposer-boost weight


# The Tier 1 free-option knobs that used to live here (SimConfig/DEFAULT) went
# with the single-slot layer: nothing in this artifact read them, and their
# payment comment described a withheld payload rather than the timely-delivery
# case the paper is about, which is the opposite reading of the settlement rule.
