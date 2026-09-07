"""Lightweight ePBS (EIP-7732 / gloas) simulation.

Shared base:
    primitives  -- consensus primitives ported from consensus-specs/specs/gloas

The single-slot free-option layer this package also carries in the shared
development tree (price, economics, env, metrics, strategy, and the PPO
optimizer) is not part of this artifact: no claim in the paper rests on it.
What remains under rl/ is the coalition environment and its template
metadata, which the mark-to-settlement experiments import.

Tier 2a (multi-slot ePBS fork choice + adversaries):
    committee   -- validator pool, shuffle, beacon committee, PTC
    attestation -- Attestation / PayloadAttestation + validate / update_latest_messages
    forkchoice  -- LMD-GHOST + payload-status fork choice, Store, handlers
    network     -- MessageBus (non-spec; invariant-tested)
    adversary   -- Honest / ExAnteReorg / PayloadLever / Staircase adversaries
    env_tier2   -- multi-slot chain simulation (FFG opt-in via Tier2Config)

Tier 2b (Casper FFG):
    ffg         -- weigh_/process_justification_and_finalization,
                   update_checkpoints (epoch-boundary FFG processing)
"""

__version__ = "0.3.0"
