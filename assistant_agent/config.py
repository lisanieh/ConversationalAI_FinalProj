"""Shared constants for the assistant agent: actions, costs, slots and slot types.

The slot schema is taken from ``robot_customer.goal_builder`` so the agent asks
for exactly the slots the customer's goal can contain.
"""

from __future__ import annotations

from robot_customer.goal_builder import CONTACT_SLOTS, DOMAIN_SLOTS

DOMAINS = tuple(DOMAIN_SLOTS)                       # ("hotel", "restaurant")
ALL_SLOTS = sorted({s for v in DOMAIN_SLOTS.values() for s in v} | set(CONTACT_SLOTS))


def schema(domain: str) -> list[str]:
    """Slots the agent collects for a domain, in asking order."""
    return DOMAIN_SLOTS[domain] + CONTACT_SLOTS


# Repair actions U2R chooses between. They are also the labels the robot
# customer's router reads (lowercase, see robot_customer/router.py).
ACTIONS = ("accept", "confirm", "spell", "type")

# c_a in Eq. (1): user effort per action, and C_w: cost of committing a wrong
# value, both in SECONDS of the customer's time. These are only priors: once the
# fit phase has run, U2R uses the measured mean effort per action (outcomes.json,
# from effort.EffortModel). C_w = 60 s means "a wrong booking costs the customer
# about a minute to notice and fix"; it is swept in the robustness analysis.
# "reask" is the plain voice re-ask used after a "no" to a confirmation.
EFFORT = {"accept": 0.0, "confirm": 3.0, "spell": 10.0, "type": 12.0, "reask": 4.0,
          "readback": 3.0, "retype": 12.0,     # readback / retype: the checks after a typed value
          "recheck": 3.0,                      # reading back a spoken correction
          "spellback": 3.0}                    # reading back a spelled value
C_W = 60.0

SLOT_TYPE = {
    "name": "name", "email": "email", "phone": "phone",
    "people": "number", "stay": "number", "time": "time", "day": "day",
    "area": "category", "pricerange": "category", "type": "category", "food": "category",
}
SLOT_TYPES = ["name", "email", "phone", "number", "time", "day", "category", "other"]
ENTITY_SLOTS = {"name", "email", "phone"}


def slot_type(slot: str) -> str:
    return SLOT_TYPE.get(slot, "other")


# Spelling letter by letter only makes sense for open-vocabulary strings. Nobody is
# asked to spell "south" or "18:00", and in the midterm logs doing so broke values
# that were already right (moderate -> moderit, 18:00 -> 1 800).
SPELL_SLOT_TYPES = {"name", "email"}


def can_spell(slot: str) -> bool:
    return slot_type(slot) in SPELL_SLOT_TYPES


def allowed_actions(slot: str, can_type: bool = True) -> tuple[str, ...]:
    """The repair actions that may be used for this slot (and this customer)."""
    return tuple(a for a in ACTIONS
                 if not (a == "spell" and not can_spell(slot)) and not (a == "type" and not can_type))


def resolve_action(slot: str, action: str, can_type: bool = True) -> tuple[str, str]:
    """Map a requested action onto one that is allowed: (action, repair_channel).

    spell on a slot that is not spelled          -> confirm  ("spell->confirm")
    type for a customer who cannot type          -> spell    ("spell_fallback"),
                                                    or confirm ("confirm_fallback") if not spellable
    """
    if action == "type" and not can_type:
        return ("spell", "spell_fallback") if can_spell(slot) else ("confirm", "confirm_fallback")
    if action == "spell" and not can_spell(slot):
        return "confirm", "spell->confirm"
    return action, action


# Whisper features of the slot error estimator (the audio part computes them).
NUM_FEATURES = ["min_logprob", "mean_logprob", "agreement",
                "no_speech_prob", "compression_ratio", "snr_est"]
