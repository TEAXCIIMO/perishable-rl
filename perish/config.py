"""Cold-chain perishable inventory with dual sourcing and weekly demand.

Timeline of one simulated day (index t, weekday dow):
  morning  : the express order placed last night arrives (full shelf life m);
             the regular order placed L_r - 1 days earlier arrives. With
             probability rho the regular shipment suffered a cold-chain
             temperature excursion and arrives with only m - delta days of
             life (the damage is observed on arrival).
             Stock above the cold-room capacity C is discarded (overflow).
  day      : Poisson demand with mean lam * DOW_FACTORS[dow] is served FIFO;
             unmet demand is lost.
  evening  : unsold units with 1 day of life left expire; the rest age.
  decision : order r units from the regular supplier and e units express.

Decision state (all integers):
  s = (x_1..x_{m-1}, o_1..o_{L_r-1}, dow)
  x_i : on-hand units with i days of life left (x_1 = oldest)
  o_j : regular order arriving in j days (o_1 = arrives with tomorrow's batch)
  dow : weekday of the next simulated day (0 = Monday)
"""
from dataclasses import dataclass, replace

VAL_SEED = 7        # tuning heuristics / selecting RL checkpoints
TEST_SEED = 2026    # final reported numbers
LB_SEED = 4242      # hindsight lower-bound experiment

# Monday..Sunday multipliers (mean 1): Friday/Saturday peak, as in grocery retail.
DOW_FACTORS = (0.85, 0.85, 0.90, 1.00, 1.15, 1.35, 0.90)


@dataclass(frozen=True)
class Instance:
    name: str
    m: int                 # shelf life on normal arrival (days)
    Lr: int                # regular lead time (>= 2; express lead time is 1)
    delta: int             # shelf-life days lost when the cold chain breaks
    rho: float = 0.2       # probability a regular shipment is damaged
    lam: float = 3.0       # mean daily demand (before weekday factor)
    Qr: int = 8            # max regular order
    Qe: int = 4            # max express order
    C: int = 16            # cold-room capacity (on-hand units after arrival)
    cr: float = 3.0        # regular unit cost
    ce: float = 5.0        # express unit cost
    h: float = 1.0         # holding cost per unit kept overnight
    p: float = 10.0        # lost-sale penalty
    w: float = 5.0         # waste penalty per expired / discarded unit
    gamma: float = 0.99

    @property
    def dim(self) -> int:
        return (self.m - 1) + (self.Lr - 1) + 1

    @property
    def n_actions(self) -> int:
        return (self.Qr + 1) * (self.Qe + 1)

    def with_(self, **kw) -> "Instance":
        return replace(self, **kw)


INSTANCES = {
    "A": Instance("A", m=3, Lr=2, delta=1),   #     9,639 states: DP in seconds
    "B": Instance("B", m=4, Lr=2, delta=1),   #    61,047 states: DP in minutes
    "C": Instance("C", m=5, Lr=3, delta=2),   # 2,747,115 states: DP out of reach
}
DP_INSTANCES = ["A", "B"]
RHO_GRID = [0.0, 0.1, 0.2, 0.3]
