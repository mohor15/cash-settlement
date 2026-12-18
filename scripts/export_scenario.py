"""Dump the frozen demo MarketScenario to JSON (UTF-8).

    python scripts/export_scenario.py                 -> scenario_2026.json         (baseline, realism off)
    python scripts/export_scenario.py --realism        -> scenario_2026_realism.json (all five constraints on)

This is a pure serialization utility -- it runs no GA and no simulation. It exists so the
example scenario JSON showing the new realism fields is reproducible; nothing in the
optimizer/agent pipeline reads these files.
"""

import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.generator import generate_scenario
from src.data.schemas import RealismConfig

SEED = 2026
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_ALL_ON = RealismConfig(
    enable_processing_delays=True,
    enable_payment_rail_cutoffs=True,
    enable_borrow_draw_limits=True,
    enable_counterparty_limits=True,
    enable_fx_notional_limits=True,
)


def main() -> None:
    realism_on = "--realism" in sys.argv[1:]
    scenario = generate_scenario(SEED, realism=_ALL_ON if realism_on else None)
    out_name = "scenario_2026_realism.json" if realism_on else "scenario_2026.json"
    out_path = os.path.join(ROOT, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(scenario), f, indent=2, default=str)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
