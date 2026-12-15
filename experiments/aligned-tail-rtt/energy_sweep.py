"""Four-suite B with an explicit board-energy contract and separate calibrations."""
from go_sweep import main
from tail_spec import ENERGY_PLAN

if __name__ == "__main__":
    main(ENERGY_PLAN)
