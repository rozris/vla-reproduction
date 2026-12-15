"""Explicit four-suite Aligned Tail B entry point. Does not resume Spatial v3 or GO."""
from go_sweep import main
from tail_spec import FOUR_PLAN

if __name__=="__main__":
    main(FOUR_PLAN)
