"""Train missing mirror teachers, distil all of them and run PPO on all ordered deck pairs."""

import argparse
import json

from ptcg_rl.rl.experiment import read_recipe
from ptcg_rl.rl.mirrors import plan_mirrors, run_mirrors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", help="override the root directory for the whole pipeline")
    parser.add_argument("--smoke", action="store_true", help="small end-to-end check")
    parser.add_argument("--resume", action="store_true", help="continue the same plan under the same run directory")
    parser.add_argument("--print-config", action="store_true", help="preview the resolved stages without training")
    args = parser.parse_args()
    try:
        plan = plan_mirrors(read_recipe(args.config), run=args.run, smoke=args.smoke)
        if args.print_config:
            print(json.dumps(plan.settings(), indent=2))
        else:
            run_mirrors(plan, resume=args.resume)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
