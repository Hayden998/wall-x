"""Validate or serve a self-contained dual-head model bundle."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("selfcheck", "serve"))
    parser.add_argument("pretrained_model_dir")
    parser.add_argument("--device")
    parser.add_argument("--compile-mode", choices=("off", "prepared", "cuda_graph"))
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--report")
    args = parser.parse_args()
    from wallx_infer import WallXDualHeadPolicy

    policy = WallXDualHeadPolicy.from_pretrained(
        args.pretrained_model_dir, device=args.device, compile_mode=args.compile_mode
    )
    result = json.dumps(policy.selfcheck_report, indent=2)
    if args.report:
        Path(args.report).write_text(result + "\n")
    print(result, flush=True)
    if args.command == "serve":
        policy.serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
