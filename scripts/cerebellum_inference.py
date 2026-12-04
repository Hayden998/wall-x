"""Record/check a golden sample or serve, using the same engine configuration."""

import argparse
import json
import logging
import time
from dataclasses import asdict, replace
from pathlib import Path

from wall_x.inference.cerebellum.config import WallXEngineConfig

logger = logging.getLogger("wall_x.serving.startup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("show-config", "record-golden", "selfcheck", "serve")
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--report")
    parser.add_argument(
        "--checkpoint-path", help="Require the config to target this checkpoint"
    )
    parser.add_argument("--host", help="Override the engine bind address")
    parser.add_argument("--port", type=int, help="Override the engine bind port")
    args = parser.parse_args()
    if args.command != "show-config":
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            force=True,
        )
    try:
        run(args)
    except Exception as exc:
        if args.report:
            Path(args.report).write_text(
                json.dumps(
                    {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                    indent=2,
                )
                + "\n"
            )
        raise


def run(args):
    started_at = time.monotonic()
    config = WallXEngineConfig.from_file(args.config)
    if getattr(args, "checkpoint_path", None) is not None:
        from scripts.resolve_serving_config import checkpoint_root

        if Path(config.checkpoint_dir).resolve() != checkpoint_root(
            args.checkpoint_path
        ):
            raise ValueError(
                "Engine config checkpoint_dir does not match --checkpoint-path; "
                "use a checkpoint-relative deployment config."
            )
    overrides = {
        name: getattr(args, name)
        for name in ("host", "port")
        if getattr(args, name, None) is not None
    }
    config = replace(config, **overrides)
    if args.command == "show-config":
        print(json.dumps(asdict(config), indent=2))
        return
    from wall_x.inference.cerebellum.selfcheck import (
        asset_fingerprint,
        check_baseline,
        load_baseline,
        record_baseline,
    )

    if not config.golden_path:
        raise ValueError(
            "golden_path is required; serve validates it before opening a socket"
        )
    if args.command == "record-golden" and Path(config.golden_path).exists():
        raise FileExistsError(config.golden_path)
    if args.command != "record-golden" and not Path(config.golden_path).is_file():
        raise FileNotFoundError(config.golden_path)
    logger.info(
        "Startup: verifying checkpoint and calibration assets: %s",
        config.checkpoint_dir,
    )
    assets = asset_fingerprint(config)
    baseline = (
        None
        if args.command == "record-golden"
        else load_baseline(config.golden_path, config, assets)
    )
    from wall_x.inference.cerebellum.engine import WallXEngine

    logger.info("Startup: assets validated; loading model on %s...", config.device)
    engine = WallXEngine(config)
    logger.info(
        "Startup: model loaded; %s (acceleration=%s)...",
        "recording golden baseline" if baseline is None else "running golden selfcheck",
        config.compile_mode,
    )
    report = (
        record_baseline(engine, config.golden_path, assets)
        if baseline is None
        else check_baseline(engine, baseline, config.golden_path)
    )
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if report["status"] == "failed":
        logger.error("Startup selfcheck failed; service will not accept connections")
        raise SystemExit(1)
    logger.info(
        "Startup check completed: status=%s elapsed_s=%.2f",
        report["status"],
        time.monotonic() - started_at,
    )
    if args.command == "serve":
        from wall_x._vendor.harrix.serving.websocket_policy_server import (
            WebsocketPolicyServer,
        )

        engine.reset()
        WebsocketPolicyServer(
            engine, host=config.host, port=config.port, metadata=engine.metadata
        ).serve_forever()


if __name__ == "__main__":
    main()
