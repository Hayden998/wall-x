"""Public, local-directory SDK with a mandatory numerical admission check."""

from dataclasses import replace
from pathlib import Path

from wall_x.inference.cerebellum.config import WallXEngineConfig


class WallXDualHeadPolicy:
    """One synchronous policy per process; returns actions, never executes them."""

    def __init__(self, engine, report):
        self._engine = engine
        self.selfcheck_report = report

    @classmethod
    def from_pretrained(cls, pretrained_model_dir, *, device=None, compile_mode=None):
        from wall_x.inference.cerebellum.selfcheck import (
            asset_fingerprint,
            check_baseline,
            load_baseline,
        )

        root = Path(pretrained_model_dir).resolve(strict=True)
        config = WallXEngineConfig.from_file(root / "deployment" / "engine.json")
        if Path(config.checkpoint_dir) != root:
            raise ValueError("Bundle configuration must refer to its own checkpoint")
        if not config.golden_path or not Path(config.golden_path).is_file():
            raise FileNotFoundError("Bundle requires golden_selfcheck.npz")
        overrides = {}
        if device is not None:
            overrides["device"] = device
        if compile_mode is not None:
            overrides["compile_mode"] = compile_mode
        config = replace(config, **overrides)
        baseline = load_baseline(config.golden_path, config, asset_fingerprint(config))
        from wall_x.inference.cerebellum.engine import WallXEngine

        engine = WallXEngine(config)
        report = check_baseline(engine, baseline, config.golden_path)
        if report["status"] != "passed":
            raise RuntimeError(f"Bundle numerical selfcheck failed: {report}")
        engine.reset()
        return cls(engine, report)

    @property
    def metadata(self):
        return self._engine.metadata

    def infer(self, observation):
        """Accept the existing desktop wire observation and return serialized actions."""
        return self._engine.infer(observation)

    def reset(self):
        self._engine.reset()

    def serve(self, *, host=None, port=None):
        from wall_x._vendor.harrix.serving.websocket_policy_server import (
            WebsocketPolicyServer,
        )

        config = self._engine.config
        WebsocketPolicyServer(
            self,
            host=config.host if host is None else host,
            port=config.port if port is None else port,
            metadata=self.metadata,
        ).serve_forever()
