"""Private local B1 test API; synthetic neutral poses by default, not sign data."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import asyncio

from isl_caption.api import create_app
from isl_caption.lexicon import NEUTRAL_IDLE_POSE
import uvicorn

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--origin", required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--delay-ms", type=int, default=0)
    parser.add_argument("--request-marker", type=Path)
    parser.add_argument("--audit-marker", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"chrome-extension://[a-p]{32}", args.origin):
        raise SystemExit("exact extension origin required")
    if not 0 <= args.delay_ms <= 3000:
        raise SystemExit("invalid fixture delay")
    with TemporaryDirectory(prefix="isl-bridge-fixture-") as tmp:
        manifest = args.manifest or Path(tmp) / "manifest.json"
        if not args.manifest:
            # Synthetic neutral test positions, never offered as correct signing.
            manifest.write_text(json.dumps({"entries": [{
                "gloss": "SECOND", "license": "CC BY 4.0", "source_dataset": "synthetic_fixture",
                "keyframes": [{"t": 0, "pose": NEUTRAL_IDLE_POSE.to_dict()},
                              {"t": 1, "pose": NEUTRAL_IDLE_POSE.to_dict()}],
            }]}))
        app = create_app(lexicon_manifest=manifest, allowed_origins=[args.origin])
        from starlette.responses import JSONResponse

        @app.middleware("http")
        async def exact_fixture_origin(request, call_next):
            paths = {"/api/stream-session": "session", "/api/stream-chunk": "chunk", "/api/stream-plan": "plan"}
            actual_origin = request.headers.get("origin")
            if args.audit_marker and request.url.path in paths:
                origin_status = "exact" if actual_origin == args.origin else "missing" if actual_origin is None else "opaque" if actual_origin == "null" else "different"
                method = request.method if request.method in {"POST", "OPTIONS", "GET"} else "other"
                with args.audit_marker.open("a") as marker:
                    marker.write(f"{paths[request.url.path]}:{method}:{origin_status}\n")
            if actual_origin != args.origin:
                return JSONResponse({"detail": "fixture origin rejected"}, status_code=403)
            if args.request_marker and request.url.path in paths:
                with args.request_marker.open("a") as marker:
                    marker.write(paths[request.url.path] + "\n")  # test synchronization only; no payloads or tokens
            if request.url.path == "/api/stream-plan" and args.delay_ms:
                await asyncio.sleep(args.delay_ms / 1000)
            return await call_next(request)
        # No access logs or request payload printing.
        uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False, log_level="warning")

if __name__ == "__main__":
    main()
