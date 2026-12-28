"""Command-line interface for isl_caption (`isl-caption`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .lexicon import Lexicon
from .pose_io import build_plan
from .translate import list_languages


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="isl-caption",
        description="Multilingual Indian Sign Language (ISL) caption planning CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan_cmd = sub.add_parser("plan", help="Generate a CaptionPlan v1.0.0 JSON file from text/.srt/.vtt.")
    plan_cmd.add_argument("--input", required=True, help="Input file path (.txt/.srt/.vtt) or '-' for stdin.")
    plan_cmd.add_argument("--out", required=True, help="Output JSON path or '-' for stdout.")
    plan_cmd.add_argument("--lang", default="auto", help="Source Flores-200 tag, alias, or 'auto'.")
    plan_cmd.add_argument("--format", dest="fmt", default="auto", choices=["auto", "srt", "vtt", "text"])
    plan_cmd.add_argument("--fps", type=int, default=30, help="Frame rate for sampled pose timeline (default: 30).")
    plan_cmd.add_argument("--wpm", type=int, default=130, help="Words per minute for plain-text segmentation.")
    plan_cmd.add_argument("--lexicon", dest="lexicon_manifest", default=None, help="Optional lexicon manifest.json path.")
    plan_cmd.add_argument("--allow-non-commercial", action="store_true", help="Allow NC-licensed manifest entries.")
    plan_cmd.add_argument("--no-neural", action="store_true", help="Skip optional IndicLID/IndicTrans2 neural backends.")
    plan_cmd.add_argument("--compact", action="store_true", help="Write compact minified JSON.")

    serve_cmd = sub.add_parser("serve", help="Run the optional FastAPI HTTP server.")
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument(
        "--allow-isolated-network-bind", action="store_true",
        help="Explicitly permit a non-loopback listener only inside an isolated trusted network "
             "(e.g. the local Docker Compose network). This does not authenticate callers.",
    )
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.add_argument("--lexicon", dest="lexicon_manifest", default=None)
    serve_cmd.add_argument("--allow-non-commercial", action="store_true")

    langs_cmd = sub.add_parser("languages", help="List all 22 scheduled Indian languages + English.")
    langs_cmd.add_argument("--json", action="store_true", help="Output as JSON.")

    lex_cmd = sub.add_parser("lexicon", help="Inspect available local + procedural baseline lexicon entries.")
    lex_cmd.add_argument("--manifest", default=None, help="Optional lexicon manifest.json path.")
    lex_cmd.add_argument("--allow-non-commercial", action="store_true")
    lex_cmd.add_argument("--json", action="store_true", help="Output as JSON.")

    return parser


def _cmd_plan(args: argparse.Namespace) -> int:
    if args.input == "-":
        text = sys.stdin.read()
    else:
        in_path = Path(args.input)
        text = in_path.read_text(encoding="utf-8")

    plan = build_plan(
        text,
        source_lang=args.lang,
        fmt=args.fmt,
        fps=args.fps,
        wpm=args.wpm,
        lexicon_manifest=args.lexicon_manifest,
        allow_non_commercial=args.allow_non_commercial,
        prefer_neural=not args.no_neural,
    )
    output_json = plan.to_json(indent=None if args.compact else 2)

    if args.out == "-":
        sys.stdout.write(output_json + "\n")
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_json + "\n", encoding="utf-8")
        print(
            f"Wrote {out_path} | lang={plan.source_language} backend={plan.translation_backend} "
            f"cues={len(plan.cues)} frames={len(plan.frames)} warnings={len(plan.warnings)}",
            file=sys.stderr,
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    non_loopback = args.host not in {"127.0.0.1", "::1", "localhost"}
    if non_loopback and not args.allow_isolated_network_bind:
        print(
            "Refusing a non-loopback listener. Use localhost for local development. "
            "Only an isolated trusted network may explicitly opt in with "
            "--allow-isolated-network-bind. The local prototype is not a public authenticated service.",
            file=sys.stderr,
        )
        return 2

    try:
        import uvicorn  # type: ignore[import-not-found]
        from .api import create_app
    except ImportError as exc:
        print(
            f"Server dependencies missing: {exc}. Install with: pip install -e '.[api]'",
            file=sys.stderr,
        )
        return 2

    api_app = create_app(
        lexicon_manifest=args.lexicon_manifest,
        allow_non_commercial=args.allow_non_commercial,
    )
    from .service_limits import MAX_WS_MESSAGE_BYTES
    if non_loopback:
        print("Warning: non-loopback binding was explicitly enabled for an isolated trusted network. "
              "The local prototype is not a public authenticated service.", file=sys.stderr)
    uvicorn.run(api_app, host=args.host, port=args.port, ws_max_size=MAX_WS_MESSAGE_BYTES,
                ws_max_queue=16, limit_concurrency=32, timeout_keep_alive=5)
    return 0


def _cmd_languages(args: argparse.Namespace) -> int:
    langs = list_languages(include_alternates=True)
    if args.json:
        print(json.dumps(langs, ensure_ascii=False, indent=2))
        return 0
    for item in langs:
        kind = "scheduled" if item["scheduled"] else "pivot"
        alt = "" if item["is_primary_tag"] else " [alt script]"
        print(f"{item['code']:10s}  {item['label']:26s}  {item['native_name']:14s}  ({kind}){alt}")
    return 0


def _cmd_lexicon(args: argparse.Namespace) -> int:
    lex = Lexicon(
        manifest_path=args.manifest,
        allow_non_commercial=args.allow_non_commercial,
    )
    summary = lex.summary()
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    print(
        f"Lexicon summary: {summary['local_count']} local, "
        f"{summary['procedural_baseline_count']} procedural_baseline, "
        f"{len(summary['refused_entries'])} refused"
    )
    for entry in summary["entries"]:
        print(f"  {entry['gloss']:14s}  {entry['pose_source']:22s}  {entry['license']}")
    for refused in summary["refused_entries"]:
        print(f"  REFUSED: {refused['gloss']} ({refused['license']})", file=sys.stderr)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            return _cmd_plan(args)
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "languages":
            return _cmd_languages(args)
        if args.command == "lexicon":
            return _cmd_lexicon(args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ValueError, FileNotFoundError, PermissionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
