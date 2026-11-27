"""Run the ONNX ALPR pipeline and keep accepting image/video requests."""

from __future__ import annotations

import argparse
import contextlib
import sys
import traceback
from datetime import datetime
from pathlib import Path

from src.alpr_pipeline import ALPRPipeline, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from src.image.customer_output import (
    build_customer_payload,
    write_customer_json,
)
from src.image.renderer import write_customer_annotated_image
from src.paths import application_directory
from src.video.customer_output import build_video_customer_payload, write_video_customer_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", nargs="?", type=Path, required=True,
        help="Start the JSON-lines engine; optionally process this image/video first",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON filename; CLI groups it under output/<filename-stem>/",
    )
    render_group = parser.add_mutually_exclusive_group()
    render_group.add_argument(
        "--render", "--save-annotated", dest="render", action="store_true",
        help="Write annotated media; video rendering is disabled by default",
    )
    render_group.add_argument(
        "--no-render", dest="render", action="store_false",
        help="Do not render an annotated video",
    )
    parser.set_defaults(render=False)
    parser.add_argument("--save-topk-crops", action="store_true", help="Write retained plate crops")
    parser.add_argument("--debug", action="store_true", help="Print diagnostics and add per-candidate evidence")
    parser.add_argument(
        "--release",
        action="store_true",
        help="Customer/EXE output: write compact JSON beside the app; use --render for annotated video",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


def _application_directory() -> Path:
    """Return the directory containing the executable, or the source app."""

    return application_directory()


def _release_paths(source: Path) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_directory = _application_directory() / f"{source.stem}_{timestamp}"
    return output_directory, output_directory / f"{source.stem}.json"


def _development_output_path(output: Path | None) -> Path | None:
    """Keep one CLI input's JSON and media artifacts in one named bundle."""

    if output is None or output.suffix.lower() != ".json":
        return output
    return output.parent / output.stem / output.name


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = args.input
    if source is None:
        if args.output is not None or args.render or args.save_topk_crops or args.release:
            print("ALPR error: output options require a path after --input", file=sys.stderr)
            return 2
        from src.engine import run_input_stream
        return run_input_stream(device=args.device, debug=args.debug)
    output = args.output
    release_mode = bool(args.release or getattr(sys, "frozen", False))
    try:
        if not source.is_file():
            raise FileNotFoundError(f"Input file does not exist: {source}")
        suffix = source.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported input type: {suffix or '<none>'}")
        if release_mode and output is not None:
            raise ValueError("--release chooses its output folder automatically; omit --output")
        if release_mode and args.save_topk_crops:
            raise ValueError("--save-topk-crops is a development-only option and cannot be used with --release")

        with contextlib.redirect_stdout(sys.stderr):
            pipeline = ALPRPipeline(device=args.device, debug=args.debug)
        release_directory = None
        if release_mode:
            release_directory, output = _release_paths(source)
            release_directory.mkdir(parents=True, exist_ok=True)
        else:
            output = _development_output_path(output)
        kwargs = {
            "output": output,
            "save_annotated": args.render and not (release_mode and suffix in IMAGE_EXTENSIONS),
            "save_topk_crops": args.save_topk_crops and not release_mode,
            "debug": args.debug if suffix in IMAGE_EXTENSIONS else args.debug and not release_mode,
        }
        if release_mode:
            kwargs["write_json"] = False
        with contextlib.redirect_stdout(sys.stderr):
            if suffix in IMAGE_EXTENSIONS:
                result = pipeline.process_image(source, **kwargs)
            else:
                result = pipeline.process_video(source, **kwargs)
        if release_mode:
            assert release_directory is not None
            if suffix in IMAGE_EXTENSIONS:
                annotated_path = release_directory / f"{source.stem}_annotated.jpg"
                write_customer_annotated_image(
                    source,
                    annotated_path,
                    result,
                    min_confidence=pipeline.config.low_confidence_threshold,
                )
                result["annotated_path"] = str(annotated_path)
            if suffix in IMAGE_EXTENSIONS:
                write_customer_json(
                    output,
                    build_customer_payload(
                        result,
                        min_confidence=pipeline.config.low_confidence_threshold,
                    ),
                )
            else:
                write_video_customer_json(
                    output,
                    build_video_customer_payload(
                        result,
                        min_confidence=pipeline.config.low_confidence_threshold,
                    ),
                )
            result["output_path"] = str(output)
        summary = result["summary"]
        print(f"Processed {result['input']['type']}: {source}", file=sys.stderr)
        print(
            f"Vehicles={summary['vehicles']}, with_plate={summary['vehicles_with_plate']}, "
            f"with_ocr={summary['vehicles_with_ocr']}, status_ok={summary['successful_results']}",
            file=sys.stderr,
        )
        print(f"JSON: {result['output_path']}", file=sys.stderr)
        if "annotated_path" in result:
            print(f"Annotated: {result['annotated_path']}", file=sys.stderr)
        # Keep the loaded model sessions for requests sent after this input.
        # Closing stdin still ends a command-line run after its first file.
        from src.engine import run_input_stream
        return run_input_stream(device=args.device, pipeline=pipeline)
    except Exception as exc:  # ONNX/OpenCV errors should still be user readable
        if args.debug:
            traceback.print_exc()
        else:
            print(f"ALPR error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
