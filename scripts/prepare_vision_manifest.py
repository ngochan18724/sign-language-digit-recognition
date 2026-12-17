from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any


def _decode_data_url(data_url: str) -> tuple[bytes, str]:
    if not data_url.startswith("data:") or ";base64," not in data_url:
        msg = "Invalid image data URL format."
        raise ValueError(msg)
    header, b64_payload = data_url.split(";base64,", 1)
    mime = header[5:].lower()
    ext = ".png" if "png" in mime else ".jpg"
    raw_bytes = base64.b64decode(b64_payload, validate=False)
    return raw_bytes, ext


def prepare_vision_manifest(
    input_json: Path,
    images_dir: Path,
    manifest_out: Path,
    relative_to: Path | None = None,
) -> dict[str, Any]:
    """Extract embedded images from web JSON and write a vision training manifest."""
    if not input_json.exists():
        msg = f"Input JSON not found: {input_json}"
        raise FileNotFoundError(msg)

    with input_json.open("r", encoding="utf-8") as f:
        parsed: Any = json.load(f)

    items = parsed if isinstance(parsed, list) else parsed.get("samples", []) if isinstance(parsed, dict) else []
    if not isinstance(items, list):
        msg = "Input JSON must be a list of samples or contain a 'samples' list."
        raise ValueError(msg)

    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    skipped_no_image = 0

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip()
        landmarks = item.get("landmarks")
        data_url = item.get("image_data_url")

        if not label or not isinstance(landmarks, list) or len(landmarks) != 63:
            continue
        if not isinstance(data_url, str) or not data_url:
            skipped_no_image += 1
            continue

        img_bytes, ext = _decode_data_url(data_url)
        img_file = images_dir / f"sample_{idx:05d}{ext}"
        img_file.write_bytes(img_bytes)

        if relative_to is not None:
            try:
                stored_path = img_file.resolve().relative_to(relative_to.resolve()).as_posix()
            except ValueError:
                stored_path = img_file.as_posix()
        else:
            stored_path = img_file.as_posix()

        records.append(
            {
                "image_path": stored_path,
                "landmarks": [float(x) for x in landmarks],
                "label": label,
            }
        )

    with manifest_out.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    return {
        "total_manifest_records": len(records),
        "skipped_without_image": skipped_no_image,
        "manifest_path": str(manifest_out),
        "images_dir": str(images_dir),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode base64 images from collector JSON and build a vision manifest."
    )
    parser.add_argument("--input-json", type=Path, required=True, help="JSON exported from web.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/vision/images"),
        help="Directory to save decoded image files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/vision/manifest.json"),
        help="Output manifest JSON path.",
    )
    parser.add_argument(
        "--relative-to",
        type=Path,
        default=Path("."),
        help="Base path for relative image_path entries in manifest.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    summary = prepare_vision_manifest(
        input_json=args.input_json,
        images_dir=args.images_dir,
        manifest_out=args.out,
        relative_to=args.relative_to,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
