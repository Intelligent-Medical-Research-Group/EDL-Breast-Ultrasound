#!/usr/bin/env python3
"""Offline aspect-ratio-preserving 224x224 resizing with black padding."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps


def resize_with_black_pad(source_path: Path, output_path: Path, target_size: int = 224) -> None:
    with Image.open(source_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    src_w, src_h = image.size
    scale = min(target_size / max(src_w, src_h), 1.0)
    new_w = max(1, round(src_w * scale))
    new_h = max(1, round(src_h * scale))
    if (new_w, new_h) != (src_w, src_h):
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    left = (target_size - new_w) // 2
    top = (target_size - new_h) // 2
    canvas.paste(image, (left, top))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def make_output_name(source_path: str, image_output_dir: Path) -> Path:
    src = Path(source_path)
    digest = hashlib.sha1(source_path.encode("utf-8")).hexdigest()[:12]
    stem = src.stem.replace("@", "_")
    return image_output_dir / f"{stem}_{digest}.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resize breast ultrasound images preserving aspect ratio with black padding."
    )
    parser.add_argument("--input-table", type=Path, required=True, help="Input .xlsx (with train/valid/test sheets) or .csv")
    parser.add_argument("--image-output-dir", type=Path, required=True, help="Directory to save resized PNG images")
    parser.add_argument("--table-output", type=Path, required=True, help="Output .xlsx or .csv with updated image_path")
    parser.add_argument("--target-size", type=int, default=224)
    parser.add_argument("--sheets", nargs="+", default=["total", "train", "valid", "test"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.image_output_dir.mkdir(parents=True, exist_ok=True)
    args.table_output.parent.mkdir(parents=True, exist_ok=True)

    processed: dict[str, str] = {}

    def process_frame(df: pd.DataFrame) -> pd.DataFrame:
        path_col = "image_path" if "image_path" in df.columns else "path"
        new_paths = []
        for raw_p in df[path_col].astype(str):
            if raw_p not in processed:
                dst = make_output_name(raw_p, args.image_output_dir)
                resize_with_black_pad(Path(raw_p), dst, target_size=args.target_size)
                processed[raw_p] = str(dst)
            new_paths.append(processed[raw_p])
        out = df.copy()
        out[path_col] = new_paths
        return out

    if args.input_table.suffix.lower() in {".xlsx", ".xls"}:
        xl = pd.ExcelFile(args.input_table)
        sheets = [s for s in args.sheets if s in xl.sheet_names]
        with pd.ExcelWriter(args.table_output, engine="openpyxl") as writer:
            for sheet in sheets:
                df_out = process_frame(pd.read_excel(args.input_table, sheet_name=sheet))
                df_out.to_excel(writer, sheet_name=sheet, index=False)
    else:
        df_out = process_frame(pd.read_csv(args.input_table))
        df_out.to_csv(args.table_output, index=False)

    print(f"Resized {len(processed)} unique images -> {args.image_output_dir}")
    print(f"Updated split table -> {args.table_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
