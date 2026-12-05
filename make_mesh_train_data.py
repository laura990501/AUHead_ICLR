import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Point a landmark training manifest to pre-rendered mesh frames."
    )
    parser.add_argument("input_manifest", type=Path, help="Landmark JSONL manifest")
    parser.add_argument("output_manifest", type=Path, help="Mesh JSONL manifest to write")
    args = parser.parse_args()
    if args.input_manifest.resolve() == args.output_manifest.resolve():
        parser.error("Use separate input and output manifests.")

    rows = []
    with args.input_manifest.open(encoding="utf-8") as infile:
        for line_number, line in enumerate(infile, start=1):
            row = json.loads(line)
            frame_directory = row.get("lmk")
            if not isinstance(frame_directory, str) or "lmk" not in Path(frame_directory).parts:
                parser.error(f"{args.input_manifest}:{line_number} needs an 'lmk' path under an lmk directory.")
            mesh_parts = ("mesh" if part == "lmk" else part for part in Path(frame_directory).parts)
            row["lmk"] = str(Path(*mesh_parts))
            rows.append(row)

    with args.output_manifest.open("w", encoding="utf-8") as outfile:
        for row in rows:
            outfile.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} records to {args.output_manifest}")


if __name__ == "__main__":
    main()
