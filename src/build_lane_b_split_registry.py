"""Build a reusable, frozen spatial-fold registry for a Lane B feature set."""

from __future__ import annotations

import argparse

from lane_b_split_registry import build_registry_from_files, write_registry


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--reference-features", required=True)
    result.add_argument("--parcels", required=True)
    result.add_argument("--id-column", default="parcel_id")
    result.add_argument("--label-column", default="class_id")
    result.add_argument("--group-crs", default="EPSG:2154")
    result.add_argument("--block-size-metres", type=float, required=True)
    result.add_argument("--seeds", nargs="+", type=int, required=True)
    result.add_argument("--folds", type=int, default=5)
    result.add_argument("--minimum-class-count", type=int, default=10)
    result.add_argument("--output", required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    registry = build_registry_from_files(
        args.reference_features,
        args.parcels,
        id_column=args.id_column,
        label_column=args.label_column,
        group_crs=args.group_crs,
        block_size_metres=args.block_size_metres,
        seeds=args.seeds,
        fold_count=args.folds,
        minimum_class_count=args.minimum_class_count,
    )
    output = write_registry(registry, args.output)
    print(
        f"frozen {registry['evaluated_parcel_count']} parcels, "
        f"{registry['spatial_group_count']} groups -> {output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
