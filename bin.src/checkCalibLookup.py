#!/usr/bin/env python
"""Report which collection provides each calibration for a set of exposures

For each (visit, camera) selected by the data query, look up each calibration
(by default, those that ``reduceExposure`` requires)
as the pipeline would (searching the input collections in order), and report
the collection and RUN that provide it. Use before reducing, to make sure that
no camera quietly falls back to a calibration from a later collection.

Exits with status 1 if any calibration is missing or ambiguous, or (with
``--expect``) comes from an unexpected collection, or (with ``--same-run``) the
calibrations of a (visit, camera) come from different RUNs.
"""

import csv
import sys
from argparse import ArgumentParser
from collections import Counter, defaultdict

from pfs.drp.stella.calibLookup import CalibLookup, checkCalibLookup

# Calibrations written together by a psfMatchCalibs job
PSFMATCH_CALIBS = ["detectorMap_calib", "fiberProfiles", "imagePsf"]


def timespanString(lookup: CalibLookup) -> str:
    """Format the validity range of a calibration"""
    if lookup.timespan is None:
        return ""
    begin = lookup.timespan.begin.isot if lookup.timespan.begin is not None else "-inf"
    end = lookup.timespan.end.isot if lookup.timespan.end is not None else "+inf"
    return f"{begin}/{end}"


def main():
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("repo", help="URI of the butler repository")
    parser.add_argument(
        "-i", "--input", required=True, help="Input collections, comma-separated, as for pipetask"
    )
    parser.add_argument("-d", "--where", required=True, help="Data query selecting the exposures")
    parser.add_argument(
        "--datasetTypes",
        nargs="+",
        help="Calibration dataset types to look up (default: those that reduceExposure requires)",
    )
    parser.add_argument("--raw", default="PFS/raw/sps", help="Collections with the raw data, comma-separated")
    parser.add_argument("--instrument", default="PFS", help="Instrument name")
    parser.add_argument(
        "--expect",
        nargs="+",
        help="Collections that should provide the calibrations; any other is reported as a fallback",
    )
    parser.add_argument(
        "--same-run",
        nargs="*",
        metavar="DATASETTYPE",
        help="Require these calibrations of a (visit, camera) to come from the same RUN "
        f"(default, if no types are given: {' '.join(PSFMATCH_CALIBS)}, from the same psfMatchCalibs job)",
    )
    parser.add_argument("--csv", help="Write the lookup for every (visit, camera) to this CSV file")
    args = parser.parse_args()

    results = checkCalibLookup(
        args.repo,
        args.input.split(","),
        args.where,
        datasetTypes=args.datasetTypes,
        rawCollections=args.raw.split(","),
        instrument=args.instrument,
    )
    if not results:
        print("No exposures selected")
        return 1

    datasetTypes = list(dict.fromkeys(rr.datasetType for rr in results))
    numExposures = len({(rr.visit, rr.camera) for rr in results})
    print(f"{numExposures} (visit, camera) combinations")

    # Summary: which collection and RUN provides each dataset type
    for datasetType in datasetTypes:
        print(f"\n{datasetType}:")
        counts = Counter(
            (rr.status, rr.collection, rr.run) for rr in results if rr.datasetType == datasetType
        )
        for (status, collection, run), count in sorted(counts.items(), key=lambda item: -item[1]):
            if status == "found":
                print(f"  {count:6d}  {collection}  (RUN {run})")
            else:
                where = f" in {collection}" if collection else ""
                print(f"  {count:6d}  {status.upper()}{where}")

    # Problems
    problems: list[str] = []
    for rr in results:
        if rr.status != "found":
            where = f" in {rr.collection}" if rr.collection else ""
            problems.append(f"{rr.visit} {rr.camera} {rr.datasetType}: {rr.status}{where}")
        elif args.expect and rr.collection not in args.expect:
            problems.append(f"{rr.visit} {rr.camera} {rr.datasetType}: fallback to {rr.collection}")
    if args.same_run is not None:
        sameRunTypes = set(args.same_run or PSFMATCH_CALIBS)
        runs = defaultdict(set)
        for rr in results:
            if rr.status == "found" and rr.datasetType in sameRunTypes:
                runs[(rr.visit, rr.camera)].add(rr.run)
        for (visit, camera), runSet in sorted(runs.items()):
            if len(runSet) > 1:
                problems.append(f"{visit} {camera}: calibrations from different RUNs: {sorted(runSet)}")

    if args.csv:
        with open(args.csv, "w", newline="") as fd:
            writer = csv.writer(fd)
            writer.writerow(["visit", "camera", "datasetType", "status", "collection", "run", "validity"])
            for rr in results:
                writer.writerow(
                    [
                        rr.visit,
                        rr.camera,
                        rr.datasetType,
                        rr.status,
                        rr.collection or "",
                        rr.run or "",
                        timespanString(rr),
                    ]
                )

    if problems:
        print(f"\n{len(problems)} problems:")
        for line in problems:
            print(f"  {line}")
        return 1
    print("\nNo problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
