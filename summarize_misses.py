"""Confirmed miss categories and their agreement with the automatic proposal.

uv run --frozen python summarize_misses.py

Reads results/miss_review/cases.csv (from sort_misses.py) and the review CSV
(from review_misses.py). Writes docs/miss_review_confirmed.csv and
docs/miss_review_agreement.csv once every case has a category.
"""

import argparse
from pathlib import Path

import pandas as pd

from misses import ReviewLog, agreement, load_queue
from review_misses import OUT
from sort_misses import CASES

CONFIRMED = Path("docs/miss_review_confirmed.csv")
AGREEMENT = Path("docs/miss_review_agreement.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=OUT, help="review CSV")
    parser.add_argument(
        "--partial", action="store_true", help="print counts before the review is done"
    )
    args = parser.parse_args()
    cases = pd.read_csv(CASES)
    log = ReviewLog(args.review, load_queue(CASES))
    done, total = log.done(), len(cases)
    print(f"{done} of {total} cases reviewed.")
    if done < total and not args.partial:
        parser.error("Finish the review first, or pass --partial to only print.")
    confirmed, confusion = agreement(cases, log)
    same = sum(confusion.iloc[i, i] for i in range(len(confusion)))
    print("\nConfirmed categories:")
    print(confirmed.to_string(index=False))
    print("\nProposed (rows) vs confirmed (columns):")
    print(confusion.to_string())
    print(f"\nAgreement: {same} of {done} cases ({same / done:.0%})" if done else "")
    if done == total:
        confirmed.to_csv(CONFIRMED, index=False)
        confusion.to_csv(AGREEMENT, index_label="proposed")
        print(f"Wrote {CONFIRMED} and {AGREEMENT}")


if __name__ == "__main__":
    main()
