"""Check one posting from the command line.

python -m fakejob posting.txt
python -m fakejob < posting.txt
"""

import argparse
import json
import sys

from .model import analyse

VERDICTS = {
    "high": "Strong warning signs",
    "caution": "Some warning signs",
    "low": "No strong warning signs found (this is not proof that it is genuine)",
    "unknown": "Not enough text to judge",
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="fakejob", description="Check a job posting for scam signs.")
    parser.add_argument("file", nargs="?", type=argparse.FileType(encoding="utf-8"), default=sys.stdin)
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()
    text = args.file.read().strip()
    if not text:
        parser.error("the posting is empty")
    result = analyse(text)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    print(VERDICTS[result["verdict"]])
    for flag in result["flags"]:
        print(f'- {flag["label"]}: "{flag["evidence"]}"\n  {flag["advice"]}')
    print(f"Model result: {result['model']['band'].replace('_', ' ')}")


if __name__ == "__main__":
    main()
