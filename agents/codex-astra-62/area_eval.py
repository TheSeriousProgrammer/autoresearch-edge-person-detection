"""Read out development metrics grouped by ground-truth foreground size."""
import argparse
import json
from pathlib import Path

from research import SPLIT, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    dev = json.loads(SPLIT.read_text())['dev']
    result = evaluate(str(args.model), dev, area_bins=True)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
