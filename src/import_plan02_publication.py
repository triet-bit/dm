"""Import an approved single Plan02 publication without modifying upstream files."""
import argparse
from pathlib import Path

from instacart_mining.evaluation.plan02_bridge import import_publication


def main() -> None:
    """Bind full train/validation publication and raw feature tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('publication', 'raw-train', 'raw-validation', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    print(import_publication(args.publication, args.raw_train, args.raw_validation, args.output))


if __name__ == '__main__':
    main()
