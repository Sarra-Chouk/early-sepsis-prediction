"""Create a metadata-only run from an existing frozen split; never load raw data."""
import argparse
from src.data.split_data import load_split
from src.utils.artifacts import create_run
from src.utils.config import load_config
from src.utils.seed import seed_everything


def main():
    """Parse CLI settings and initialize metadata from a reviewed patient manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--split", required=True, help="Previously reviewed patient split JSON")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--preprocessing-version", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(config["seed"], config["deterministic"])
    run = create_run(args.output, config, load_split(args.split), args.preprocessing_version)
    print(run["path"])


if __name__ == "__main__":
    main()
