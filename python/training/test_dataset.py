from dataset import load_snapshots_from_json
from split import time_split


def main() -> None:
    snapshots = load_snapshots_from_json("../data/raw/mock_snapshots.json")
    train, val, test = time_split(snapshots)

    print(f"Loaded snapshots: {len(snapshots)}")
    print(f"Train: {len(train)}")
    print(f"Validation: {len(val)}")
    print(f"Test: {len(test)}")

    if snapshots:
        first = snapshots[0]
        print("First snapshot timestamp:", first.timestamp)
        print("First snapshot markets:", [m.marketId for m in first.markets])


if __name__ == "__main__":
    main()