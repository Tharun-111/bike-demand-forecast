from bikeforecast.data import load_examples
from bikeforecast.model import evaluate


def main() -> None:
    result = evaluate(load_examples())
    for label, frame in [("Train", result.train), ("Test", result.test)]:
        print(f"{label}: {frame.index.min().date()} to {frame.index.max().date()} ({len(frame)} days)")
    print("\nError in rentals per day (lower is better):")
    print(result.metrics.round(1).to_string())


if __name__ == "__main__":
    main()
