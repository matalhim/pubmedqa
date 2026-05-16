import argparse

from pubmedqa_rag.config import DataConfig
from pubmedqa_rag.prep import prepare, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PubMedQA and write processed splits.")
    parser.add_argument("--artificial-sample-size", type=int, default=30_000)
    parser.add_argument("--dev-test-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = DataConfig(seed=args.seed)
    artifacts = prepare(
        cfg=cfg,
        artificial_sample_size=args.artificial_sample_size,
        dev_test_ratio=args.dev_test_ratio,
    )
    print(summary(artifacts))


if __name__ == "__main__":
    main()
