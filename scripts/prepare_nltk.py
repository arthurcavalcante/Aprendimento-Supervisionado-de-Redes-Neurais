"""Baixa explicitamente os dois recursos NLTK usados no notebook de textos."""

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "data/nltk",
    )
    args = parser.parse_args()
    import nltk

    args.data_dir.mkdir(parents=True, exist_ok=True)
    try:
        for resource in ("stopwords", "rslp"):
            success = nltk.download(resource, download_dir=str(args.data_dir), quiet=True, raise_on_error=True)
            if not success:
                raise RuntimeError(f"Não foi possível preparar {resource}.")
            print(f"Recurso pronto: {resource}")
    except Exception as error:
        print(f"Falha ao preparar recursos NLTK: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
