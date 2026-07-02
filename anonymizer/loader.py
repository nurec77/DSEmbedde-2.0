import logging
import pandas as pd


def load_dataset(input_path: str, sep: str = ",", encoding: str | None = None) -> pd.DataFrame:
    """Load a CSV dataset with basic logging and simple encoding fallbacks."""
    logging.info("Loading dataset from %s", input_path)

    encodings_to_try = [encoding] if encoding else ["utf-8-sig", "utf-16", "latin1"]
    errors: list[str] = []

    for enc in encodings_to_try:
        try:
            df = pd.read_csv(input_path, sep=sep, encoding=enc)
            logging.info("Loaded %d rows and %d columns using encoding %s", len(df), len(df.columns), enc or "default")
            logging.debug("Columns detected: %s", list(df.columns))
            return df
        except UnicodeDecodeError as exc:
            errors.append(f"{enc or 'default'}: {exc}")
            logging.debug("Decode failed with encoding %s: %s", enc or "default", exc)
            continue

    tried = ", ".join(encodings_to_try)
    raise ValueError(
        f"Failed to decode the file with tried encodings: {tried}. "
        "Re-run with --encoding <name> (e.g., latin1, utf-16, cp1252)."
    )
