import pandas as pd

from anonymizer.varclass.pipeline import classify_from_dataframe
from anonymizer.varclass.schemas import ClassificationConfig


def test_pipeline_smoke():
    df = pd.DataFrame(
        {
            "participant_id": [1, 2, 3, 4],
            "age": [30, 31, 30, 35],
            "diagnosis": ["a", "b", "a", "c"],
        }
    )
    cfg = ClassificationConfig(mode="single_label", semantic_enabled=False)
    out_df, meta = classify_from_dataframe(
        df=df,
        dataset_id="smoke",
        config=cfg,
        enable_logging=False,
    )
    assert len(out_df) == 3
    assert {"variable_name", "predicted_class", "confidence", "needs_human_review"}.issubset(out_df.columns)
    assert meta["n_variables"] == 3

