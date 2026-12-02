import pyspark  # type: ignore
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession

from upliftml.models.pyspark import CVTEstimator


def _assemble(df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
    feature_colnames = [col for col in df.columns if col.startswith("feature")]
    return VectorAssembler(inputCols=feature_colnames, outputCol="features").transform(df)


def test_predict_without_treatment_and_outcome_columns(
    spark: SparkSession, df_spark_binary: pyspark.sql.DataFrame
) -> None:
    df_assembled = _assemble(df_spark_binary)

    model = CVTEstimator(base_model_class=LogisticRegression, base_model_params={"maxIter": 15})
    model.fit(df_assembled)

    df_inference = df_assembled.drop("treatment", "outcome")
    df_pred = model.predict(df_inference)

    assert df_pred.columns == df_inference.columns + ["score"]
    assert df_pred.count() == df_inference.count()

    scores = df_pred.toPandas()["score"]
    assert scores.min() >= -1
    assert scores.max() <= 1


def test_predict_matches_when_treatment_and_outcome_columns_present(
    spark: SparkSession, df_spark_binary: pyspark.sql.DataFrame
) -> None:
    df_assembled = _assemble(df_spark_binary)

    model = CVTEstimator(base_model_class=LogisticRegression, base_model_params={"maxIter": 15})
    model.fit(df_assembled)

    scores_full = model.predict(df_assembled).toPandas()["score"]
    scores_inference = model.predict(df_assembled.drop("treatment", "outcome")).toPandas()["score"]

    assert scores_full.equals(scores_inference)
