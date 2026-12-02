from unittest import mock

import pyspark  # type: ignore
import pyspark.sql.functions as F
import pytest
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import SparkSession
from sklearn.metrics import r2_score  # type: ignore

from upliftml.models.pyspark import RLearnerEstimator


def _assemble(df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
    feature_colnames = [col for col in df.columns if col.startswith("feature")]
    return VectorAssembler(inputCols=feature_colnames, outputCol="features").transform(df)


def _build_continuous_model(**kwargs) -> RLearnerEstimator:  # type: ignore
    return RLearnerEstimator(
        target_model_class=LinearRegression,
        target_model_params={},
        final_model_class=LinearRegression,
        final_model_params={},
        **kwargs,
    )


def test_train_model(spark: SparkSession, df_spark_cont: pyspark.sql.DataFrame) -> None:
    df_assembled = _assemble(df_spark_cont)

    model = _build_continuous_model()
    model.fit(df_assembled)

    df_pred = model.predict(df_assembled)
    df_pd_pred = df_pred.toPandas()

    assert df_pred.columns == df_assembled.columns + ["score"]
    assert df_pd_pred.shape[0] == df_assembled.count()
    assert r2_score(df_pd_pred["actual_cate"], df_pd_pred["score"]) > 0


def test_train_model_binary_outcome(spark: SparkSession, df_spark_binary: pyspark.sql.DataFrame) -> None:
    df_assembled = _assemble(df_spark_binary)

    model = RLearnerEstimator(
        target_model_class=LogisticRegression,
        target_model_params={"maxIter": 15},
        final_model_class=LinearRegression,
        final_model_params={},
    )
    model.fit(df_assembled)

    df_pd_pred = model.predict(df_assembled).toPandas()

    assert r2_score(df_pd_pred["actual_cate"], df_pd_pred["score"]) > 0


def test_train_model_with_propensity_model(spark: SparkSession, df_spark_cont: pyspark.sql.DataFrame) -> None:
    df_assembled = _assemble(df_spark_cont)

    model = _build_continuous_model(
        propensity_model_class=LogisticRegression,
        propensity_model_params={"maxIter": 15},
    )
    model.fit(df_assembled)

    df_pd_pred = model.predict(df_assembled).toPandas()

    assert r2_score(df_pd_pred["actual_cate"], df_pd_pred["score"]) > 0


def test_train_model_val_set(spark: SparkSession, df_spark_cont: pyspark.sql.DataFrame) -> None:
    df_assembled = _assemble(df_spark_cont)
    df_train, df_val = df_assembled.randomSplit([0.8, 0.2], seed=1)

    model = _build_continuous_model()
    model.fit(df_train, df_val)

    df_pd_pred = model.predict(df_assembled).toPandas()

    assert r2_score(df_pd_pred["actual_cate"], df_pd_pred["score"]) > 0


def test_train_model_custom_folds(spark: SparkSession, df_spark_cont: pyspark.sql.DataFrame) -> None:
    df_assembled = _assemble(df_spark_cont).withColumn("custom_fold", (F.rand(seed=7) * 3).cast("int"))

    model = _build_continuous_model(fold_colname="custom_fold")
    model.fit(df_assembled)

    df_pd_pred = model.predict(df_assembled).toPandas()

    assert r2_score(df_pd_pred["actual_cate"], df_pd_pred["score"]) > 0


def test_predict_without_treatment_and_outcome_columns(
    spark: SparkSession, df_spark_cont: pyspark.sql.DataFrame
) -> None:
    df_assembled = _assemble(df_spark_cont)

    model = _build_continuous_model(n_folds=3)
    model.fit(df_assembled)

    df_inference = df_assembled.drop("treatment", "outcome")
    df_pred = model.predict(df_inference)

    assert df_pred.columns == df_inference.columns + ["score"]
    assert df_pred.count() == df_inference.count()


def test_n_folds_below_two_is_rejected() -> None:
    with pytest.raises(ValueError):
        _build_continuous_model(n_folds=1)


def test_residual_targets_and_weights(spark: SparkSession) -> None:
    rows_train = [(float(x), 2.0 * x, float(t)) for x, t in zip(range(8), [1, 0, 0, 0, 1, 0, 0, 0])]
    rows_val = [(float(x), 2.0 * x + 1.0, float(t)) for x, t in zip(range(4), [1, 0, 1, 0])]
    df_train = spark.createDataFrame(rows_train, ["x", "outcome", "treatment"])
    df_val = spark.createDataFrame(rows_val, ["x", "outcome", "treatment"])
    df_train = VectorAssembler(inputCols=["x"], outputCol="features").transform(df_train)
    df_val = VectorAssembler(inputCols=["x"], outputCol="features").transform(df_val)

    model = _build_continuous_model()
    df_train = df_train.withColumn("rlearner_treatment_indicator", F.col("treatment"))
    df_val = df_val.withColumn("rlearner_treatment_indicator", F.col("treatment"))

    df_residuals = model._get_residual_targets(df_train, df_val).toPandas()

    propensity = 0.25
    treatment = [1.0, 0.0, 1.0, 0.0]
    expected_targets = [1.0 / (t - propensity) for t in treatment]
    expected_weights = [(t - propensity) ** 2 for t in treatment]

    assert df_residuals["residual_target"].tolist() == pytest.approx(expected_targets, abs=1e-6)
    assert df_residuals["weight"].tolist() == pytest.approx(expected_weights, abs=1e-6)


def test_cross_fitting_folds_are_disjoint_and_cover_all_rows(
    spark: SparkSession, df_spark_cont: pyspark.sql.DataFrame
) -> None:
    df_assembled = _assemble(df_spark_cont).withColumn("row_id", F.monotonically_increasing_id())
    df_train, df_val = df_assembled.randomSplit([0.8, 0.2], seed=1)

    model = _build_continuous_model(n_folds=3)
    calls = []
    original = model._get_residual_targets

    def record(train: pyspark.sql.DataFrame, val: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        calls.append(({r[0] for r in train.select("row_id").collect()}, {r[0] for r in val.select("row_id").collect()}))
        return original(train, val)

    with mock.patch.object(model, "_get_residual_targets", side_effect=record):
        model.fit(df_train, df_val)

    all_ids = {r[0] for r in df_assembled.select("row_id").collect()}

    assert len(calls) == 4
    assert all(not train_ids & val_ids for train_ids, val_ids in calls)
    assert set().union(*(val_ids for _, val_ids in calls)) == all_ids
    assert sum(len(val_ids) for _, val_ids in calls) == len(all_ids)
