from typing import Any, Dict, List, Optional, Union

import pyspark
import pyspark.sql.functions as F
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql.functions import udf
from pyspark.sql.types import DoubleType, FloatType

_FOLD_COLNAME = "rlearner_fold"
_TREATMENT_INDICATOR_COLNAME = "rlearner_treatment_indicator"


def _add_score_column(df: pyspark.sql.DataFrame, colname: str) -> pyspark.sql.DataFrame:
    """Adds a column with the predicted probability of the positive class for classifiers or the predicted value for regressors.

    Args:
        df (pyspark.sql.DataFrame): a dataframe with the output columns of a fitted pyspark.ml model
        colname (str): the name of the column to add

    Returns:
        df (pyspark.sql.DataFrame): the dataframe with the additional column
    """

    if "probability" in df.columns:
        return df.withColumn(colname, udf(lambda value: value[1].item(), DoubleType())("probability"))
    return df.withColumn(colname, F.col("prediction").cast("double"))


class SLearnerEstimator:
    """Estimates treatment effect by training a single model for E[Y | T, X], applying the model with T=1 and T=0 and using the difference in these estimates as the estimated treatment effect.

    The name S-learner originates from Künzel et al. (2019) (https://arxiv.org/pdf/1706.03461.pdf).
    """

    def __init__(
        self,
        base_model_class: Any,
        base_model_params: Dict,
        predictors_colname: str = "features",
        treatment_colname: str = "treatment",
        target_colname: str = "outcome",
        treatment_value: int = 1,
        control_value: int = 0,
        output_colname: str = "score",
    ):

        """Initializes the S-learner.

        Args:
            base_model_class (pyspark.ml): the MLlib model class to instantiate the S-learner with
            base_model_params (dict): parameters and their values for the model
            predictors_colname (str, optional): the column names that contain the predictor variables
            treatment_colname (str, optional): the column name that contains the treatment indicators
            target_colname (str, optional): the column name that contains the target
            treatment_value (str or int, optional): the value in column <treatment_colname> that refers to the treatment group
            control_value (str or int, optional): the value in column <treatment_colname> that refers to the control group
            output_colname (str, optional): the column name for the estimator output
        """

        base_model_params["featuresCol"] = "features_train"
        base_model_params["labelCol"] = target_colname

        self.predictors_colname = predictors_colname
        self.model = base_model_class(**base_model_params)
        self.treatment_colname = treatment_colname
        self.target_colname = target_colname
        self.control_value = control_value
        self.treatment_value = treatment_value
        self.output_colname = output_colname

    def fit(self, df_train: pyspark.sql.DataFrame, df_val: Optional[Any] = None) -> None:
        """Trains the S-learner.

        Args:
            df_train (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
            df_val (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
        """
        add_treatment_udf = udf(lambda v, e: Vectors.dense(list(v) + [e]), VectorUDT())

        df_train = df_train.withColumn(
            "features_train", add_treatment_udf(self.predictors_colname, self.treatment_colname)
        )
        self.model = self.model.fit(df_train)

    def predict(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the S-learner and returns treatment effect predictions.

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing predictors containing treatment effect predictions
        """

        df = df.withColumn("original_treatment", F.col(self.treatment_colname))
        df_cols = df.columns
        df = df.withColumn(self.treatment_colname, F.lit(self.control_value))
        add_treatment_udf = udf(lambda v, e: Vectors.dense(list(v) + [e]), VectorUDT())
        df = df.withColumn("features_train", add_treatment_udf(self.predictors_colname, self.treatment_colname))
        df = self.model.transform(df)
        if "probability" not in df.columns:
            split_udf = udf(lambda value: value, FloatType())
            pred_col = "prediction"
        else:
            split_udf = udf(lambda value: value[1].item(), FloatType())
            pred_col = "probability"

        df = df.withColumn("pred_control", split_udf(pred_col)).select([*df_cols, "pred_control"])
        df = df.withColumn(self.treatment_colname, F.lit(self.treatment_value))
        df = df.withColumn("features_train", add_treatment_udf(self.predictors_colname, self.treatment_colname))
        df = (
            self.model.transform(df)
            .withColumn("pred_treatment", split_udf(pred_col))
            .select([*df_cols, "pred_control", "pred_treatment"])
        )

        df = df.withColumn(self.output_colname, F.col("pred_treatment") - F.col("pred_control"))
        df = df.withColumn(self.treatment_colname, F.col("original_treatment"))

        df = df.select([*df_cols, self.output_colname]).drop("original_treatment")

        return df


class TLearnerEstimator:
    """Estimates treatment effect as the difference in estimates from two separate models: E[Y | T=1, X] - E[Y | T=0, X].

    The two-model approach is widely used for treatment effect estimation. The name T-learner originates from Künzel et al. (2019) (https://arxiv.org/pdf/1706.03461.pdf).
    """

    def __init__(
        self,
        base_model_class: Any,
        base_model_params: Dict,
        predictors_colname: str = "features",
        treatment_colname: str = "treatment",
        target_colname: str = "outcome",
        treatment_value: int = 1,
        control_value: int = 0,
        output_colname: str = "score",
    ):

        """Initializes the T-learner.

        Args:
            base_model_class (pyspark.ml): the model class to instantiate the T-learner with
            base_model_params (dict): parameters and their values for the models
            predictors_colname (str, optional): the column names that contain the predictor variables
            treatment_colname (str, optional): the column name that contains the treatment indicators
            target_colname (str, optional): the column name that contains the target
            treatment_value (str or int, optional): the value in column <treatment_colname> that refers to the treatment group
            control_value (str or int, optional): the value in column <treatment_colname> that refers to the control group
            output_colname (str, optional): the column name for the estimator output
        """

        base_model_params["featuresCol"] = predictors_colname
        base_model_params["labelCol"] = target_colname

        self.model0 = base_model_class(**base_model_params)
        self.model1 = base_model_class(**base_model_params)
        self.treatment_colname = treatment_colname
        self.target_colname = target_colname
        self.control_value = control_value
        self.treatment_value = treatment_value
        self.output_colname = output_colname

    def fit(self, df_train: pyspark.sql.DataFrame, df_val: Optional[Any] = None) -> None:
        """Trains the T-learner.

        Args:
            df_train (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
            df_val (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
        """
        self.model1 = self.model1.fit(df_train.where(F.col(self.treatment_colname) == self.treatment_value))
        self.model0 = self.model0.fit(df_train.where(F.col(self.treatment_colname) == self.control_value))

    def predict(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the T-learner and returns treatment effect predictions.

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing treatment effect predictions
        """

        df_cols = df.columns
        df = self.model0.transform(df)
        if "probability" not in df.columns:
            split_udf = udf(lambda value: value, FloatType())
            pred_col = "prediction"
        else:
            split_udf = udf(lambda value: value[1].item(), FloatType())
            pred_col = "probability"

        df = df.withColumn("pred_control", split_udf(pred_col)).select([*df_cols, "pred_control"])
        df = (
            self.model1.transform(df)
            .withColumn("pred_treatment", split_udf(pred_col))
            .select([*df_cols, "pred_control", "pred_treatment"])
        )
        df = df.withColumn(self.output_colname, F.col("pred_treatment") - F.col("pred_control"))

        df = df.select([*df_cols, self.output_colname])

        return df


class XLearnerEstimator:
    """Estimates treatment effect in three stages:
    1. Train a T-learner to get scores Y_hat_1 and Y_hat_0.
    2. Train regression models to predict the residuals: tau1 = E[Y(1) - Y_hat_1) | X] and tau0 = E[Y_hat_0 - Y(0) | X]
    3. Estimate the treatment effect as a weighted average: tau(X) = p(X) * tau0(X) + (1 - p(X)) * tau1(X). Our implementation sets p(X) = 0.5 for all X.

    X-learner was proposed in Künzel et al. (2019) (https://arxiv.org/pdf/1706.03461.pdf).
    """

    def __init__(
        self,
        base_model_class_1: Any,
        base_model_params_1: Dict,
        base_model_class_2: Any,
        base_model_params_2: Dict,
        predictors_colname_2: str = "features",
        predictors_colname_1: str = "features",
        treatment_colname: str = "treatment",
        target_colname: str = "outcome",
        treatment_value: int = 1,
        control_value: int = 0,
        output_colname: str = "score",
    ):

        """Initializes the X-learner.

        Args:
            base_model_class_1 (pyspark.ml): the model class to instantiate the first stage learners
            base_model_params_1 (dict): parameters and their values for the first stage models
            predictors_colname_1 (list of str): the column names that contain the predictor variables for the first stage models
            base_model_class_2 (): the model class to instantiate the second stage learners
            base_model_params_2 (dict): parameters and their values for the second stage models. The models must be regressors.
            predictors_colname_2 (list of str): the column names that contain the predictor variables for the second stage models
            treatment_colname (str, optional): the column name that contains the treatment indicators
            target_colname (str, optional): the column name that contains the target
            treatment_value (str or int, optional): the value in column <treatment_colname> that refers to the treatment group
            control_value (str or int, optional): the value in column <treatment_colname> that refers to the control group
            output_colname (str, optional): the column name for the estimator output
        """

        self.first_learner = TLearnerEstimator(
            base_model_class_1,
            base_model_params_1,
            predictors_colname_1,
            treatment_colname,
            target_colname,
            treatment_value,
            control_value,
        )

        self.second_learner = TLearnerEstimator(
            base_model_class_2,
            base_model_params_2,
            predictors_colname_2,
            treatment_colname,
            "D",
            treatment_value,
            control_value,
        )

        self.treatment_colname = treatment_colname
        self.target_colname = target_colname
        self.control_value = control_value
        self.treatment_value = treatment_value
        self.output_colname = output_colname

    def fit(self, df_train: pyspark.sql.DataFrame, df_val: Optional[Any] = None) -> None:
        """Trains the X-learner.

        Args:
            df_train (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
            df_val (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
        """

        self.first_learner.fit(df_train)

        df_train = self._get_second_learner_targets(df_train)

        self.second_learner.fit(df_train)

    def predict(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the X-learner and returns treatment effect predictions.

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing treatment effect predictions
        """

        df = self._get_second_learner_targets(df)
        df_cols = df.columns
        df = self.second_learner.model0.transform(df)
        if "probability" not in df.columns:
            split_udf = udf(lambda value: value, FloatType())
            pred_col = "prediction"
        else:
            split_udf = udf(lambda value: value[1].item(), FloatType())
            pred_col = "probability"

        df = df.withColumn("pred_control", split_udf(pred_col)).select([*df_cols, "pred_control"])
        df = (
            self.second_learner.model1.transform(df)
            .withColumn("pred_treatment", split_udf(pred_col))
            .select([*df_cols, "pred_control", "pred_treatment"])
        )

        df = df.withColumn(self.output_colname, 0.5 * (F.col("pred_treatment") + F.col("pred_control")))

        df = df.select([*df_cols, self.output_colname]).drop("D")

        return df

    def _get_second_learner_targets(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the first stage models and returns the targets for the second stage model.

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing the second stage targets for the X-learner
        """

        df_cols = df.columns
        df = self.first_learner.model0.transform(df)
        if "probability" not in df.columns:
            split_udf = udf(lambda value: value, FloatType())
            pred_col = "prediction"
        else:
            split_udf = udf(lambda value: value[1].item(), FloatType())
            pred_col = "probability"

        df = df.withColumn("preds0", split_udf(pred_col)).select([*df_cols, "preds0"])
        df = (
            self.first_learner.model1.transform(df)
            .withColumn("preds1", split_udf(pred_col))
            .select([*df_cols, "preds0", "preds1"])
        )

        df = df.withColumn(
            "D",
            F.when(
                F.col(self.treatment_colname) == self.treatment_value, F.col(self.target_colname) - F.col("preds0")
            ).otherwise(F.col("preds1") - F.col(self.target_colname)),
        )

        return df.select([*df_cols, "D"])


class RLearnerEstimator:
    """Estimates treatment effect in two stages:
    1. Using cross-fitting, on the training set train a marginal target estimator to get scores Y_hat and a propensity estimator to get scores T_hat, calculate the residuals on the held-out fold.
    2. Train a final estimator on the residuals: tau = E[(Y- Y_hat) / (T - T_hat) | X] using (T - T_hat)^2 as weights.

    R-learner was proposed in Nie and Wager (2019) (https://arxiv.org/abs/1712.04912).
    """

    def __init__(
        self,
        target_model_class: Any,
        target_model_params: Dict,
        final_model_class: Any,
        final_model_params: Dict,
        predictors_colname: str = "features",
        propensity_model_class: Any = None,
        propensity_model_params: Optional[Dict] = None,
        treatment_colname: str = "treatment",
        target_colname: str = "outcome",
        treatment_value: int = 1,
        control_value: int = 0,
        fold_colname: Optional[str] = None,
        n_folds: Optional[int] = None,
        output_colname: str = "score",
    ):

        """Initializes the R-learner.

        Args:
            target_model_class (pyspark.ml): the model class to instantiate the marginal target estimator
            target_model_params (dict): parameters and their values for the marginal target estimator
            final_model_class (pyspark.ml): the model class to instantiate the final (second stage) model. The model must be a regressor that supports instance weights.
            final_model_params (dict): parameters and their values for the final (second stage) model
            predictors_colname (str, optional): the column name that contains the assembled predictor vector (used in all of the submodels)
            propensity_model_class (pyspark.ml, optional): the model class to instantiate the propensity model. If None, propensity will be estimated as the overall proportion of treated users in the training folds.
            propensity_model_params (dict, optional): parameters and their values for the propensity model. Not used if <propensity_model_class> is None.
            treatment_colname (str, optional): the column name that contains the treatment indicators
            target_colname (str, optional): the column name that contains the target
            treatment_value (str or int, optional): the value in column <treatment_colname> that refers to the treatment group
            control_value (str or int, optional): the value in column <treatment_colname> that refers to the control group
            fold_colname (str, optional): name of the column that contains the fold assignments. If neither fold_colname nor n_folds is specified, a simple cross-fitting will be performed by splitting the data into two.
            n_folds (int, optional): the number of folds to split the data into for cross-fitting purposes. If neither fold_colname nor n_folds is specified, a simple cross-fitting will be performed by splitting the data into two.
            output_colname (str, optional): the column name for the estimator output
        """

        self.target_model_class = target_model_class
        self.target_model_params = {
            **target_model_params,
            "featuresCol": predictors_colname,
            "labelCol": target_colname,
        }
        self.propensity_model_class = propensity_model_class
        self.propensity_model_params = propensity_model_params
        self.model_final = final_model_class(
            **{
                **final_model_params,
                "featuresCol": predictors_colname,
                "labelCol": "residual_target",
                "weightCol": "weight",
            }
        )

        self.predictors_colname = predictors_colname
        self.treatment_colname = treatment_colname
        self.target_colname = target_colname
        self.treatment_value = treatment_value
        self.control_value = control_value
        self.fold_colname = fold_colname
        self.n_folds = n_folds
        self.output_colname = output_colname

        if self.fold_colname is None and self.n_folds is None:
            self.n_folds = 2

        if self.fold_colname is None and self.n_folds is not None and self.n_folds < 2:
            raise ValueError("n_folds must be at least 2")

    def fit(self, df_train: pyspark.sql.DataFrame, df_val: Optional[Any] = None) -> None:
        """Trains the R-learner.

        Args:
            df_train (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
            df_val (pyspark.sql.DataFrame, optional): a dataframe containing the treatment indicators, the observed outcomes, and predictors. If provided, it is used as an additional fold for cross-fitting.
        """

        df_train = df_train.withColumn(
            _TREATMENT_INDICATOR_COLNAME,
            F.when(F.col(self.treatment_colname) == self.treatment_value, 1.0).otherwise(0.0),
        )

        fold_colname = self.fold_colname
        if fold_colname is None:
            fold_colname = _FOLD_COLNAME
            df_train = df_train.withColumn(fold_colname, F.floor(F.rand(seed=42) * self.n_folds).cast("int"))

        if df_val is not None:
            df_val = df_val.withColumn(
                _TREATMENT_INDICATOR_COLNAME,
                F.when(F.col(self.treatment_colname) == self.treatment_value, 1.0).otherwise(0.0),
            )
            val_fold = df_train.agg(F.max(fold_colname)).first()[0] + 1
            df_train = df_train.unionByName(df_val.withColumn(fold_colname, F.lit(val_fold)))

        folds = [row[0] for row in df_train.select(fold_colname).distinct().collect()]

        final_train = None
        for fold in folds:
            residuals = self._get_residual_targets(
                df_train.filter(F.col(fold_colname) != fold), df_train.filter(F.col(fold_colname) == fold)
            )
            final_train = residuals if final_train is None else final_train.unionByName(residuals)

        self.model_final = self.model_final.fit(final_train)

    def predict(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the R-learner and returns treatment effect predictions.

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing treatment effect predictions
        """

        df_cols = df.columns
        df = self.model_final.transform(df).withColumnRenamed("prediction", self.output_colname)

        return df.select([*df_cols, self.output_colname])

    def _get_residual_targets(
        self, df_train: pyspark.sql.DataFrame, df_val: pyspark.sql.DataFrame
    ) -> pyspark.sql.DataFrame:
        """Trains the first stage models on the train set, applies them to the val set, and returns the residual targets and weights.

        Args:
            df_train (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
            df_val (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing the predictors, residual targets, and weights
        """

        df_val_cols = df_val.columns

        model_y = self.target_model_class(**self.target_model_params).fit(df_train)
        df_val = _add_score_column(model_y.transform(df_val), "target_hat").select([*df_val_cols, "target_hat"])

        if self.propensity_model_class is None:
            propensity = df_train.agg(F.avg(_TREATMENT_INDICATOR_COLNAME)).first()[0]
            df_val = df_val.withColumn("treatment_hat", F.lit(propensity))
        else:
            propensity_model = PropensityEstimator(
                self.propensity_model_class,
                dict(self.propensity_model_params or {}),
                self.predictors_colname,
                _TREATMENT_INDICATOR_COLNAME,
                1,
                0,
                "treatment_hat",
            )
            propensity_model.fit(df_train)
            df_val = propensity_model.predict(df_val)

        df_val = df_val.withColumn("residual_treatment", F.col(_TREATMENT_INDICATOR_COLNAME) - F.col("treatment_hat"))
        df_val = df_val.filter(F.col("residual_treatment") != 0)

        return df_val.select(
            self.predictors_colname,
            ((F.col(self.target_colname) - F.col("target_hat")) / F.col("residual_treatment")).alias("residual_target"),
            (F.col("residual_treatment") ** 2).alias("weight"),
        )


class CVTEstimator:
    """Estimates treatment effect by transforming the target variable into a new target variable Z, such that the treatment effect tau(X) = 2 * E[Z | X] - 1.
    This transformation results in a classification problem and is, thus, slightly different from the TransformedOutcomeEstimator, which results in a regression problem.
    Can only be used with 50-50 treatment vs. control RCT data.

    The Class Variable Transformation technique was proposed in Jaskowski and Jaroszewicz (2012) (http://people.cs.pitt.edu/~milos/icml_clinicaldata_2012/Papers/Oral_Jaroszewitz_ICML_Clinical_2012.pdf).
    """

    def __init__(
        self,
        base_model_class: Any,
        base_model_params: Dict,
        predictors_colname: str = "features",
        treatment_colname: str = "treatment",
        target_colname: str = "outcome",
        output_colname: str = "score",
    ):

        """Initializes the CVTEstimator.

        Args:
            base_model_class (pyspark.ml): the model class to instantiate the CVTEstimator with
            base_model_params (dict): parameters and their values for the model
            predictors_colname (str, optional): the column names that contain the predictor variables
            treatment_colname (str, optional): the column name that contains the treatment indicators
            target_colname (str, optional): the column name that contains the target
            output_colname (str, optional): the column name for the estimator output
        """

        base_model_params["featuresCol"] = predictors_colname
        base_model_params["labelCol"] = "cvt_label"

        self.model = base_model_class(**base_model_params)
        self.predictors_colname = predictors_colname
        self.treatment_colname = treatment_colname
        self.target_colname = target_colname
        self.output_colname = output_colname

    def fit(self, df_train: pyspark.sql.DataFrame, df_val: Optional[Any] = None) -> None:
        """Trains the CVT model by transforming the target variable and fitting a classifier on the transformed targets.

        Args:
            df_train (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
            df_val (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
        """

        df_train = df_train.withColumn(
            "cvt_label", F.when(F.col(self.treatment_colname) == F.col(self.target_colname), 1).otherwise(0)
        )

        self.model = self.model.fit(df_train)

    def predict(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the CVT model and returns treatment effect predictions.

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing treatment effect predictions
        """

        df_cols = df.columns
        df = df.withColumn(
            "cvt_label", F.when(F.col(self.treatment_colname) == F.col(self.target_colname), 1).otherwise(0)
        )
        df = self.model.transform(df)
        split_udf = udf(lambda value: value[1].item(), FloatType())
        df = df.withColumn("prob", split_udf("probability"))

        df = df.withColumn(self.output_colname, 2 * F.col("prob") - 1)

        df = df.select([*df_cols, self.output_colname])

        return df


class TransformedOutcomeEstimator:
    """Estimates treatment effect by transforming the outcome, such that the expectation of the transformed outcome corresponds to the treatment effect.
    This transformation results in a regression problem and is, thus, slightly different from the CVTEstimator, which results in a classification problem.

    The Transformed Outcome technique was proposed in Athey and Imbens (2015) (https://pdfs.semanticscholar.org/86ce/004214845a1683d59b64c4363a067d342cac.pdf).
    """

    def __init__(
        self,
        base_model_class: Any,
        base_model_params: Dict,
        predictors_colname: str = "features",
        propensity_model_class: Any = None,
        propensity_model_params: Dict = None,
        treatment_colname: str = "treatment",
        target_colname: str = "outcome",
        treatment_value: int = 1,
        control_value: int = 0,
        output_colname: str = "score",
    ):

        """Initializes the TransformedOutcomeEstimator.

        Args:
            base_model_class (pyspark.ml): the model class to instantiate the TransformedOutcomeEstimator with
            base_model_params (dict): parameters and their values for the model. The model must be a regressor.
            predictors_colname (str, optional): the column names that contain the predictor variables
            propensity_model_class (, optional): the model class to instantiate the propensity model. If None, propensity will be estimated as the overall proportion of treated users in the training data.
            propensity_model_params (dict, optional): parameters and their values for the propensity model. Not used if <propensity_model_class> is None.
            treatment_colname (str, optional): the column name that contains the treatment indicators
            target_colname (str, optional): the column name that contains the target
            treatment_value (str or int, optional): the value in column <treatment_colname> that refers to the treatment group
            control_value (str or int, optional): the value in column <treatment_colname> that refers to the control group
            output_colname (str, optional): the column name for the estimator output
        """

        base_model_params["featuresCol"] = predictors_colname
        base_model_params["labelCol"] = "D"

        self.model = base_model_class(**base_model_params)
        self.propensity_estimator = PropensityEstimator(
            propensity_model_class, propensity_model_params, predictors_colname, treatment_colname, treatment_value
        )
        self.predictors_colname = predictors_colname
        self.treatment_colname = treatment_colname
        self.target_colname = target_colname
        self.control_value = control_value
        self.treatment_value = treatment_value
        self.output_colname = output_colname

    def fit(self, df_train: pyspark.sql.DataFrame, df_val: Optional[Any] = None) -> None:
        """Trains the Transformed Outcome model by first fitting a propensity model, retrieving the propensity scores for each instance,
        computing the transformed outcomes, and finally fitting a regressor on the transformed outcomes.

        Args:
            df_train (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
            df_val (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
        """

        self.propensity_estimator.fit(df_train)

        df_train = self._get_transformed_outcomes(df_train)

        self.model = self.model.fit(df_train)

    def predict(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the Transformed Outcome Estimator and returns treatment effect predictions.

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing treatment effect predictions
        """

        df_cols = df.columns

        df = self._get_transformed_outcomes(df)
        df = self.model.transform(df)
        split_udf = udf(lambda value: value, FloatType())
        pred_col = "prediction"

        df = df.withColumn(self.output_colname, split_udf(pred_col))

        df = df.select([*df_cols, self.output_colname])

        return df

    def _get_transformed_outcomes(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the propensity model, computes and returns the transformed outcomes.

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing the transformed outcomes
        """
        df = self.propensity_estimator.predict(df)

        df = df.withColumn(
            "D",
            F.when(
                F.col(self.treatment_colname) == self.treatment_value, F.col(self.target_colname) / F.col("propensity")
            ).otherwise(-1.0 * F.col(self.target_colname) / (1 - F.col("propensity"))),
        )

        return df


class PropensityEstimator:
    """Estimates treatment propensities, either as the simple treatment proportions E[T] or by training a model for E[T | X]."""

    def __init__(
        self,
        base_model_class: Any = None,
        base_model_params: Dict = None,
        predictors_colname: str = None,
        treatment_colname: str = "treatment",
        treatment_value: int = 1,
        control_value: int = 0,
        output_colname: str = "propensity",
    ):

        """Initializes the propensity model.

        Args:
            base_model_class (pyspark.ml, optional): the model class to instantiate the propensity model. If None, propensity will be estimated as the overall proportion of treated users in the training data.
            base_model_params (dict, optional): parameters and their values for the model. Not used if <base_model_class> is None.
            predictors_colname (list of str, optional): the column names that contain the predictor variables. Not used if <base_model_class> is None.
            treatment_colname (str, optional): the column name that contains the treatment indicators
            treatment_value (str or int, optional): the value in column <treatment_colname> that refers to the treatment group
            output_colname (str, optional): the column name for the estimator output
        """

        if base_model_class is not None:
            base_model_params["featuresCol"] = predictors_colname  # type: ignore
            base_model_params["labelCol"] = treatment_colname  # type: ignore
            self.model = base_model_class(**base_model_params)
            self.predictors_colname = predictors_colname
        else:
            self.model = None
            self.propensity = 0.5

        self.treatment_colname = treatment_colname
        self.treatment_value = treatment_value
        self.control_value = control_value
        self.output_colname = output_colname

    def fit(self, df_train: pyspark.sql.DataFrame, df_val: Optional[Any] = None) -> None:
        """Fits a propensity model.
        If self.model is None, uses the proportion of treated instances in df_train to estimate E[T], independent of X.
        If self.model is instantiated, fits a full propensity model E[T | X].

        Args:
            df_train (pyspark.sql.DataFrame): a dataframe containing the treatment indicators and predictors
            df_val (pyspark.sql.DataFrame): a dataframe containing the treatment indicators and predictors
        """

        if self.model is not None:

            self.model = self.model.fit(df_train)

    def predict(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the propensity model and returns treatment assignment predictions.
        If self.model is None, uses the pre-calculated treatment proportion for all instances.
        If self.model is instantiated, applies the model to get estimates E[T | X].

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing treatment assignment predictions
        """
        df_cols = df.columns
        if self.model is None:
            treat_count = df.where(F.col(self.treatment_colname) == self.treatment_value).count()
            control_count = df.where(F.col(self.treatment_colname) == self.control_value).count()

            df = df.withColumn(
                self.output_colname,
                F.when(
                    F.col(self.treatment_colname) == self.treatment_value,
                    F.lit(treat_count / (treat_count + control_count)),
                ).otherwise(F.lit(control_count / (treat_count + control_count))),
            )

        else:
            df = self.model.transform(df)
            split_udf = udf(lambda value: value[1].item(), FloatType())
            df = df.withColumn(self.output_colname, split_udf("probability"))

        df = df.select([*df_cols, self.output_colname])

        return df


class RetrospectiveEstimator:
    """Estimates E[T | Y=1, X], which corresponds to estimating the relative treatment effect E[Y | T=1, X] / E[Y | T=0, X] in case of 50-50 treatment vs. control RCT data.

    This estimator can also used as the greedy solution for maximizing incrementality under ROI constraints, as described in Goldenberg et al. (2020) (preprint: https://drive.google.com/file/d/1E0KQ_sT09q1bpnlt9gZFFSbrx-YgGcqF/view).
    """

    def __init__(
        self,
        base_model_class: Any,
        base_model_params: Dict,
        predictors_colname: str = "features",
        treatment_colname: str = "treatment",
        target_colname: str = "outcome",
        positive_outcome_value: int = 1,
        output_colname: str = "score",
    ):

        """Initializes the Retrospective Estimator.

        Args:
            base_model_class (pyspark.ml): the model class to instantiate the Retrospective Estimator with
            base_model_params (dict): parameters and their values for the model
            predictors_colname (str, optional): the column names that contain the predictor variables
            treatment_colname (str, optional): the column name that contains the treatment indicators
            target_colname (str, optional): the column name that contains the target
            positive_outcome_value (str or int, optional): the value in column <target_colname> that refers to the positive outcome
            output_colname (str, optional): the column name for the estimator output
        """

        base_model_params["featuresCol"] = predictors_colname
        base_model_params["labelCol"] = treatment_colname

        self.model = base_model_class(**base_model_params)
        self.predictors_colname = predictors_colname
        self.treatment_colname = treatment_colname
        self.target_colname = target_colname
        self.positive_outcome_value = positive_outcome_value
        self.output_colname = output_colname

    def fit(self, df_train: pyspark.sql.DataFrame, df_val: Optional[Any] = None) -> None:
        """Trains the Retrospective Estimator E[T | Y=1, X].

        Args:
            df_train (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
            df_val (pyspark.sql.DataFrame): a dataframe containing the treatment indicators, the observed outcomes, and predictors
        """

        self.model = self.model.fit(df_train.where(F.col(self.target_colname) == self.positive_outcome_value))

    def predict(self, df: pyspark.sql.DataFrame) -> pyspark.sql.DataFrame:
        """Applies the Retrospective Estimator model and returns predictions for E[T | Y=1, X].

        Args:
            df (pyspark.sql.DataFrame): a dataframe containing predictors

        Returns:
            df (pyspark.sql.DataFrame): a dataframe containing predictions for E[T | Y=1, X]
        """

        df_cols = df.columns
        df = self.model.transform(df)

        if "probability" not in df.columns:
            split_udf = udf(lambda value: value, FloatType())
            pred_col = "prediction"
        else:
            split_udf = udf(lambda value: value[1].item(), FloatType())
            pred_col = "probability"

        df = df.withColumn(self.output_colname, split_udf(pred_col))

        df = df.select([*df_cols, self.output_colname])

        return df
