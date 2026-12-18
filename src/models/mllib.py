"""Gradient-boosted trees in Spark MLlib: the same idea as LightGBM, but built to train across a cluster.
It gets the same features, training weeks and scoring weeks, so accuracy and time can be compared fairly."""

import time

from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import functions as F

from src.models.baselines import AVERAGE, LAST
from src.models.config import SEED
from src.models.dataset import CATEGORIES, features_for

TREES, DEPTH = 60, 6


def fit_and_forecast(spark_df, target, h, r, features=None):
    """Train on one round and forecast its block. Returns (pandas forecasts, seconds to train, rows trained on)."""
    features = features or features_for(target, h)
    numbers = [c for c in features if c not in CATEGORIES]
    answer, horizon_days = f"y_{target}_h{h}", 7 * h
    start_value = F.coalesce(F.col(LAST[target]), F.col(AVERAGE[target]))
    df = (spark_df.where(F.col(answer).isNotNull()).withColumn("_start", start_value).where(F.col("_start").isNotNull())
                  .withColumn("_change", F.col(answer) - F.col("_start"))
                  .select("hospital_pk", "week", "_start", "_change",
                          *[F.col(c).cast("double").alias(c) for c in numbers], *[c for c in features if c in CATEGORIES]))
    train = df.where(F.date_add("week", horizon_days) < F.lit(str(r.origin.date()))).cache()
    block = df.where((F.col("week") >= F.lit(str(r.origin.date()))) & (F.col("week") < F.lit(str(r.end.date()))))
    rows = train.count()

    texts = [c for c in features if c in CATEGORIES]
    steps = [Imputer(strategy="median", inputCols=numbers, outputCols=[f"{c}_f" for c in numbers]),  # no blanks allowed
             StringIndexer(inputCols=texts, outputCols=[f"{c}_i" for c in texts], handleInvalid="keep"),
             VectorAssembler(inputCols=[f"{c}_f" for c in numbers] + [f"{c}_i" for c in texts], outputCol="features"),
             GBTRegressor(labelCol="_change", lossType="absolute", maxIter=TREES, maxDepth=DEPTH, maxBins=64,
                          stepSize=0.1, subsamplingRate=0.8, seed=SEED)]
    start = time.time()
    model = Pipeline(stages=steps).fit(train)
    seconds = time.time() - start
    forecast = F.greatest(F.lit(0.0), F.col("_start") + F.col("prediction"))
    if target == "occupancy":
        forecast = F.least(F.lit(1.0), forecast)
    result = model.transform(block).select("hospital_pk", "week", forecast.alias("mllib")).toPandas()
    train.unpersist()
    return result.assign(h=h, round=r.name), seconds, rows
