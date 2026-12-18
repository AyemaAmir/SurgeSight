"""One place that starts Spark, so every step uses the same settings."""

import os
import sys
from pathlib import Path


def get_spark(name="SurgeSight", cores="*", memory="8g", shuffle_partitions=8):
    """Start (or reuse) a local Spark session. `cores` can be a number, to measure how work scales."""
    bundled_java = Path(sys.prefix) / "lib" / "jvm"          # where conda's openjdk package puts Java
    if "JAVA_HOME" not in os.environ and bundled_java.exists():
        os.environ["JAVA_HOME"] = str(bundled_java)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)  # workers must use this environment's Python

    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.appName(name).master(f"local[{cores}]")
             .config("spark.driver.memory", memory)
             .config("spark.sql.shuffle.partitions", shuffle_partitions)
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark
