
import os
import sys

from pyspark.sql import SparkSession

# Use the Python interpreter running this script.
python_executable = sys.executable

os.environ["PYSPARK_PYTHON"] = python_executable
os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable

print("Python executable:", python_executable)

spark = (
    SparkSession.builder
    .appName("K6SparkTest")
    .master("local[2]")
    .config(
        "spark.pyspark.python",
        python_executable
    )
    .config(
        "spark.pyspark.driver.python",
        python_executable
    )
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    data = [
        ("exp1", 120),
        ("exp2", 250),
        ("exp3", 480),
    ]

    df = spark.createDataFrame(
        data,
        ["experiment", "response_time_ms"]
    )

    df.show()

    print("Total rows:", df.count())
    print("SUCCESS: PySpark is working!")

finally:
    spark.stop()
