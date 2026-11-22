import os
import sys
from pathlib import Path
from dotenv import load_dotenv


def configure_spark_environment():

    # Locate the ML folder's .env file
    ml_folder = Path(__file__).resolve().parents[1]
    env_file = ml_folder / ".env"

    # Load environment variables
    load_dotenv(env_file, override=True)

    # Get Java and Hadoop paths
    java_home = os.getenv("JAVA_HOME")
    hadoop_home = os.getenv("HADOOP_HOME")

    # Configure Java
    if java_home:
        os.environ["JAVA_HOME"] = java_home

    # Configure Hadoop
    if hadoop_home:
        os.environ["HADOOP_HOME"] = hadoop_home

    # Update PATH
    paths = []

    if java_home:
        paths.append(str(Path(java_home) / "bin"))

    if hadoop_home:
        paths.append(str(Path(hadoop_home) / "bin"))

    os.environ["PATH"] = os.pathsep.join(
        paths + [os.environ.get("PATH", "")]
    )

    # Configure Spark networking
    os.environ["SPARK_LOCAL_IP"] = os.getenv(
        "SPARK_LOCAL_IP", "127.0.0.1"
    )

    os.environ["SPARK_LOCAL_HOSTNAME"] = os.getenv(
        "SPARK_LOCAL_HOSTNAME", "localhost"
    )

    # Automatically use the active Python virtual environment
    os.environ["PYSPARK_PYTHON"] = sys.executable

    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    print("Spark environment configured successfully!")
    print("JAVA_HOME:", os.environ.get("JAVA_HOME"))
    print("HADOOP_HOME:", os.environ.get("HADOOP_HOME"))
    print("PYSPARK_PYTHON:", os.environ.get("PYSPARK_PYTHON"))


if __name__ == "__main__":
    configure_spark_environment()