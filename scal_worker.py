# one Spark run in its own process (so each core count gets a fresh JVM)
import os, sys, glob, time
if os.name == "nt" and os.path.isdir(r"C:\hadoop\bin"):
    os.environ.setdefault("HADOOP_HOME", r"C:\hadoop"); os.environ["PATH"] = r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
os.environ["PYSPARK_PYTHON"] = sys.executable; os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
DAY = 86_400_000

def files_for(folder, frac):
    fs = sorted(glob.glob(os.path.join(folder, "*.parquet")))
    return fs[:max(1, round(len(fs) * frac))]

def spark_job(folder, cores, frac):
    from pyspark.sql import SparkSession, functions as F
    spark = (SparkSession.builder.appName(f"scal-{cores}c-{int(frac*100)}pct").master(f"local[{cores}]")
             .config("spark.driver.memory", "8g").config("spark.sql.shuffle.partitions", "64")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    t = time.time()
    df = spark.read.parquet(*files_for(folder, frac))
    t0 = df.groupBy("user_id").agg(F.min("timestamp").alias("t0"))
    d = df.join(F.broadcast(t0), "user_id").withColumn("day", F.floor((F.col("timestamp") - F.col("t0")) / DAY))
    res = d.groupBy("user_id").agg(F.count("*").alias("n"), F.countDistinct("day").alias("active_days"),
                                   F.sum((F.col("action_type") == "enter").cast("int")).alias("n_enter"),
                                   F.sum((F.col("platform") == "mobile").cast("int")).alias("n_mobile"))
    users = res.count()
    sec = time.time() - t
    rows = df.count()
    spark.stop()
    return sec, rows, users

folder, cores, frac = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
sec, rows, users = spark_job(folder, cores, frac)
print(f"RESULT {sec:.2f} {rows} {users}")
