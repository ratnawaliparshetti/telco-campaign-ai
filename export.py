"""
build_export_table.py — Day 2 (PySpark version)

Recreates a Deutsche Telekom-shaped customer export table on top of the public
IBM Telco Churn dataset, using PySpark for the data wrangling.

Why PySpark here:
At telcos, the customer export table is built on big-data pipelines (Spark,
Dataflow, Beam) — not pandas. Building it in PySpark mirrors how the work
actually gets done in production, and showcases data engineering skills
alongside AI engineering.

Scale note: We're processing 7,000 rows here, which is laughably small for
Spark. Spark is overkill at this scale — but the *exact same code* would
process 70 million rows on a Dataproc cluster without changing a line.
That's the production lift you get for free.

What this script does:
    1. Reads telco_churn.csv with PySpark
    2. Computes DT-style segmentation columns:
       - value_tier (Platinum/Gold/Silver/Bronze)
       - churn_risk_band (Low/Medium/High/Critical)
       - tenure_band (New/Established/Loyal/Veteran)
       - wifi_speed_token (M/L/XL)
       - tv_package_token (None/Start/Smart/Big)
       - mobile_plan_token (Basic/M/L/XL) -- simulated, IBM data is fixed-line only
       - convergence_flag
       - magentaone_eligible
       - circle (German region)
       - language_preference
       - is_high_value, is_dormancy_risk
    3. Writes the enriched table to data/customer_export.csv

NOTE: The token assignments are SYNTHETIC and do not reflect any DT
proprietary logic. They use only the public IBM dataset fields plus
randomization where IBM doesn't have the field.

Run:
    python build_export_table.py
"""
import os
os.environ["JAVA_HOME"] = "/opt/homebrew/Cellar/openjdk@17/17.0.19/libexec/openjdk.jdk/Contents/Home"
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, DoubleType


# ---- Config ----
CSV_IN = "data/telco_churn.csv"
CSV_OUT_DIR = "data/customer_export"  # Spark writes folders, not files
RANDOM_SEED = 42


def build_spark_session() -> SparkSession:
    """
    Create a local Spark session. 'local[*]' means use all CPU cores on
    this machine. For production we'd configure executors, memory, etc.
    """
    return (
        SparkSession.builder
        .appName("DT-CustomerExportBuilder")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")  # small data, fewer partitions
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )


def load_telco_data(spark: SparkSession, path: str):
    """
    Read the IBM CSV with header inference and schema inference.
    For production we'd specify the schema explicitly to avoid double-reads.
    """
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(path)
    )

    # IBM's TotalCharges has empty strings for tenure=0 customers.
    # Cast to double, which turns empty strings into NULLs, then drop them.
    df = df.withColumn("TotalCharges", F.col("TotalCharges").cast(DoubleType()))
    df = df.dropna(subset=["TotalCharges"])

    return df


def add_value_tier(df):
    """Quartile-based value tiering using monthly charges as ARPU proxy."""
    return df.withColumn(
        "value_tier",
        F.when(F.col("MonthlyCharges") >= 90, "Platinum")
         .when(F.col("MonthlyCharges") >= 65, "Gold")
         .when(F.col("MonthlyCharges") >= 40, "Silver")
         .otherwise("Bronze")
    )


def add_tenure_band(df):
    """Tenure-based loyalty banding."""
    return df.withColumn(
        "tenure_band",
        F.when(F.col("tenure") < 6, "New")
         .when(F.col("tenure") < 24, "Established")
         .when(F.col("tenure") < 60, "Loyal")
         .otherwise("Veteran")
    )


def add_churn_risk_band(df):
    """
    Rule-based churn risk. In production this would be an ML model output
    bucketed into bands; here we use signals from the IBM fields.

    High risk signals: month-to-month contract, short tenure, electronic
    payment, fiber service (which IBM data shows correlates with churn).
    """
    risk_score = (
        F.when(F.col("Contract") == "Month-to-month", 3).otherwise(0) +
        F.when(F.col("tenure") < 12, 2).otherwise(0) +
        F.when(F.col("PaymentMethod") == "Electronic check", 1).otherwise(0) +
        F.when(F.col("InternetService") == "Fiber optic", 1).otherwise(0) +
        F.when(F.col("OnlineSecurity") == "No", 1).otherwise(0) +
        F.when(F.col("TechSupport") == "No", 1).otherwise(0)
    )

    return df.withColumn(
        "churn_risk_score", risk_score
    ).withColumn(
        "churn_risk_band",
        F.when(F.col("churn_risk_score") >= 6, "Critical")
         .when(F.col("churn_risk_score") >= 4, "High")
         .when(F.col("churn_risk_score") >= 2, "Medium")
         .otherwise("Low")
    )


def add_wifi_speed_token(df):
    """
    DT-style WiFi speed tier token. Simulated based on internet service
    type and monthly charges. Real DT customers get this from their
    actual provisioned line speed.
    """
    return df.withColumn(
        "wifi_speed_token",
        F.when(F.col("InternetService") == "No", "None")
         .when(F.col("InternetService") == "DSL",
               F.when(F.col("MonthlyCharges") < 50, "M").otherwise("L"))
         .otherwise(  # Fiber optic
            F.when(F.col("MonthlyCharges") < 70, "L").otherwise("XL")
         )
    )


def add_tv_package_token(df):
    """DT-style TV package token derived from streaming services."""
    has_tv = F.col("StreamingTV") == "Yes"
    has_movies = F.col("StreamingMovies") == "Yes"

    return df.withColumn(
        "tv_package_token",
        F.when(has_tv & has_movies, "Big")
         .when(has_tv | has_movies, "Smart")
         .when(F.col("InternetService") != "No", "Start")
         .otherwise("None")
    )


def add_mobile_plan_token(df):
    """
    Simulated mobile plan token. The IBM dataset is fixed-line only, so we
    derive a plausible mobile tier based on overall customer value. In a
    real DT export this would come from the mobile billing system.
    """
    return df.withColumn(
        "mobile_plan_token",
        F.when(F.col("MonthlyCharges") >= 100, "XL")
         .when(F.col("MonthlyCharges") >= 70, "L")
         .when(F.col("MonthlyCharges") >= 40, "M")
         .otherwise("Basic")
    )


def add_convergence_and_eligibility(df):
    """
    Convergence flag = customer has both internet AND phone services.
    MagentaOne eligible = convergence + tenure threshold + value tier.
    """
    df = df.withColumn(
        "convergence_flag",
        (F.col("PhoneService") == "Yes") & (F.col("InternetService") != "No")
    )

    df = df.withColumn(
        "magentaone_eligible",
        F.col("convergence_flag") &
        (F.col("tenure") >= 6) &
        (F.col("value_tier").isin("Gold", "Platinum"))
    )

    return df


def add_geographic_and_language(df, seed: int):
    """
    Random German-style region and language preference. Real telcos derive
    these from billing address.
    """
    circles = F.array(
        F.lit("Berlin"), F.lit("Munich"), F.lit("Hamburg"),
        F.lit("Frankfurt"), F.lit("Cologne"),
    )

    df = df.withColumn(
        "circle",
        F.element_at(circles, (F.abs(F.hash(F.col("customerID"))) % 5 + 1).cast("int"))
    )

    # 85% German, 15% English — deterministic from customer_id hash
    df = df.withColumn(
        "language_preference",
        F.when((F.abs(F.hash(F.concat(F.col("customerID"), F.lit("lang")))) % 100) < 85,
               "German")
         .otherwise("English")
    )

    return df


def add_campaign_flags(df):
    """Convenience boolean flags campaign managers will filter on."""
    df = df.withColumn(
        "is_high_value",
        F.col("value_tier").isin("Gold", "Platinum")
    )

    df = df.withColumn(
        "is_dormancy_risk",
        (F.col("tenure") >= 12) &
        (F.col("Contract") == "Month-to-month") &
        (F.col("MonthlyCharges") < 50)
    )

    return df


def main():
    if not os.path.exists(CSV_IN):
        raise SystemExit(f"Missing {CSV_IN}. See Day 1 setup.")

    print("Starting Spark session...")
    spark = build_spark_session()
    spark.sparkContext.setLogLevel("WARN")  # quieter logs

    print(f"Loading {CSV_IN}...")
    df = load_telco_data(spark, CSV_IN)
    initial_count = df.count()
    print(f"Loaded {initial_count} customers")

    print("\nApplying DT-style segmentation transformations...")
    df = add_value_tier(df)
    df = add_tenure_band(df)
    df = add_churn_risk_band(df)
    df = add_wifi_speed_token(df)
    df = add_tv_package_token(df)
    df = add_mobile_plan_token(df)
    df = add_convergence_and_eligibility(df)
    df = add_geographic_and_language(df, RANDOM_SEED)
    df = add_campaign_flags(df)

    # Show distribution of new columns — sanity check
    print("\n--- value_tier distribution ---")
    df.groupBy("value_tier").count().orderBy("count", ascending=False).show()

    print("\n--- churn_risk_band distribution ---")
    df.groupBy("churn_risk_band").count().orderBy("count", ascending=False).show()

    print("\n--- wifi_speed_token distribution ---")
    df.groupBy("wifi_speed_token").count().orderBy("count", ascending=False).show()

    print("\n--- tv_package_token distribution ---")
    df.groupBy("tv_package_token").count().orderBy("count", ascending=False).show()

    print("\n--- circle distribution ---")
    df.groupBy("circle").count().orderBy("count", ascending=False).show()

    print("\n--- Sample of 5 enriched rows ---")
    df.select(
        "customerID", "tenure", "MonthlyCharges", "Contract",
        "value_tier", "churn_risk_band", "tenure_band",
        "wifi_speed_token", "tv_package_token", "mobile_plan_token",
        "convergence_flag", "magentaone_eligible",
        "circle", "language_preference"
    ).show(5, truncate=False)

    # Write the enriched table out as a single CSV.
    # Spark normally writes a folder of part-files; coalesce(1) forces
    # one output file. Don't do this on huge data — it kills parallelism.
    print(f"\nWriting enriched table to {CSV_OUT_DIR}/...")
    (
        df.coalesce(1)
        .write
        .mode("overwrite")
        .option("header", "true")
        .csv(CSV_OUT_DIR)
    )

    print(f"\nDay 2 export table built. {df.count()} rows, {len(df.columns)} columns.")
    print("\nNext: structured output classification (classify_structured.py)")

    spark.stop()


if __name__ == "__main__":
    main()
