"""Combine aligned Silver bars without rereading their ticks."""

from pyspark.sql import Window, functions as F


PARENT = {"D1": "H4", "W1": "D1", "MN1": "D1"}


def rollup_bars(children, timeframe, start, end, max_gap_seconds):
    unit = {"D1": "day", "W1": "week", "MN1": "month"}[timeframe]
    schema = children.schema
    opening = F.date_trunc(unit, "bar_open_time")
    closing = {
        "D1": opening + F.expr("INTERVAL 1 DAY"),
        "W1": opening + F.expr("INTERVAL 7 DAYS"),
        "MN1": F.add_months(opening, 1).cast("timestamp"),
    }[timeframe]
    frame = children.withColumn("_open", opening).withColumn("_close", closing)
    order = F.col("bar_open_time")
    window = Window.partitionBy("symbol", "_open").orderBy(order)
    previous_mid = F.lag("mid_close").over(window)
    previous_tick = F.lag("last_tick").over(window)
    frame = (frame.withColumn("_previous_mid", previous_mid)
             .withColumn("_gap", (F.unix_millis("first_tick") - F.unix_millis(previous_tick)) / 1000)
             .withColumn("_return", F.log(F.col("mid_open").cast("double") /
                                          F.col("_previous_mid").cast("double"))))
    measures = []
    for price in ("bid", "ask", "mid"):
        measures.extend([
            F.min_by(f"{price}_open", order).alias(f"{price}_open"),
            F.max(f"{price}_high").alias(f"{price}_high"),
            F.min(f"{price}_low").alias(f"{price}_low"),
            F.max_by(f"{price}_close", order).alias(f"{price}_close"),
        ])

    def moments(prefix, count):
        mean = F.col(f"{prefix}_mean").cast("double")
        variance = F.pow(F.col(f"{prefix}_std"), 2)
        n = F.sum(F.when(mean.isNotNull(), F.col(count)))
        pooled_mean = F.try_divide(F.sum(mean * F.col(count)), n)
        second = F.try_divide(F.sum((variance + mean * mean) * F.col(count)), n)
        pooled_var = F.when(n > 0, F.greatest(F.lit(0.0), second - pooled_mean * pooled_mean))
        measures.extend([pooled_mean.alias(f"{prefix}_mean"), F.sqrt(pooled_var).alias(f"{prefix}_std")])
        if prefix == "mid":
            measures.append(pooled_var.alias("mid_variance"))

    for volume in ("ask_volume", "bid_volume"):
        measures.extend(fn(f"{volume}_{stat}").alias(f"{volume}_{stat}")
                        for stat, fn in (("sum", F.sum), ("min", F.min), ("max", F.max)))
        moments(volume, "volume_ticks")
    moments("spread", "tick_count")
    moments("mid", "tick_count")
    measures.extend([
        F.min_by("spread_open", order).alias("spread_open"),
        F.max_by("spread_close", order).alias("spread_close"),
        F.min("spread_min").alias("spread_min"),
        F.max("spread_max").alias("spread_max"),
        # A percentile over child medians is an approximation of the tick-level median.
        F.percentile("spread_median", 0.5, F.col("tick_count")).alias("spread_median"),
        F.max(F.greatest("max_inter_tick_duration", "_gap")).alias("max_inter_tick_duration"),
        F.min("first_tick").alias("first_tick"),
        F.max("last_tick").alias("last_tick"),
        F.sum("tick_count").alias("tick_count"),
        F.sum("volume_ticks").alias("volume_ticks"),
        F.sum("conflict_ticks").alias("conflict_ticks"),
        F.sort_array(F.array_distinct(F.flatten(F.collect_set("source_coverage")))).alias("source_coverage"),
        F.sum(F.when(F.col("realized_variance").isNotNull() | F.col("_return").isNotNull(),
                     F.coalesce("realized_variance", F.lit(0.0)) +
                     F.coalesce(F.pow("_return", 2), F.lit(0.0)))).alias("realized_variance"),
    ])
    for name, comparison in (
        ("uptick_count", F.col("mid_open") > F.col("_previous_mid")),
        ("downtick_count", F.col("mid_open") < F.col("_previous_mid")),
        ("unchanged_tick_count", F.col("mid_open") == F.col("_previous_mid")),
    ):
        measures.append((F.sum(name) + F.count_if(comparison)).alias(name))

    result = (frame.groupBy("symbol", "_open", "_close").agg(*measures)
              .withColumnRenamed("_open", "bar_open_time").withColumnRenamed("_close", "bar_close_time")
              .withColumn("timeframe", F.lit(timeframe))
              .withColumn("available_at", F.col("bar_close_time"))
              .withColumn("bar_seconds", (F.unix_millis("bar_close_time") - F.unix_millis("bar_open_time")) / 1000)
              .withColumn("tick_frequency", F.col("tick_count") / F.col("bar_seconds"))
              .withColumn("volume_coverage_ratio", F.col("volume_ticks") / F.col("tick_count"))
              .withColumn("quote_imbalance", F.try_divide(F.col("bid_volume_sum") - F.col("ask_volume_sum"),
                                                        F.col("bid_volume_sum") + F.col("ask_volume_sum")))
              .withColumn("mean_inter_tick_duration", F.try_divide(
                  (F.unix_millis("last_tick") - F.unix_millis("first_tick")) / 1000, F.col("tick_count") - 1))
              .withColumn("realized_volatility", F.sqrt("realized_variance"))
              .withColumn("is_partial", (F.col("bar_open_time") < F.lit(str(start)).cast("timestamp")) |
                          (F.col("bar_close_time") > F.lit(str(end)).cast("timestamp")))
              .withColumn("has_missing_data", F.coalesce(F.col("max_inter_tick_duration") > max_gap_seconds, F.lit(False)))
              .withColumn("expected_session_status", F.lit("UNKNOWN"))
              .withColumn("quality_flag", F.when(F.col("is_partial"), "PARTIAL").when(F.col("conflict_ticks") > 0, "CONFLICT")
                          .when(F.col("has_missing_data"), "GAP").otherwise("OK")))
    return (result.select(*(F.col(field.name).cast(field.dataType).alias(field.name) for field in schema))
            .withColumn("year", F.year("bar_open_time")).withColumn("month", F.month("bar_open_time")))
