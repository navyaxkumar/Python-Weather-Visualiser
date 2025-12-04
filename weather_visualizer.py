# climate_analysis.py
# Author:Navya Kumar
# Roll No: 2501410054

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ----------------------
# Load dataset
# ----------------------
def load_csv(file_path):
    data = pd.read_csv(file_path)
    print("First 5 rows:\n", data.head())
    print("\nData info:\n", data.info())
    print("\nSummary stats:\n", data.describe())
    return data

# ----------------------
# Clean dataset
# ----------------------
def preprocess_data(df):
    # Remove spaces in column names
    df.columns = df.columns.str.strip()

    # Rename columns for clarity
    df = df.rename(columns={
        "datetime_utc": "date",
        "_tempm": "temp",
        "_hum": "humidity",
        "_rain": "rain"
    })

    # Replace invalid values with NaN
    df[["temp", "humidity", "rain"]] = df[["temp", "humidity", "rain"]].replace(-9999, np.nan)

    # Drop rows with missing essential values
    df = df.dropna(subset=["date", "temp", "humidity", "rain"])

    # Convert date column to datetime type
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only relevant columns
    return df[["date", "temp", "humidity", "rain"]]

# ----------------------
# Basic statistics
# ----------------------
def calculate_stats(df):
    summary = {
        "avg_temp": df["temp"].mean(),
        "min_temp": df["temp"].min(),
        "max_temp": df["temp"].max(),
        "temp_std": df["temp"].std(),
        "avg_humidity": df["humidity"].mean(),
        "total_rain": df["rain"].sum()
    }
    return summary

# ----------------------
# Plotting functions
# ----------------------
def create_plots(df):
    os.makedirs("output", exist_ok=True)

    # Temperature trend
    plt.figure(figsize=(10, 4))
    plt.plot(df["date"], df["temp"], color="orange")
    plt.title("Temperature Over Time")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("output/temp_trend.png")
    plt.close()

    # Monthly rainfall
    df["month"] = df["date"].dt.month
    monthly_rain = df.groupby("month")["rain"].sum()
    plt.figure(figsize=(8, 4))
    monthly_rain.plot(kind="bar", color="blue")
    plt.title("Monthly Rainfall")
    plt.xlabel("Month")
    plt.ylabel("Rainfall (mm)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("output/monthly_rain.png")
    plt.close()

    # Humidity vs Temperature scatter
    plt.figure(figsize=(6, 4))
    plt.scatter(df["temp"], df["humidity"], alpha=0.6, color="green")
    plt.title("Humidity vs Temperature")
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Humidity (%)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("output/humidity_temp.png")
    plt.close()

# ----------------------
# Monthly aggregated stats
# ----------------------
def monthly_summary(df):
    df["month"] = df["date"].dt.month
    grouped = df.groupby("month").agg({
        "temp": "mean",
        "rain": "sum",
        "humidity": "mean"
    }).rename(columns={"temp": "avg_temp", "rain": "total_rain", "humidity": "avg_humidity"})
    return grouped

# ----------------------
# Export cleaned data
# ----------------------
def save_cleaned(df, filename="output/cleaned_weather.csv"):
    os.makedirs("output", exist_ok=True)
    df.to_csv(filename, index=False)

# ----------------------
# Main execution
# ----------------------
if __name__ == "__main__":
    file_path = "weather.csv"  # replace with your file
    df = load_csv(file_path)
    df = preprocess_data(df)
    save_cleaned(df)
    print("Basic Stats:", calculate_stats(df))
    create_plots(df)
    print("Monthly Summary:\n", monthly_summary(df))
    print("Processing complete!")
