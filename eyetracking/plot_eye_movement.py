import matplotlib
matplotlib.use('TkAgg')

import pandas as pd
import matplotlib.pyplot as plt

# Load the CSV file
df = pd.read_csv("reading_eye_data.csv")

# Create a relative time column
df["t"] = df["timestamp"] - df["timestamp"].iloc[0]

plt.figure(figsize=(10, 5))

# Plot left and right X movement over time
plt.plot(df["t"], df["left_x"], label="Left Eye X Position")
plt.plot(df["t"], df["right_x"], label="Right Eye X Position")

plt.xlabel("Time (seconds)")
plt.ylabel("Normalized X Position")
plt.title("Horizontal Eye Movement While Reading")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()
