"""
Generate a synthetic dataset for the Internship Selection Prediction System.
Run once: python generate_dataset.py
Produces: data/internship_data.csv
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 500

cgpa = np.clip(np.random.normal(3.0, 0.5, N), 2.0, 4.0).round(2)
skills = np.random.randint(1, 11, N)              # number of relevant skills (1-10)
projects = np.random.poisson(3, N).clip(0, 12)    # completed projects
communication = np.random.randint(1, 11, N)       # communication score (1-10)

# Latent score that decides selection (with some noise)
score = (
    1.8 * (cgpa - 2.5)
    + 0.35 * skills
    + 0.25 * projects
    + 0.30 * communication
    + np.random.normal(0, 0.7, N)
)
prob = 1 / (1 + np.exp(-(score - 5.0)))
selected = (np.random.rand(N) < prob).astype(int)

df = pd.DataFrame({
    "CGPA": cgpa,
    "Skills": skills,
    "Projects": projects,
    "Communication": communication,
    "Status": np.where(selected == 1, "Selected", "Not Selected"),
})

os.makedirs("data", exist_ok=True)
out = "data/internship_data.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows to {out}")
print(df["Status"].value_counts())
