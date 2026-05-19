import pandas as pd
import numpy as np

np.random.seed(42)

# Number of students
n = 500

data = {
    "Student_ID": np.arange(1, n+1),
    "Study_Hours": np.random.randint(1, 10, n),
    "Attendance": np.random.randint(40, 100, n),
    "Previous_Marks": np.random.randint(30, 100, n),
    "Assignments": np.random.randint(30, 100, n),
    "Internal_Marks": np.random.randint(30, 100, n)
}

df = pd.DataFrame(data)

# Logic to generate realistic result (Pass/Fail)
df["Final_Result"] = np.where(
    (df["Study_Hours"] >= 5) &
    (df["Attendance"] >= 60) &
    (df["Previous_Marks"] >= 50),
    1, 0
)

# Save as CSV (for your project)
df.to_csv("dataset/student_data.csv", index=False)

# Also save as Excel (optional, good for submission)
df.to_excel("dataset/student_data.xlsx", index=False)

print("Dataset created successfully with", n, "rows!")
print(df.head())


