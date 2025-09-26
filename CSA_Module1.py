import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("health_lifestyle_classification.csv")

#Clean target variable
df['target'] = df['target'].astype(str).str.strip().str.lower()
# Healthy = 1, Diseased = 0
target_map = {'healthy': 1, 'diseased': 0}
df['target_binary'] = df['target'].map(target_map)

# Convert numeric columns
for col in ['sleep_hours', 'sleep_quality', 'physical_activity', 'bmi']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 1. Sleep Hours (stacked bar chart)
df['sleep_bin'] = pd.cut(
    df['sleep_hours'],
    bins=[0,4,6,8,10,12],
    labels=['<4','4-6','6-8','8-10','10+']
)

pd.crosstab(df['sleep_bin'], df['target_binary']).plot(
    kind='bar', stacked=True, figsize=(6,4), colormap='coolwarm'
)
plt.title("Health vs Disease Counts by Sleep Hours")
plt.ylabel("Number of People")
plt.xlabel("Sleep Hours")
plt.xticks(rotation=0)
plt.show()

# 2. Physical Activity (stacked bar chart)
df['activity_bin'] = pd.cut(
    df['physical_activity'],
    bins=[0,2,5,8,12,20],
    labels=['<2','2-5','5-8','8-12','12+']
)

pd.crosstab(df['activity_bin'], df['target_binary']).plot(
    kind='bar', stacked=True, figsize=(6,4), colormap='viridis'
)
plt.title("Health vs Disease Counts by Physical Activity")
plt.ylabel("Number of People")
plt.xlabel("Hours of Activity per Week")
plt.xticks(rotation=0)
plt.show()

# 3. BMI by Category (stacked bar chart)
df['bmi_bin'] = pd.cut(
    df['bmi'],
    bins=[0,18.5,25,30,35,50],
    labels=['Underweight','Normal','Overweight','Obese','Severe']
)

pd.crosstab(df['bmi_bin'], df['target_binary']).plot(
    kind='bar', stacked=True, figsize=(6,4), colormap='plasma'
)
plt.title("Health vs Disease Counts by BMI Category")
plt.ylabel("Number of People")
plt.xlabel("BMI Category")
plt.xticks(rotation=0)
plt.show()





