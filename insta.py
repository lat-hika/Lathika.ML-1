import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Step 1: Load dataset
df = pd.read_csv("instagram_usage_lifestyle.csv")

# Step 2: Check columns
print("Dataset Columns:")
print(df.columns)

# Step 3: Select columns (make sure names match exactly)
X = df[['daily_active_minutes_instagram']]
y = df['user_engagement_score']

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 5: Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Regression equation
m = model.coef_[0]
c = model.intercept_

print("\nLinear Regression Equation:")
print(f"Engagement Score = {m:.2f} × Daily Active Minutes + {c:.2f}")

# Step 7: Sample prediction (NO input error)
sample_minutes = 120  # example value

sample_df = pd.DataFrame(
    [[sample_minutes]],
    columns=['daily_active_minutes_instagram']
)

predicted_score = model.predict(sample_df)

print(f"\nFor {sample_minutes} minutes/day:")
print(f"Predicted Engagement Score: {predicted_score[0]:.2f}")