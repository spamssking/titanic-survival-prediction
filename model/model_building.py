import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 1. Load Titanic dataset
df = pd.read_csv("train.csv")  # Kaggle Titanic dataset

# 2. Feature selection
features = ["Pclass", "Sex", "Age", "Fare", "Embarked"]
target = "Survived"

df = df[features + [target]]

# 3. Handle missing values
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# 4. Encode categorical variables
df["Sex"] = df["Sex"].map({"male": 1, "female": 0})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# 5. Split data
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# 8. Evaluation
y_pred = model.predict(X_test_scaled)
print(classification_report(y_test, y_pred))

# 9. Save model and scaler
with open("titanic_survival_model.pkl", "wb") as f:
    pickle.dump((model, scaler), f)

print("Titanic survival model saved successfully.")
