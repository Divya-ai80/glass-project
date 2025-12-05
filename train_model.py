import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# 1. Load dataset
df = pd.read_csv("glass.csv")

print(df.head())    
print(df.dtypes)    

# 2. Encode target if it’s text
if df['Type'].dtype == object:
    le = LabelEncoder()
    df['Type'] = le.fit_transform(df['Type'])

# 3. Separate features and target
X = df.drop("Type", axis=1)
y = df["Type"]

# Drop any other text columns accidentally in X
X = X.select_dtypes(include=['number'])

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 6. Save model
joblib.dump(model, "glass_model.pkl")

print(" Model trained and saved as glass_model.pkl")
