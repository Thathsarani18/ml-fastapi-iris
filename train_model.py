from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load dataset
data = load_iris()
X = data.data
y = data.target

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 4. Evaluate (optional but useful)
accuracy = model.score(X_test, y_test)
print("Test accuracy:", accuracy)

# 5. Save model to file
joblib.dump(model, "model.pkl")
print("Model saved as model.pkl")
