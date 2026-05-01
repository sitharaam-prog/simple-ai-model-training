from utils.preprocessor import DataPreprocessor
from utils.model import LinearRegressionModel

# Step 1: Load and preprocess data
preprocessor = DataPreprocessor("data.csv")
X, y = preprocessor.preprocess()

# Step 2: Create model
model = LinearRegressionModel(learning_rate=0.01, epochs=1000)

# Step 3: Train model
model.fit(X, y)

# Step 4: Make a prediction
hours = int(input("Enter Hours"))
prediction = model.predict(hours)

print(f"Marks prediction for {hours} study: {prediction}")