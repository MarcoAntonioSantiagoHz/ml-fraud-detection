# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pandas as pd

# 2.1 Load the dataset and perform basic cleaning
data = pd.read_csv('fraud_data/dataset.csv')  # Load CSV file

# Display general info about the dataset
print(data.info())        # Data types, null values
print(data.head())        # First rows
print(data.describe())    # Summary statistics for numeric columns

# Check for missing values and duplicates
print(data.isnull().sum())        # Count missing values per column
print(data.duplicated().sum())    # Count duplicate rows

# remove missing values and duplicates if needed
df_cleaned = data.dropna()
df_no_duplicates = data.drop_duplicates()

# 2.2 Create new features
data['avg_transaction_value'] = data['total_received_last_7d'] / data['transactions_last_24h']  # Average value per transaction
data['high_activity'] = data['transactions_last_24h'] > 20  # True if more than 20 transactions
data['high_activity'] = data['high_activity'].astype(int)  # Convert boolean to 0/1

# 2.3 Prepare features and target for the model
features = ['age', 'transactions_last_24h', 'total_received_last_7d', 'avg_transaction_value', 'high_activity']
features_data = data[features].copy()  # Copy to avoid modifying original dataset
target = data['is_mule']  # Target variable: 1 if mule, 0 otherwise

# Split the dataset into training (70%) and testing (30%) sets
dx_train, dx_test, dy_train, dy_test = train_test_split(
    features_data, target, test_size=0.3, random_state=42  # 42 ensures reproducibility
)

# Train a Decision Tree model
dt_model = DecisionTreeClassifier(random_state=42)  # Initialize model
dt_model.fit(dx_train, dy_train)  # Train model on training data
y_pred_dt = dt_model.predict(dx_test)  # Predict on test data

# 2.4 Evaluate model performance
def evaluate_model(y_true, y_pred, model_name):
    """
    Calculate and display Accuracy, Precision, and Recall.
    y_true: actual target values
    y_pred: predicted target values
    model_name: string with model's name
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    
    print(f"\n--- Metrics for {model_name} ---")
    print(f"Accuracy: {accuracy:.4f}")   # Show 4 decimals
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

# Call the evaluation function for the Decision Tree
evaluate_model(dy_test, y_pred_dt, "Decision Tree")

# Additional dataset information
print("\n=== PROCESSED DATASET INFORMATION ===")
print(f"Dataset size: {len(data)} rows")
print(f"Features used: {features}")
print(f"Target distribution:\n{data['is_mule'].value_counts()}")
print(f"Target proportion (%):\n{data['is_mule'].value_counts(normalize=True) * 100}")
