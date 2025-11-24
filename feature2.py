# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pandas as pd

# Import datas csv
data = pd.read_csv('fraud_data/dataset.csv')

# 2.1 "Load the data in Python and perform basic data cleaning."
# Show general information
print(data.info())
# Display the first rows of the dataset
print(data.head())
# Describe basic statistics for numeric columns
print(data.describe())

# Missing Values 
# Identify missing values
print(data.isnull().sum())

# Remove rows with missing values
df_cleaned = data.dropna()

# Rows duplicates
# count how many duplicate rows there are.
print(data.duplicated().sum())
# Remove duplicate rows
df_no_duplicates = data.drop_duplicates()


# 2.2 "Create two new features based on the existing data."

# Creates a new column avg_transaction_value by dividing total_received_last_7d by transactions_last_24h for each row.
data['avg_transaction_value'] = data['total_received_last_7d'] / data['transactions_last_24h']

# Creates a new column high_activity where values are True if transactions_last_24h > 20, otherwise False.
data['high_activity'] = data['transactions_last_24h'] > 20

# 2.3 Train a classification model

features = ['age', 'transactions_last_24h', 'total_received_last_7d', 
            'avg_transaction_value', 'high_activity']
features_data  = data[features].copy() #create copy dataset, we use .copy() to prevent any changes we make later from affecting the original dataset.
target= data['is_mule'] #contains the target variable we want to predict: whether the account is a “mule” (1) or not (0)
features_data ['high_activity'] = features_data ['high_activity'].astype(int) #Convert the high_activity column from booleans (True/False) to numbers (1/0).

# We split the data into training and testing:
# - dx_train / dy_train: data and labels for training the model (70%)
# - dx_test / dy_test: data and labels for evaluating the model (30%)
# - random_state=42 ensures that the split is always the same for reproducibility
dx_train, dx_test, dy_train, dy_test = train_test_split(
    features_data , target, test_size=0.3, random_state=42
)

# Train Decision Tree model

# Train a decision tree with the training data and predict the target variable in the test data.
dt_model = DecisionTreeClassifier(random_state=42) # load tree decision 
dt_model.fit(dx_train, dy_train) # if high_activity=1 y avg_transaction_value>1000 equal  mule”.
y_pred_dt = dt_model.predict(dx_test) # contains the predicted results (0 or 1) for each test row.

#  2.4 Calculate and display (metrics Precisión, Recall, Accuracy).

# Evaluate the model's performance using predictions and actual values
# y_true = give me the correct values to compare y_pred = give me the model predictions
def evaluate_model(y_true, y_pred, model_name): # call model if true if results and name model decision tree
    accuracy = accuracy_score(y_true, y_pred) # What percentage of total predictions were correct
    precision = precision_score(y_true, y_pred) # Of all the times the model predicted “1” (mule), how many were actually correct
    recall = recall_score(y_true, y_pred) # Of all the actual cases of “1” (mule), how many did the model manage to detect
    
    print(f"\n--- Metrics Name {model_name} ---")
    print(f"Accuracy: {accuracy:.4f}") # format show only 4 digits
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    
    # return accuracy, precision, recall

    # prints the metrics on screen
evaluate_model(dy_test, y_pred_dt, "Decision Tree")


# Información adicional sobre el dataset procesado
print(f" PROCESSED DATASET INFORMATION ")
print(f"Dataset size: {len(data)} filas") #Print only the number of rows in the DataFrame.
print(f"Features used: {features}")
print(f"Target distribution:\n{data['is_mule'].value_counts()}")
print(f"Target proportion (%):\n{data['is_mule'].value_counts(normalize=True) * 100}")
