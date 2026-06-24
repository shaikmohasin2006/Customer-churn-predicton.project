import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, roc_curve

def generate_mock_data(num_samples=1000):
    """Generates synthetic customer data for churn evaluation."""
    np.random.seed(42)
    
    data = {
        'CustomerID': range(10001, 10001 + num_samples),
        'Age': np.random.randint(18, 70, size=num_samples),
        'Gender': np.random.choice(['Male', 'Female'], size=num_samples),
        'Tenure_Months': np.random.randint(1, 60, size=num_samples),
        'Monthly_Usage_GB': np.random.randint(10, 500, size=num_samples),
        'Subscription_Type': np.random.choice(['Basic', 'Standard', 'Premium'], size=num_samples),
        'Support_Calls': np.random.randint(0, 10, size=num_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create a logical rule for Churning based on bad customer experiences
    # Higher support calls + high monthly cost/usage + low tenure = higher churn probability
    churn_prob = (df['Support_Calls'] * 0.15) - (df['Tenure_Months'] * 0.01) + (df['Monthly_Usage_GB'] * 0.001)
    df['Churn'] = (churn_prob > np.percentile(churn_prob, 75)).astype(int)
    
    return df

def main():
    print("[INFO] Setting up Customer Churn Prediction Pipeline...")
    
    # 1. Acquire Data
    df = generate_mock_data(num_samples=1200)
    print(f"[INFO] Dataset successfully loaded. Shape: {df.shape}")
    
    # 2. Separate target features
    X = df.drop(columns=['CustomerID', 'Churn'])
    y = df['Churn']
    
    # Define features based on types
    categorical_features = ['Gender', 'Subscription_Type']
    numerical_features = ['Age', 'Tenure_Months', 'Monthly_Usage_GB', 'Support_Calls']
    
    # 3. Stratified Data Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # 4. Build Preprocessing Architecture
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(drop='first'), categorical_features)
        ]
    )
    
    # 5. Connect Preprocessing and Model into a Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    # 6. Model Training
    print("[INFO] Training Random Forest Classifier...")
    pipeline.fit(X_train, y_train)
    
    # 7. Model Evaluation
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_proba)
    
    print("\n================ EVALUATION METRICS ================")
    print(f"Model Overall Accuracy: {accuracy:.4f}")
    print(f"ROC AUC Score:          {auc_score:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred))
    print("====================================================")
    
    # 8. Generate & Output ROC Curve Chart
    print("[INFO] Plotting ROC Curve performance window...")
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_score:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) - Churn Model')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=':', alpha=0.6)
    
    print("[INFO] Saving evaluation plot as 'churn_roc_curve.png'...")
    plt.savefig('churn_roc_curve.png')
    print("[INFO] Task pipeline completed successfully!")
    plt.show()

if __name__ == "__main__":
    main()