import pandas as pd
import matplotlib.pyplot as plt
import dataframe_image as dfi
import yaml
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

np.random.seed(42)

def get_config(config_path='titanic_config.yaml'):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def fill_age_na(df, method):
    if method == '0':
        df['Age'] = df['Age'].fillna(0)
    elif method == 'mean':
        df['Age'] = df['Age'].fillna(df['Age'].mean())
    elif method == 'median':
        df['Age'] = df['Age'].fillna(df['Age'].median())
    else:
        raise ValueError("Unsupported method for filling Age NA values")
    return df

def scale_features(train_df, test_df, method):
    numeric_cols = train_df.select_dtypes(include=['float64', 'int64']).columns.drop('Survived', errors='ignore')
    train_df_scaled = train_df.copy()
    test_df_scaled = test_df.copy()
    if method == 'Min-Max':
        scaler = MinMaxScaler()
        train_df_scaled[numeric_cols] = scaler.fit_transform(train_df[numeric_cols])
        test_df_scaled[numeric_cols] = scaler.transform(test_df[numeric_cols])
    elif method == 'Standard':
        scaler = StandardScaler()
        train_df_scaled[numeric_cols] = scaler.fit_transform(train_df[numeric_cols])
        test_df_scaled[numeric_cols] = scaler.transform(test_df[numeric_cols])
    elif method == 'None':
        pass  # No scaling applied
    else:
        raise ValueError("Unsupported scaling method")
    return train_df_scaled, test_df_scaled

def encode_categorical(df, method):
    if method == 'One-Hot':
        df = pd.get_dummies(df, drop_first=True)
    elif method == 'Target':
        # Target/mean encoding for categorical columns
        target_col = 'Survived'
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            means = df.groupby(col)[target_col].mean()
            df[col] = df[col].map(means)
    elif method == 'Frequency':
        # Frequency encoding for categorical columns
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            freq = df[col].value_counts()
            df[col] = df[col].map(freq)
    else:
        raise ValueError("Unsupported encoding method")
    return df

def select_features(df, features):
    return df[features]
    
def plot_na(df):
    plt.figure(figsize=(4, 4))
    cols = ['Age']
    na_counts = df[cols].isnull().sum()
    total_counts = df[cols].count()
    x = range(len(cols))
    plt.bar(x, na_counts.values, color='salmon', label='Missing')
    plt.bar(x, total_counts.values, bottom=na_counts.values, color='skyblue', label='Present')
    plt.xticks(x, cols)
    plt.title('Missing Values in Age Column')
    plt.ylabel('Count')
    plt.legend()
    plt.savefig('titanic_missing_values.png')
    plt.close()
    
def predict_and_evaluate(model_name, X_train, y_train, X_test, y_test):
    if model_name == 'Logistic Regression':
        model = LogisticRegression()
    elif model_name == 'Random Forest':
        model = RandomForestClassifier()
    elif model_name == 'KNN':
        model = KNeighborsClassifier()
    elif model_name == 'SVM':
        model = SVC()
    else:
        raise ValueError("Unsupported model type")
    
    model.fit(X_train, y_train)
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"Train Accuracy: {train_acc:.4f}, Test Accuracy: {test_acc:.4f}")
    return test_acc

def add_to_leaderboard(team_name, accuracy, leaderboard_path='leaderboard.csv'):
    try:
        leaderboard = pd.read_csv(leaderboard_path)
    except FileNotFoundError:
        leaderboard = pd.DataFrame(columns=['Team', 'Accuracy'])
    new_entry = pd.DataFrame({'Team': [team_name], 'Accuracy': [accuracy]})
    leaderboard = pd.concat([leaderboard, new_entry], ignore_index=True)
    leaderboard = leaderboard.sort_values(by='Accuracy', ascending=False).reset_index(drop=True)
    leaderboard.to_csv(leaderboard_path, index=False)
    print("Updated Leaderboard:")
    print(leaderboard)

def main():
    df = pd.read_csv('data/titanic/Titanic-Dataset.csv')
    dfi.export(df.head(20), 'titanic_head.png')
    dfi.export(df.describe(), 'titanic_summary.png')
    
    config = get_config()
    plot_na(df)
    df = df.drop(columns=['Ticket', 'Name', 'Cabin'])
    # step 1
    df_filled = fill_age_na(df, config.get('nan-fill-age', '0'))
    df_filled['Embarked'] = df_filled['Embarked'].fillna(df_filled['Embarked'].mode()[0])
    print(df.columns)
    print(df.dtypes)
    print(df.isnull().sum())
    # step 2
    df_filled = select_features(df_filled, config.get('selected-features', df.columns.tolist()))
    # step 3
    df_encoded = encode_categorical(df_filled, config.get('encoding-method', 'One-Hot'))
    # step 4
    train_set, test_set = train_test_split(df_encoded, test_size=0.2, random_state=42, stratify=df_encoded['Survived'])
    train_set_scaled, test_set_scaled = scale_features(train_set, test_set, config.get('scaling-method', 'Min-Max'))
    print(f"Train set size: {train_set_scaled.shape}, Test set size: {test_set_scaled.shape}")
    X_train = train_set_scaled.drop(columns=['Survived'])
    y_train = train_set_scaled['Survived']
    X_test = test_set_scaled.drop(columns=['Survived'])
    y_test = test_set_scaled['Survived']
    # step 5
    test_accuracy = predict_and_evaluate(config.get('model'), X_train, y_train, X_test, y_test)
    # add to leaderboard
    add_to_leaderboard(config.get('team-name', 'Anonymous'), test_accuracy)
    
if __name__ == "__main__":
    main()