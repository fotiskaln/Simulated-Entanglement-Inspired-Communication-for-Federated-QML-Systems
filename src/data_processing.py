'''



Not used in the current version of the code, but kept for reference.




import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

#Load any CSV
def load_and_scale_data(filepath, target_col, scaler_type='minmax'):
    
    df = pd.read_csv(filepath)
    
    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    #Choose Scaler
    if scaler_type == 'minmax':
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
        
    X_scaled = scaler.fit_transform(X)
    
    #Dataframe with scaled features
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    return X_scaled_df, y

def balance_with_smote(X, y, smote_ratio=0.2, random_state=42):
    #SMOTE oversampling to balance the dataset
    smote = SMOTE(sampling_strategy=smote_ratio, random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    return X_resampled, y_resampled

def split_data_for_clients(X, y, num_clients, test_size=0.2, random_state=42):
    #split the data into multiple clients for federated learning
    df = X.copy()
    df['target_variable_temp'] = y
    
    #shuffle the dataframe to ensure randomness
    shuffled_df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    #calculate the size of each client's data
    client_size = len(shuffled_df) // num_clients
    
    client_splits = []
    for i in range(num_clients):
        start_idx = i * client_size
        #last client
        end_idx = start_idx + client_size if i < num_clients - 1 else len(shuffled_df)
        
        client_data = shuffled_df.iloc[start_idx:end_idx]
        
        X_client = client_data.drop(columns=['target_variable_temp'])
        y_client = client_data['target_variable_temp']
        
        #train test split for each client
        X_train, X_test, y_train, y_test = train_test_split(
            X_client, y_client, test_size=test_size, random_state=random_state
        )
        
        client_splits.append((X_train, X_test, y_train, y_test))
        
    return client_splits



'''