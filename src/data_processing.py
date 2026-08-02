import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

#Load any CSV
def load_and_scale_data(filepath, target_col, scaler_type='minmax'):
    
    df = pd.read_csv(filepath)
    
    # Διαχωρισμός σε Features (X) και Target (y)
    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    # Επιλογή Scaler
    if scaler_type == 'minmax':
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
        
    X_scaled = scaler.fit_transform(X)
    
    # Μετατροπή ξανά σε DataFrame για να κρατήσουμε τα ονόματα των στηλών
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    return X_scaled_df, y

def balance_with_smote(X, y, smote_ratio=0.2, random_state=42):
    """
    (Προαιρετικό) Εξισορροπεί το dataset δημιουργώντας συνθετικά δεδομένα (SMOTE), 
    χρήσιμο αν η μία κατηγορία είναι πολύ μικρότερη από την άλλη.
    """
    smote = SMOTE(sampling_strategy=smote_ratio, random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    return X_resampled, y_resampled

def split_data_for_clients(X, y, num_clients, test_size=0.2, random_state=42):
    """
    Ο πυρήνας του Federated Learning για τα δεδομένα: 
    Κόβει τα δεδομένα σε ίσα κομμάτια για να τα μοιράσει στους clients.
    Επιστρέφει μια λίστα από tuples: (X_train, X_test, y_train, y_test) για τον κάθε client.
    """
    # Ενώνουμε προσωρινά X και y για εύκολο ανακάτεμα
    df = X.copy()
    df['target_variable_temp'] = y
    
    # Ανακατεύουμε τα δεδομένα τυχαία
    shuffled_df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # Υπολογίζουμε πόσες γραμμές παίρνει ο κάθε client
    client_size = len(shuffled_df) // num_clients
    
    client_splits = []
    for i in range(num_clients):
        start_idx = i * client_size
        # Ο τελευταίος client παίρνει ό,τι περισσέψει για να μη χάσουμε δεδομένα
        end_idx = start_idx + client_size if i < num_clients - 1 else len(shuffled_df)
        
        client_data = shuffled_df.iloc[start_idx:end_idx]
        
        X_client = client_data.drop(columns=['target_variable_temp'])
        y_client = client_data['target_variable_temp']
        
        # Κάνουμε train/test split για τον συγκεκριμένο client
        X_train, X_test, y_train, y_test = train_test_split(
            X_client, y_client, test_size=test_size, random_state=random_state
        )
        
        client_splits.append((X_train, X_test, y_train, y_test))
        
    return client_splits