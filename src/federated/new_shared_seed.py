import numpy as np

def generate_sparse_mask(seed, total_params, activation_rate=0.2):
    """
    Παράγει μια δυαδική μάσκα (0 και 1) συγχρονισμένη μέσω του seed.
    
    :param seed: Το κοινό seed του τρέχοντος γύρου (π.χ. round_number)
    :param total_params: Ο συνολικός αριθμός παραμέτρων (γωνιών θ) του μοντέλου
    :param activation_rate: Το ποσοστό των παραμέτρων που θα εκπαιδευτούν (π.χ. 0.2 = 20%)
    :return: Ένα numpy array με 0 και 1
    """
    np.random.seed(seed)
    
    # Υπολογίζουμε πόσες παραμέτρους (K) θα ανανεώσουμε
    num_active = max(1, int(total_params * activation_rate))
    
    # Επιλέγουμε τυχαίους (αλλά συγχρονισμένους) μοναδικούς δείκτες
    selected_indices = np.random.choice(total_params, size=num_active, replace=False)
    
    # Δημιουργούμε τη μάσκα με μηδενικά και βάζουμε 1 στους επιλεγμένους δείκτες
    mask = np.zeros(total_params, dtype=int)
    mask[selected_indices] = 1
    
    return mask, selected_indices