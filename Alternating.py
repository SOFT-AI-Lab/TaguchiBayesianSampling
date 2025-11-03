####################################################################
## Landscape Reconstruction via Alternating Sampling
####################################################################

v_seed = 42 # Random Seed

model_Taguchi27_alternativeRandomBayes_N135 = []

import numpy as np
import tensorflow as tf
import keras
from scipy.optimize import minimize

# Set random seed for reproducibility
np.random.seed(v_seed)
tf.random.set_seed(v_seed)

@keras.saving.register_keras_serializable()
class RegularizedModel(tf.keras.Model):
    def __init__(self):
        super(RegularizedModel, self).__init__()
        self.dense1 = tf.keras.layers.Dense(32, activation="relu")
        self.dense2 = tf.keras.layers.Dense(32, activation="relu")
        self.output_layer = tf.keras.layers.Dense(1)

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        return self.output_layer(x)

    def save_initial_weights(self):
        """ Save the initial weights before training starts """
        self.initial_weights = [tf.identity(w) for w in self.trainable_variables]

    def weight_regularization_loss(self, lambda_reg=0.01):
        """ Compute weight regularization term """
        reg_loss = 0
        for w_init, w_current in zip(self.initial_weights, self.trainable_variables):
            reg_loss += tf.reduce_sum(tf.square(w_current - w_init))
        return lambda_reg * reg_loss

@keras.saving.register_keras_serializable()
class RegularizedModel_itr(tf.keras.Model):
    def __init__(self):
        super(RegularizedModel_itr, self).__init__()
        self.dense1 = tf.keras.layers.Dense(8, activation="relu")
        self.dense2 = tf.keras.layers.Dense(8, activation="relu")
        self.output_layer = tf.keras.layers.Dense(1)

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        return self.output_layer(x)

    def save_initial_weights(self):
        """ Save the initial weights before training starts """
        self.initial_weights = [tf.identity(w) for w in self.trainable_variables]

    def weight_regularization_loss(self, lambda_reg=0.01):
        """ Compute weight regularization term """
        reg_loss = 0
        for w_init, w_current in zip(self.initial_weights, self.trainable_variables):
            reg_loss += tf.reduce_sum(tf.square(w_current - w_init))
        return lambda_reg * reg_loss
    
# loss function with weight regularization
def loss_with_regularization(y_true, y_pred, model, lambda_reg=0.01):
    loss_msd = tf.reduce_mean(tf.square(y_true - y_pred))

    # Add weight regularization
    return loss_msd + model.weight_regularization_loss(lambda_reg)

def RE_model_train(X_scaled, Y_scaled):
    
    # Train an ensemble of neural networks with weight regularization
    num_ensembles = 10
    batch_size=max(5, int(X_scaled.shape[0]/10))
    ensemble_models = []

    for i in range(num_ensembles):
        model = RegularizedModel()
        model.compile(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01))

        # Save initial weights
        model.save_initial_weights()

        # Custom training loop to include weight regularization and batch training
        def train_step(X_train, Y_train):
            dataset = tf.data.Dataset.from_tensor_slices((X_train, Y_train))
            dataset = dataset.shuffle(len(X_train)).batch(batch_size)  # Shuffle and batch the data

            for X_batch, Y_batch in dataset:
                with tf.GradientTape() as tape:
                    Y_pred = model(X_batch, training=True)
                    loss = loss_with_regularization(Y_batch, Y_pred, model, lambda_reg=0.01)
                gradients = tape.gradient(loss, model.trainable_variables)
                model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        # Train model
        for epoch in range(200):
            train_step(np.float32(X_scaled), np.float32(Y_scaled.reshape(-1, 1)))

        ensemble_models.append(model)
    return ensemble_models

def RE_model_train_itr(X_scaled, Y_scaled):
    
    # Train an ensemble of neural networks with weight regularization
    num_ensembles = 2
    batch_size=max(5, int(X_scaled.shape[0]/10))
    ensemble_models = []

    for i in range(num_ensembles):
        model = RegularizedModel_itr()
        model.compile(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01))

        # Save initial weights
        model.save_initial_weights()

        # Custom training loop to include weight regularization and batch training
        def train_step(X_train, Y_train):
            dataset = tf.data.Dataset.from_tensor_slices((X_train, Y_train))
            dataset = dataset.shuffle(len(X_train)).batch(batch_size)  # Shuffle and batch the data

            for X_batch, Y_batch in dataset:
                with tf.GradientTape() as tape:
                    Y_pred = model(X_batch, training=True)
                    loss = loss_with_regularization(Y_batch, Y_pred, model, lambda_reg=0.01)
                gradients = tape.gradient(loss, model.trainable_variables)
                model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        # Train model
        for epoch in range(50):
            train_step(np.float32(X_scaled), np.float32(Y_scaled.reshape(-1, 1)))

        ensemble_models.append(model)
    return ensemble_models

def RE_model_predict(ensemble_models, X_pred_scaled):
    # Monte Carlo Sampling from Ensemble
    def ensemble_predictions(models, X_input):
        preds = np.array([model.predict(X_input, verbose=0) for model in models])
        mu_samples = preds[:, :, 0]  # Mean predictions
        return mu_samples

    mu_samples = ensemble_predictions(ensemble_models, X_pred_scaled)
    # Compute mean prediction and total uncertainty
    mu_pred_scaled = mu_samples.mean(axis=0)
    # Compute epistemic uncertainty
    epistemic_uncertainty_scaled = mu_samples.std(axis=0)  # Standard deviation across ensemble predictions
    return mu_pred_scaled, epistemic_uncertainty_scaled


def upper_confidence_bound(Y_mean, Y_std, kappa=2.0):
    """ Computes UCB acquisition function. """
    return Y_mean + kappa * Y_std

def lower_confidence_bound(Y_mean, Y_std, kappa=2.0):
    """ Computes LCB acquisition function. """
    return Y_mean - kappa * Y_std

def find_max_ucb(Y_mean_Bayesian, Y_std_Bayesian, resolution, x_low=0.0, x_high=11**4-1, kappa=2.0):
    """
    Returns:
    - X_best: The best candidate maximizing UCB
    """
    
    best_x = [-np.inf for i in range(resolution)]
    #best_ucb = [-np.inf for i in range(resolution)]  # Start with very low UCB
    
    best_x_lower = [-np.inf for i in range(resolution)]
    #best_lcb = [np.inf for i in range(resolution)]
    
    bounds = [(i*(x_high-x_low)/resolution, (i+1)*(x_high-x_low)/resolution) for i in range(resolution)]
    
    for idx in range(resolution):
            
        ucb_values = upper_confidence_bound(Y_mean_Bayesian[int(bounds[idx][0]):int(bounds[idx][1])], Y_std_Bayesian[int(bounds[idx][0]):int(bounds[idx][1])], kappa)
        best_x[idx] = np.argmax(ucb_values) + int(idx*(x_high-x_low)/resolution)
    
        lcb_values = lower_confidence_bound(Y_mean_Bayesian[int(bounds[idx][0]):int(bounds[idx][1])], Y_std_Bayesian[int(bounds[idx][0]):int(bounds[idx][1])], kappa)
        best_x_lower[idx] = np.argmin(lcb_values) + int(idx*(x_high-x_low)/resolution)

    return best_x, best_x_lower


def Taguchi_Bayesian_RE(X_train_idx, N_Bayesian, tmp_N):
    
    for _ in range(N_Bayesian):
        
        X_Bayesian_idx = []
        
        RE = RE_model_train_itr(X_pred_scaled[X_train_idx], Y_mean_scaled[X_train_idx])
        Y_mean_Bayesian, Y_std_Bayesian = RE_model_predict(RE, X_pred_scaled)
        
        best_X, best_X_lower = find_max_ucb(Y_mean_Bayesian, Y_std_Bayesian, tmp_N)
        #print(f"\nBest X maximizing UCB: {best_X}")
        #print(f"\nBest X minimizing LCB: {best_X_lower}")

        X_Bayesian_idx += [int(np.random.choice(np.array(best_X+best_X_lower).ravel(), 1, replace=False))]
        #print(X_Bayesian_idx)
        X_train_idx += X_Bayesian_idx
    
    RE = RE_model_train(X_pred_scaled[X_train_idx], Y_mean_scaled[X_train_idx])
    
    return RE, X_train_idx

def generate_full_factorial_matrix():
    """Generate the full factorial matrix for 4 factors with 3 levels."""
    levels = [1, 2, 3]  # 3 levels
    full_matrix = np.array(np.meshgrid(levels, levels, levels, levels)).T.reshape(-1, 4)
    return full_matrix

# Define standard Taguchi arrays for 9, 27, and 81 rows
L9_array = np.array([
    [1, 1, 1, 1],
    [1, 1, 2, 2],
    [1, 1, 3, 3],
    [2, 2, 1, 2],
    [2, 2, 2, 3],
    [2, 2, 3, 1],
    [3, 3, 1, 3],
    [3, 3, 2, 1],
    [3, 3, 3, 2]
])

L27_array = np.array([
    [1, 1, 1, 1],
    [1, 1, 2, 2],
    [1, 1, 3, 3],
    [1, 2, 1, 2],
    [1, 2, 2, 3],
    [1, 2, 3, 1],
    [1, 3, 1, 3],
    [1, 3, 2, 1],
    [1, 3, 3, 2],
    [2, 1, 1, 2],
    [2, 1, 2, 3],
    [2, 1, 3, 1],
    [2, 2, 1, 3],
    [2, 2, 2, 1],
    [2, 2, 3, 2],
    [2, 3, 1, 1],
    [2, 3, 2, 2],
    [2, 3, 3, 3],
    [3, 1, 1, 3],
    [3, 1, 2, 1],
    [3, 1, 3, 2],
    [3, 2, 1, 1],
    [3, 2, 2, 2],
    [3, 2, 3, 3],
    [3, 3, 1, 2],
    [3, 3, 2, 3],
    [3, 3, 3, 1]
])

# Define full factorial array for 81 combinations
L81_array = generate_full_factorial_matrix()

def get_complementary_array(A, B):
    """
    Given two arrays A and B, where B contains rows randomly selected from A,
    this function returns array C which is the complement of B in A (i.e., rows in A but not in B).
    
    Parameters:
    - A: The full array with N rows
    - B: The array with M rows randomly selected from A
    
    Returns:
    - C: The complementary array of B in A
    """
    # Convert A and B to numpy arrays (if they are not already)
    A = np.array(A)
    B = np.array(B)
    
    # Find rows in A that are not in B
    C = np.array([row for row in A if not any(np.array_equal(row, b) for b in B)])
    
    return C

L27_9 = get_complementary_array(L27_array, L9_array)
L81_27 = get_complementary_array(L81_array, L27_array)

# # Set random seed for reproducibility
# np.random.seed(v_seed)

def select_random_rows(A, M):
    """
    Randomly selects M rows from the array A (which has N rows).

    Parameters:
    - A: The array from which rows will be selected (shape: N x n)
    - M: The number of rows to randomly select

    Returns:
    - Selected rows from A as a new array.
    """
    # Set random seed for reproducibility
    np.random.seed(v_seed)
    
    # Randomly select M indices from A
    indices = np.random.choice(A.shape[0], size=M, replace=False)
    
    # Use the indices to select rows from A
    selected_rows = A[indices]
    
    return selected_rows

def generate_taguchi_array(rows):
    """Generate Taguchi array for given number of rows smaller than or equal to full factorial matrix."""

    # Select the base array depending on the row size
    if rows == 9:
        base_array = L9_array
    elif rows == 27:
        base_array = L27_array
    elif rows == 81:
        base_array = L81_array
    elif rows > 81:
        print(f"Standard arrays for {rows} rows are not available. Generating L81 array.")
        base_array = L81_array
    else:
        print(f"Standard arrays for {rows} rows are not available. Generating custom array.")
        if rows < 9:
            base_array = select_random_rows(L9_array, rows)
        if rows > 9 and rows < 27:
            tmp_array = select_random_rows(L27_9, rows-9)
            base_array = np.vstack((L9_array, tmp_array))
        if rows > 27 and rows < 81:
            tmp_array = select_random_rows(L81_27, rows-27)
            base_array = np.vstack((L27_array, tmp_array))

    return base_array


N_Taguchi=27
X_train_scaled = (generate_taguchi_array(N_Taguchi) - 2) * np.max(X_scaled)
X_train_idx = []
for X_row in X_train_scaled:
    for idx in X_pred_idx:
        if abs(list(X_row)[0]-list(X_pred_scaled[idx])[0]) < 1e-6 and abs(list(X_row)[1]-list(X_pred_scaled[idx])[1]) < 1e-6 and abs(list(X_row)[2]-list(X_pred_scaled[idx])[2]) < 1e-6 and abs(list(X_row)[3]-list(X_pred_scaled[idx])[3]) < 1e-6:
            X_train_idx.append(idx)
            break
#print(X_train_idx)
#print(np.shape(X_train_idx))
N_Bayesian_list0 = [3,9,18,27,36,45,54,63,72,81,90,99,108,117,126,135]
N_Bayesian_list1 = list(np.array(N_Bayesian_list0)[np.array(N_Bayesian_list0)>N_Taguchi] - N_Taguchi)
N_Bayesian_list = [N_Bayesian_list1[0]] + list(np.array(N_Bayesian_list1[1:]) - np.array(N_Bayesian_list1[:-1]))
np.random.seed(v_seed)
tmp_N = N_Taguchi
for alter_idx, N_Bayesian in enumerate(N_Bayesian_list):
    tmp_N += N_Bayesian
    print(tmp_N)
    #np.random.seed(v_seed)
    #print(len(X_train_idx))
    if alter_idx%2==0:
    #if alter_idx%2==1:
        X_train_idx += list(np.random.choice(np.delete(np.arange(11**4), np.array(X_train_idx), axis=0), N_Bayesian, replace=False))
        #print(len(X_train_idx))
        X_train_scaled = X_pred_scaled[X_train_idx]
        Y_train_scaled, _ = RE_model_predict(RE_Ground, X_train_scaled)
        RE_Random = RE_model_train(X_train_scaled, Y_train_scaled)
        model_Taguchi27_alternativeRandomBayes_N135 += [RE_Random]
    else:
        RE, X_train_idx = Taguchi_Bayesian_RE(X_train_idx, N_Bayesian, tmp_N)
        model_Taguchi27_alternativeRandomBayes_N135 += [RE]

import pickle
pickle.dump(model_Taguchi27_alternativeRandomBayes_N135, open('model_Taguchi27_alternativeRandomBayes_N135.pkl','wb'))
#model_Taguchi27_alternativeRandomBayes_N135 = pickle.load(open('model_Taguchi27_alternativeRandomBayes_N135.pkl','rb'))
