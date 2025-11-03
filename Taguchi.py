####################################################################
## Landscape Reconstruction via Taguchi Sampling
####################################################################

v_seed = 42 # Random Seed

model_Taguchi = []

import numpy as np
import tensorflow as tf
import keras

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



N_Taguchi_list = [3,9,18,27,36,45,54,63,72,81]
for N_Taguchi in N_Taguchi_list:
    print(N_Taguchi)
    #np.random.seed(v_seed)
    X_train_scaled = (generate_taguchi_array(N_Taguchi) - 2) * np.max(X_pred_scaled)
    X_train_idx = []
    for X_row in X_train_scaled:
        for idx in X_pred_idx:
            if abs(list(X_row)[0]-list(X_pred_scaled[idx])[0]) < 1e-6 and abs(list(X_row)[1]-list(X_pred_scaled[idx])[1]) < 1e-6 and abs(list(X_row)[2]-list(X_pred_scaled[idx])[2]) < 1e-6 and abs(list(X_row)[3]-list(X_pred_scaled[idx])[3]) < 1e-6:
                X_train_idx.append(idx)
                break
    #print(X_train_idx)
    #print(np.shape(X_train_idx))
    X_train_scaled = X_pred_scaled[X_train_idx]
    Y_train_scaled, _ = RE_model_predict(RE_Ground, X_train_scaled)
    RE_Random = RE_model_train(X_train_scaled, Y_train_scaled)
    model_Taguchi += [RE_Random]

import pickle
pickle.dump(model_Taguchi, open('model_Taguchi.pkl','wb'))
#model_Taguchi = pickle.load(open('model_Taguchi.pkl','rb'))
