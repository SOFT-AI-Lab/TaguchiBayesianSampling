####################################################################
## Landscape Reconstruction via Bayesian Sampling
####################################################################

v_seed = 42 # Random Seed

model_Bayesian_Random27_dynamicsNresolution = []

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
        #print(len(X_Bayesian_idx))
        X_train_idx += X_Bayesian_idx
    
    RE = RE_model_train(X_pred_scaled[X_train_idx], Y_mean_scaled[X_train_idx])
    
    return RE, X_train_idx


N_Taguchi=27
np.random.seed(v_seed)
X_train_idx = list(np.random.choice(np.arange(11**4), N_Taguchi, replace=False))
N_Bayesian_list0 = [3,9,18,27,36,45,54,63,72,81,90,99,108,117,126,135]
N_Bayesian_list1 = list(np.array(N_Bayesian_list0)[np.array(N_Bayesian_list0)>N_Taguchi] - N_Taguchi)
N_Bayesian_list = [N_Bayesian_list1[0]] + list(np.array(N_Bayesian_list1[1:]) - np.array(N_Bayesian_list1[:-1]))
np.random.seed(v_seed)
tmp_N = N_Taguchi
for N_Bayesian in N_Bayesian_list:
    tmp_N += N_Bayesian
    print(tmp_N)
    RE, X_train_idx = Taguchi_Bayesian_RE(X_train_idx, N_Bayesian, tmp_N)
    #print(len(X_train_idx))
    model_Bayesian_Random27_dynamicsNresolution += [RE]

import pickle
pickle.dump(model_Bayesian_Random27_dynamicsNresolution, open('model_Bayesian_Random27_dynamicsNresolution.pkl','wb'))
#model_Bayesian_Random27_dynamicsNresolution = pickle.load(open('model_Bayesian_Random27_dynamicsNresolution.pkl','rb'))
