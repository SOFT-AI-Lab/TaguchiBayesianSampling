####################################################################
## Landscape Reconstruction via Latin Hypercube Sampling
####################################################################

v_seed = 42 # Random Seed

model_Latin_N135 = []

import numpy as np
import tensorflow as tf
import keras
from doe_lhs import lhs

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


N_Random_list = [3,9,18,27,36,45,54,63,72,81,90,99,108,117,126,135]
for N_Random in N_Random_list:
    print(N_Random)
    np.random.seed(v_seed)
    X_train_scaled = lhs(n=4,samples=N_Random, criterion='cm', iterations=10, random_state=v_seed) * np.max(X_pred_scaled) * 2 - np.max(X_pred_scaled)
    Y_train_scaled, _ = RE_model_predict(RE_Ground, X_train_scaled)
    RE_Random = RE_model_train(X_train_scaled, Y_train_scaled)
    model_Latin_N135 += [RE_Random]

import pickle
pickle.dump(model_Latin_N135, open('model_Latin_N135.pkl','wb'))
#model_Latin_N135 = pickle.load(open('model_Latin_N135.pkl','rb'))
