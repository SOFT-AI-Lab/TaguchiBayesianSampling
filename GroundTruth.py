########################################################################################################################################
## Ground Truth Landscape
## For Landscape Reconstruction via different sampling methods, Please First Run This File GroundTruth.py.
########################################################################################################################################

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
import keras

columns = ["epsilon_end (%)", "curve_ID", "molding_ID", "mold_temperature(℃)", "hold_pressure(Mpa)", "injection_pressure (Mpa)", "injection_rate (cm3/s)"]

data = pd.read_csv('dataset.csv', delimiter=",", skiprows=1, names=columns, encoding='utf-8')
data1 = pd.read_csv('dataset.csv', delimiter=",", skiprows=1, names=columns, encoding='utf-8')

data1.pop('curve_ID')
data2 = data1.to_numpy(dtype=np.float32)
data_molding_id = data2[:,1].astype(np.int32)
data_mold = data2[:,2:6]
data_eplison_end = data2[:,0]

X_list = [[] for i in range(27)]
Y_list = [[] for i in range(27)]
for idx, mold_id in enumerate(data_molding_id):
    if X_list[mold_id-1] == []:
        for tmp in data_mold[idx]:
            X_list[mold_id-1].append(tmp)
    for ref_id in range(1,28):
        if mold_id == ref_id:
            Y_list[mold_id-1].append(data_eplison_end[idx])
X=np.float32(X_list)
Y=np.float32([np.mean(Y_list[i], axis=-1) for i in range(27)])

# Standardize X, Y
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
Y_scaled = scaler_Y.fit_transform(Y.reshape(-1, 1)).ravel()

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

@keras.saving.register_keras_serializable()
class RegularizedModel(tf.keras.Model):
    def __init__(self):
        super(RegularizedModel, self).__init__()
        #self.dense1 = tf.keras.layers.Dense(32, activation="relu")
        #self.dense2 = tf.keras.layers.Dense(32, activation="relu")
        self.dense1 = tf.keras.layers.Dense(512, activation="relu")
        self.dense2 = tf.keras.layers.Dense(512, activation="relu")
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
    batch_size=5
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
        for epoch in range(1000):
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

RE_Ground = RE_model_train(X_scaled, Y_scaled)

import pickle
pickle.dump(RE_Ground, open('RE_Ground.pkl','wb'))
#RE_Ground = pickle.load(open('RE_Ground.pkl','rb'))

import matplotlib.pyplot as plt

# Generate predictions
X_pred_mold_T = np.linspace(20, 80, 11)
X_pred_hold_P = np.linspace(20, 80, 11)
X_pred_inject_P = np.linspace(30, 70, 11)
X_pred_inject_R = np.linspace(24.858, 58.002, 11)
X_pred_mold_T_coord, X_pred_hold_P_coord, X_pred_inject_P_coord, X_pred_inject_R_coord = np.meshgrid(
    X_pred_mold_T, X_pred_hold_P, X_pred_inject_P, X_pred_inject_R, indexing='ij')
X_pred = np.concatenate((X_pred_mold_T_coord.ravel().reshape(-1,1), X_pred_hold_P_coord.ravel().reshape(-1,1), 
                         X_pred_inject_P_coord.ravel().reshape(-1,1), X_pred_inject_R_coord.ravel().reshape(-1,1)), axis=-1)
X_pred_scaled = scaler_X.transform(X_pred)

Y_mean_scaled, Y_std_scaled = RE_model_predict(RE_Ground, X_pred_scaled)

# Transform back to original scale
Y_mean = scaler_Y.inverse_transform(Y_mean_scaled.reshape(-1, 1)).ravel()
Y_std = Y_std_scaled * np.std(Y)  # Reverse std scaling

X_pred_idx = np.arange(11**4)

# Mean prediction
plt.plot(X_pred_idx.ravel(), Y_mean, label="Ground Truth Landscape", color='blue')
