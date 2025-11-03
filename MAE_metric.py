#######################################################################################
## Compute Mean Absolute Error (MAE) for Global Landscape / Local Extremum Prediction
#######################################################################################

import numpy as np
import tensorflow as tf
import keras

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

import pickle
model = pickle.load(open('./model_Taguchi.pkl','rb'))

## Compute MAE for Global Landscape Prediction
N_error = []
for RE_Random in model:
    Y_mean_scaled_Random, _ = RE_model_predict(RE_Random, X_pred_scaled)
    Y_mean_Random = scaler_Y.inverse_transform(Y_mean_scaled_Random.reshape(-1, 1)).ravel()
    N_error += [np.mean(np.abs(Y_mean_Random-Y_mean))]

import matplotlib.pyplot as plt
plt.plot(np.array([3,9,18,27,36,45,54,63,72,81]), np.array(N_error), label="Taguchi Sampling", color='blue')
plt.xlabel("Number of Samplings")
plt.ylabel("Mean Absolute Error of Elongation Prediction (%)")


## Compute MAE for Local Extremum Prediction
def subspace_extremum_accuracy(Y_RE, Y_Ground, N_sample):
    
    subspace_max_accuracy=0
    subspace_min_accuracy=0
    subspace_extremum_accuracy=0
    
    x_high=len(Y_Ground)
    x_low=0
    resolution=N_sample
    
    bounds = [(i*(x_high-x_low)/resolution, (i+1)*(x_high-x_low)/resolution) for i in range(resolution)]
    
    for idx in range(resolution):
        Y_max_RE = np.max(Y_RE[int(bounds[idx][0]):int(bounds[idx][1])])
        Y_max_Ground = np.max(Y_Ground[int(bounds[idx][0]):int(bounds[idx][1])])
        subspace_max_accuracy += np.abs(Y_max_RE-Y_max_Ground)
        
        Y_min_RE = np.min(Y_RE[int(bounds[idx][0]):int(bounds[idx][1])])
        Y_min_Ground = np.min(Y_Ground[int(bounds[idx][0]):int(bounds[idx][1])])
        subspace_min_accuracy += np.abs(Y_min_RE-Y_min_Ground)
    
    subspace_max_accuracy /= resolution
    subspace_min_accuracy /= resolution
    subspace_extremum_accuracy = (subspace_max_accuracy+subspace_min_accuracy)/2
    
    #return subspace_max_accuracy, subspace_min_accuracy, subspace_extremum_accuracy
    return subspace_extremum_accuracy

N_sample_list = [3,9,18,27,36,45,54,63,72,81]
N_error_extremum = []
for sample_idx, RE_Random in enumerate(model):
    N_sample = N_sample_list[sample_idx]
    Y_mean_scaled_Random, _ = RE_model_predict(RE_Random, X_pred_scaled)
    Y_mean_Random = scaler_Y.inverse_transform(Y_mean_scaled_Random.reshape(-1, 1)).ravel()
    N_error_extremum += [subspace_extremum_accuracy(Y_mean_Random, Y_mean, N_sample)]

plt.plot(np.array([3,9,18,27,36,45,54,63,72,81]), np.array(N_error_extremum), label="Taguchi Sampling", color='blue')
plt.xlabel("Number of Samplings")
plt.ylabel("Mean Absolute Error of Extremum Prediction (%)")
