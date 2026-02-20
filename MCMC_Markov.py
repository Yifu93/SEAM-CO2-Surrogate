import numpy as np
import h5py
import unet_uae_2 as transformer_s
import unet_uae_p as transformer_p
import os
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
from tensorflow import keras
from keras import backend as K
from keras.layers import Input, Flatten, Dense, Lambda, Reshape, concatenate, TimeDistributed, RepeatVector, ConvLSTM3D
from keras.models import Model
from keras.layers.convolutional import Conv3D
tf.config.optimizer.set_experimental_options({"layout_optimizer": False})

from Markov_chain import *
import random
from pca import PCA

# check tensorflow version
print("tensorflow version:", tf.__version__)
# check available gpu
gpus =  tf.config.list_physical_devices('GPU')
print("available gpus:", gpus)
# limit the gpu usage, prevent it from allocating all gpu memory for a simple model
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
# check number of cpus available
print("available cpus:", os.cpu_count())

def load_data(data_path, array_name_list):
    hf_r = h5py.File(data_path, 'r')
    result = []
    for name in array_name_list:
        result.append(np.array(hf_r.get(name)))
    hf_r.close()
    return result
    
nx, ny, nz = 48, 48, 25
nr  = 1000
dim = 820

k_max = np.log(1e4)
phi_max = 0.4

p_mean = np.load('/History_Matching_Data/P_mean.npy')
p_std  = np.load('/History_Matching_Data/P_std.npy')
# ======================================================================================================================
# ======================================================== Surrogate ===================================================
# ======================================================================================================================
O1_Cells = np.load('/HM_Data/O1_Cells.npy')
O2_Cells = np.load('/HM_Data/O2_Cells.npy')
O3_Cells = np.load('/HM_Data/O3_Cells.npy')

time_step_data_to_use = np.array([0, 1, 2, 3, 4])                                           

depth = 10 
input_shape = (48, 48, 48, 3)
# Pressure flow surrogate model
trans_unet_model_p = transformer_p.create_vae(input_shape, depth)
trans_unet_model_p.summary(line_length=150)
output_dir_p = '/Transformer/saved_models2/'
trans_unet_model_p.load_weights(output_dir_p + 'saved-model-10steps-lr3e-4-pressure-detrend-hd-0-filter_16_32_32_64-mse-300-64.90.h5')

# Saturation flow surrogate model
trans_unet_model_s = transformer_s.create_vae(input_shape, depth)
trans_unet_model_s.summary(line_length=150)
output_dir_s = '/Transformer/saved_models_2/'
trans_unet_model_s.load_weights(output_dir_s + 'saved-model-10steps-lr3e-4-saturation-detrend-hd-0-filter_16_32_32_64-mse-300-46.66.h5')

batch_size = 3 
# ======================================================================================================================
# ======================================================== PCA =========================================================
# ======================================================================================================================
multi_Gaussian = load_data('/HM_Data/Multi_Gaussian.h5', ['logk'])
multi_Gaussian = np.array(multi_Gaussian)
multi_Gaussian = multi_Gaussian[0, :, :, :, :]
print('multi_Gaussian shape is ', multi_Gaussian.shape)

pca_model = PCA(nc = nx * ny * nz, nr = nr, l = 1000)
pca_model.construct_pca(multi_Gaussian.reshape((nr, nx * ny * nz)).T)

def compute_surrogate_prediction(meta_parameters, pca_latent_variables):
    
    geomodel_permeability = np.full((batch_size, 48, 48, 48, 1), np.log(0.0001), dtype=np.float32)
    geomodel_porosity     = np.full((batch_size, 48, 48, 48, 1), 0.01, dtype=np.float32)
    geomodel_anisotropy   = np.full((batch_size, 48, 48, 48, 1), 0.1, dtype=np.float32)
    
    for i in range(batch_size):
        
        # Lower storage aquifer              
        lower_permeability = pca_latent_variables[i, :, :, :, :] * meta_parameters[1, i] + meta_parameters[0, i]                          
        lower_porosity     = lower_permeability * meta_parameters[2, i] + meta_parameters[3, i]
        
        lower_permeability = np.exp(lower_permeability)
        lower_permeability = np.clip(lower_permeability, 1e-3, 1e4)
        lower_permeability = np.log(lower_permeability)
        
        lower_porosity = np.clip(lower_porosity, 0.05, 0.4)     
        lower_ratio    = np.power(10, meta_parameters[4, i])
        
        geomodel_permeability[i, 23:, :, :, :] = lower_permeability
        geomodel_porosity[i, 23:, :, :, :]     = lower_porosity
        geomodel_anisotropy[i, 23:, :, :, :]   = lower_ratio
        
        # Middle storage aquifer
        geomodel_permeability[i, 12 : 18, :, :, :] = np.log(meta_parameters[5, i])
        geomodel_porosity[i, 12 : 18, :, :, :]     = 0.3
        
        # Upper storage aquifer
        geomodel_permeability[i, 0 : 6, :, :, :] = np.log(meta_parameters[6, i])
        geomodel_porosity[i, 0 : 6, :, :, :]     = 0.3
        
        # Fault 1
        geomodel_permeability[i, 0 : 12, :, 15 : 17, :] = np.log(np.power(10, meta_parameters[7, i]))
        geomodel_permeability[i, 12 :, :, 15 : 17, :]   = np.log(np.power(10, meta_parameters[8, i]))
        geomodel_porosity[i, :, :, 15 : 17, :]   = 0.2
        geomodel_anisotropy[i, :, :, 15 : 17, :] = 1.0
        
        # Fault 2
        geomodel_permeability[i, 0 : 12, :, 30 : 32, :] = np.log(np.power(10, meta_parameters[9, i]))
        geomodel_permeability[i, 12: , :, 30 : 32, :]   = np.log(np.power(10, meta_parameters[10, i]))
        geomodel_porosity[i, :, :, 30 : 32, :]   = 0.2
        geomodel_anisotropy[i, :, :, 30 : 32, :] = 1.0
    
    geomodel_permeability = geomodel_permeability / k_max
    geomodel_porosity     = geomodel_porosity / phi_max    
    
    input_x = np.concatenate([geomodel_permeability, geomodel_anisotropy, geomodel_porosity], axis = -1)
    
    pressure_predictions = trans_unet_model_p.predict(input_x)                     # Pressure surrogate prediction
    pressure_predictions = pressure_predictions[:, :, :, :, :, 0] * p_std + p_mean
    pressure_predictions = pressure_predictions[:, time_step_data_to_use, :, :, :] 
    
    saturation_predictions = trans_unet_model_s.predict(input_x)                   # Saturation surrogate prediction
    saturation_predictions = saturation_predictions[:, :, :, :, :, 0]
    saturation_predictions = saturation_predictions[:, time_step_data_to_use, :, :, :]
    saturation_predictions = np.clip(saturation_predictions, 0.02, 0.7)
    
    observation_saturation = np.zeros((batch_size, 3, 5, 37))
    observation_pressure   = np.zeros((batch_size, 3, 5, 37))
    
    for index in range(37):     
        for i in range(batch_size):         
            z_1, y_1, x_1 = O1_Cells[index, :]
            z_2, y_2, x_2 = O2_Cells[index, :]
            z_3, y_3, x_3 = O3_Cells[index, :]
            
            observation_saturation[i, 0, :, index] = saturation_predictions[i, :, z_1, y_1, x_1]
            observation_pressure[i, 0, :, index]   = pressure_predictions[i, :, z_1, y_1, x_1]
            
            observation_saturation[i, 1, :, index] = saturation_predictions[i, :, z_2, y_2, x_2]
            observation_pressure[i, 1, :, index]   = pressure_predictions[i, :, z_2, y_2, x_2]
            
            observation_saturation[i, 2, :, index] = saturation_predictions[i, :, z_3, y_3, x_3]
            observation_pressure[i, 2, :, index]   = pressure_predictions[i, :, z_3, y_3, x_3]
    
    observation_pressure /= 1e6  # Convert to MPa
    
    return observation_saturation, observation_pressure

def gelman_rubin_rhat(chains):
    """
    Computes the Gelman-Rubin R-hat statistic to check MCMC convergence.

    Parameters:
    chains (numpy.ndarray): A 3D NumPy array of shape (n_iterations, n_params, n_chains).

    Returns:
    numpy.ndarray: R-hat values for each parameter.
    """
    n_iterations, n_params, n_chains = chains.shape  # Shape is (1000000, 11, 3)

    # Compute mean across iterations for each chain
    chain_means = np.mean(chains, axis = 0)  # Shape: (11, 3)

    # Compute variance across iterations for each chain
    chain_vars = np.var(chains, axis = 0, ddof = 1)  # Shape: (11, 3)

    # Compute between-chain variance (B)
    B = (n_iterations / (n_chains - 1)) * np.sum((chain_means - np.mean(chain_means, axis=1, keepdims=True)) ** 2, axis = 1)  # Shape: (11,)

    # Compute within-chain variance (W)
    W = np.mean(chain_vars, axis = 1)  # Shape: (11,)

    # Compute estimated variance
    var_est = ((n_iterations - 1) / n_iterations) * W + (B / n_iterations)

    # Compute R-hat
    R_hat = np.sqrt(var_est / W)

    return R_hat

# ======================================================================================================================
# ======================================================== MCMC ========================================================
# ======================================================================================================================
max_iter = 250000             # maximum number of samples (for each chain)
m        = 3                  # number of chains
n_theta  = 11                 # number of inversion parameters
theta_labels = ["mean(logk)", "std(logk)", "d", "e", "kv/kh", "k_middle", "k_upper", "k_fault_1_lower_middle", "k_fault_1_middle_upper", "k_fault_2_lower_middle", "k_fault_2_middle_upper"]
accept_count = 0

true_pressure, true_saturation = load_true_simulation_data()
reshaped_noisy_pressure   = true_pressure.reshape((-1, 1))
reshaped_noisy_saturation = true_saturation.reshape((-1, 1))

reshaped_true_observation = np.concatenate([reshaped_noisy_saturation, reshaped_noisy_pressure], axis = 0)
isCheckConvergence = True
iter_num = 0

C_T = np.load('/HM_Data/C_T.npy')
inverse_C_T = np.linalg.inv(C_T)  

xi    = np.random.normal(0, 1,(dim, batch_size))
m_pca = pca_model.generate_pca_realization(xi, dim).T
m_pca = m_pca.reshape((batch_size, nz, ny, nx, 1))

thetaMin = np.array([4.0, 1.0, 0.02, 0.06, -1.3, 50.0,  50.0,  -1.0, -1.0, -1.0, -1.0])         # permissible range: min
thetaMax = np.array([6.0, 1.5, 0.04, 0.08, -0.7, 500.0, 500.0,  2.5,  2.5,  2.5,  2.5])         # permissible range: max

theta = np.random.uniform(thetaMin[:, None], thetaMax[:, None], (n_theta, batch_size))  # Batch initialization

thetaMin = np.broadcast_to(thetaMin[:, np.newaxis], theta.shape)
thetaMax = np.broadcast_to(thetaMax[:, np.newaxis], theta.shape)

proposal_std = (thetaMax - thetaMin) / 80.0                                                     # standard deviation for each parameter 
beta = 0.05 

def propose(proposal_mean): 

    proposed_parameters = np.random.normal(loc = proposal_mean, scale = proposal_std)

    mask = (proposed_parameters < thetaMin) | (proposed_parameters > thetaMax)

    while np.any(mask):  
        
        proposed_parameters[mask] = np.random.normal(loc = proposal_mean[mask], scale = proposal_std[mask])
        mask = (proposed_parameters < thetaMin) | (proposed_parameters > thetaMax)  

    return proposed_parameters

theta_chain = np.zeros((max_iter, n_theta, batch_size))
pca_chain   = np.zeros((max_iter, dim, batch_size))
is_accept   = np.zeros((max_iter, batch_size), dtype = bool)
n_proposed  = np.zeros((2, batch_size), dtype = int)
n_accepted  = np.zeros((2, batch_size), dtype = int)

likelihood_chain = np.zeros((max_iter, batch_size))

# Initial evaluation
observation_saturation, observation_pressure = compute_surrogate_prediction(theta, m_pca)
reshaped_prediction = np.concatenate([observation_saturation.reshape(batch_size, -1, 1), observation_pressure.reshape(batch_size, -1, 1)], axis = 1)

residual = reshaped_true_observation - reshaped_prediction
residual = residual.squeeze(-1)

loglikelihood  = -0.5 * np.einsum('bi,ij,bj->b', residual, inverse_C_T, residual)
theta_chain[0] = theta
pca_chain[0]   = xi

# Start MCMC loop
for iter_num in range(1, max_iter):
    
    print(f'Iteration number: {iter_num}', flush=True)
    
    # Stage 1: Propose new PCA latent variables
    n_proposed[0] += 1
    xk = np.random.normal(0, 1, (dim, batch_size))
    xi_proposed    = np.sqrt(1 - beta**2) * xi + beta * xk
    m_pca_proposed = pca_model.generate_pca_realization(xi_proposed, dim).T.reshape(batch_size, nz, nx, ny, 1)
    
    observation_saturation, observation_pressure = compute_surrogate_prediction(theta, m_pca_proposed)
    
    reshaped_prediction_proposed = np.concatenate([observation_saturation.reshape(batch_size, -1, 1), observation_pressure.reshape(batch_size, -1, 1)], axis = 1)
    
    residual = reshaped_true_observation - reshaped_prediction_proposed
    residual = residual.squeeze(-1)  

    loglikelihood_proposed = -0.5 * np.einsum('bi,ij,bj->b', residual, inverse_C_T, residual)
    accept_ratio           = loglikelihood_proposed - loglikelihood
    
    accept_mask    = np.log(np.random.random(batch_size)) <= accept_ratio
    n_accepted[0] += accept_mask
    
    xi[:, accept_mask]         = xi_proposed[:, accept_mask]
    m_pca[accept_mask]         = m_pca_proposed[accept_mask]
    loglikelihood[accept_mask] = loglikelihood_proposed[accept_mask]
    pca_chain[iter_num]        = xi
    
    # Stage 2: Propose new meta parameters
    n_proposed[1] += 1
    theta_proposed = propose(theta)
    
    observation_saturation, observation_pressure = compute_surrogate_prediction(theta_proposed, m_pca)
    
    reshaped_prediction_proposed = np.concatenate([observation_saturation.reshape(batch_size, -1, 1), observation_pressure.reshape(batch_size, -1, 1)], axis = 1)
    
    residual = reshaped_true_observation - reshaped_prediction_proposed
    residual = residual.squeeze(-1) 
    
    loglikelihood_proposed = -0.5 * np.einsum('bi,ij,bj->b', residual, inverse_C_T, residual)
    accept_ratio           = loglikelihood_proposed - loglikelihood
    
    accept_mask    = np.log(np.random.random(batch_size)) <= accept_ratio
    n_accepted[1] += accept_mask
    
    theta[:, accept_mask]      = theta_proposed[:, accept_mask]
    loglikelihood[accept_mask] = loglikelihood_proposed[accept_mask]
    theta_chain[iter_num]      = theta
    likelihood_chain[iter_num] = loglikelihood
    is_accept[iter_num]        = accept_mask
    
    if iter_num % 100 == 0:
        np.save('theta_chain.npy', theta_chain[: iter_num + 1])
        np.save('pca_chain.npy', pca_chain[: iter_num + 1]) 
        np.save('is_accept.npy', is_accept[: iter_num + 1])
        np.save('n_proposed.npy', n_proposed)
        np.save('n_accepted.npy', n_accepted)
        
        # Compute R-hat
        if iter_num > 5000:
            rhat_values = gelman_rubin_rhat(theta_chain[5000 : iter_num + 1])
            print("Gelman-Rubin R-hat values for each parameter:", rhat_values)
        
            if np.all(rhat_values < 1.1):
                print("Chains have converged!")
                break
            else:
                print("Chains have not converged. Continue running MCMC.")