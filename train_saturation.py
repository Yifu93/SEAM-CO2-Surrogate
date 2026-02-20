import numpy as np
import h5py
import unet_uae_2 as vae_util
import os
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
from tensorflow import keras
from keras import backend as K
from keras.layers import Input, Flatten, Dense, Lambda, Reshape, concatenate, TimeDistributed, RepeatVector, ConvLSTM3D
from keras.models import Model
from tensorflow.keras.optimizers import Adam
from keras.layers.convolutional import Conv3D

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
    
logk_max = np.log(1e4)
phi_max  = 0.4

data_dir = '/Flow_Data_2/'
# load flow training data
simulation_data = os.path.join(data_dir, 'Saturation_Training.h5')
sat_t = load_data(simulation_data, ['saturation'])
sat_t = np.array(sat_t)
sat_t = sat_t[0, ...]
sat_t = sat_t[0 : 1000, ...]
print('sat_t shape is ', sat_t.shape)
print('sat_t max is ', np.max(sat_t))
print('sat_t min is ', np.min(sat_t))
sat_t[sat_t < 0.01] = 0.0
sat_t[sat_t > 0.7]  = 0.7

logk = load_data('/Flow_Data_2/Log_Permeability_Training.h5', ['logk'])
logk = np.array(logk)
logk = logk.reshape(4000, 48, 48, 48)
logk = logk[0 : 1000, ...]
print('logk max is ', np.max(logk))
print('logk min is ', np.min(logk))
logk = logk / logk_max
print('logk max is ', np.max(logk))
print('logk min is ', np.min(logk))

logk_v = load_data('/Flow_Data_2/Log_Permeability_Validation.h5', ['logk'])
logk_v = np.array(logk_v)
logk_v = logk_v.reshape(500, 48, 48, 48)
logk_v = logk_v / logk_max
print('logk_v max is ', np.max(logk_v))
print('logk_v min is ', np.min(logk_v))

phi = load_data('/Flow_Data_2/Poro_Training.h5', ['phi'])
phi = np.array(phi)
phi = phi.reshape(4000, 48, 48, 48)
phi = phi[0 : 1000, ...]
print('phi max is ', np.max(phi))
print('phi min is ', np.min(phi))
phi = phi / phi_max
print('phi max is ', np.max(phi))
print('phi min is ', np.min(phi))

phi_v = load_data('/Flow_Data_2/Poro_Validation.h5', ['phi'])
phi_v = np.array(phi_v)
phi_v = phi_v.reshape(500, 48, 48, 48)
phi_v = phi_v / phi_max
print('phi_v max is ', np.max(phi_v))
print('phi_v min is ', np.min(phi_v))

kvkh = load_data('/Flow_Data_2/Anisotropy_Training.h5', ['ratio'])
kvkh = np.array(kvkh)
kvkh = kvkh.reshape(4000, 48, 48, 48)
kvkh = kvkh[0 : 1000, ...]
print('kvkh max is ', np.max(kvkh))
print('kvkh min is ', np.min(kvkh))

kvkh_v = load_data('/Flow_Data_2/Anisotropy_Validation.h5', ['ratio'])
kvkh_v = np.array(kvkh_v)
kvkh_v = kvkh_v.reshape(500, 48, 48, 48)
print('kvkh_v max is ', np.max(kvkh_v))
print('kvkh_v min is ', np.min(kvkh_v))

# load testing data
simulation_data = os.path.join('/Flow_Data_2/', 'Saturation_Validation.h5')
sat_v = load_data(simulation_data, ['saturation'])
sat_v = np.array(sat_v)
sat_v = sat_v[0, ...]
print('sat_v shape is ', sat_v.shape)
print('sat_v max is ', np.max(sat_v))
print('sat_v min is ', np.min(sat_v))
sat_v[sat_v < 0.01] = 0.0
sat_v[sat_v > 0.7]  = 0.7

depth = 10
nr = logk.shape[0]
train_nr = 1000
test_nr  = 500

logk = logk[:, :, :, :, None]
phi  = phi[:, :, :, :, None]
kvkh = kvkh[:, :, :, :, None]

logk_v = logk_v[:, :, :, :, None]
phi_v  = phi_v[:, :, :, :, None]
kvkh_v = kvkh_v[:, :, :, :, None]

train_x = np.concatenate([logk, kvkh, phi], axis = -1)
train_y = sat_t
test_x  = np.concatenate([logk_v, kvkh_v, phi_v], axis = -1)
test_y  = sat_v
train_y = train_y[:, :, :, :, :, None]
test_y  = test_y[:, :, :, :, :, None]

print('train_x shape is ', train_x.shape)
print('train_y shape is ', train_y.shape)
print('test_x shape is ', test_x.shape)
print('test_y shape is ', test_y.shape)

input_shape = (48, 48, 48, 3)
vae_model = vae_util.create_vae(input_shape, depth)
vae_model.summary(line_length=150)

output_dir = 'saved_models_0/'
epochs = 300
batch_size = 4
    
def vae_loss(x, t_decoded):
    '''Total loss for the plain UAE'''
    return K.mean(reconstruction_loss(x, t_decoded))

def reconstruction_loss(x, t_decoded):
    '''Reconstruction loss for the plain UAE'''
    return K.sum((K.batch_flatten(x) - K.batch_flatten(t_decoded)) ** 2, axis=-1)

def relative_error(x, t_decoded):
    return K.mean(K.abs(x - t_decoded) / (x + 0.01))

opt = Adam(lr = 5e-4)
vae_model.compile(loss = vae_loss, optimizer = opt, metrics = [vae_loss, relative_error])

from keras.callbacks import ReduceLROnPlateau, ModelCheckpoint
lrScheduler = ReduceLROnPlateau(monitor = 'loss', factor = 0.5, patience = 10, cooldown = 1, verbose = 1, min_lr = 1e-7)
filePath = 'saved_models_0/saved-model-10steps-lr3e-4-saturation-detrend-hd-0-filter_16_32_32_64-mse-{epoch:03d}-{val_loss:.2f}.h5'
checkPoint = ModelCheckpoint(filePath, monitor = 'val_loss', verbose = 1, save_best_only = False, save_weights_only = True, mode = 'auto', period = 20)

callbacks_list = [lrScheduler, checkPoint]
history = vae_model.fit(train_x, train_y, batch_size = batch_size, epochs = epochs, verbose = 2, validation_data = (test_x, test_y), callbacks = callbacks_list)

import pickle    
with open('HISTORY-saturation_0.pkl', 'wb') as file_pi:
    pickle.dump(history.history, file_pi)