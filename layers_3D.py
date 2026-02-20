from keras import backend as K
from keras.layers import Layer, Add, InputSpec, Multiply
from keras.layers.core import Activation
from keras.layers.convolutional import Conv3D, UpSampling3D
from keras.layers import BatchNormalization, TimeDistributed, Reshape, RepeatVector
from keras import regularizers
from tensorflow.keras.layers import ZeroPadding3D
import tensorflow as tf
reg_weights = 0.001

def res_conv(nb_filter, depth, height, width):
    def _res_func(x):
        a = Conv3D(nb_filter, (depth, height, width), padding='same', kernel_regularizer=regularizers.l2(reg_weights))(x)
        a = BatchNormalization()(a)
        a = Activation("relu")(a)
        a = Conv3D(nb_filter, (depth, height, width), padding='same', kernel_regularizer=regularizers.l2(reg_weights))(a)
        a = BatchNormalization()(a)
        
        identity = Conv3D(nb_filter, (1, 1, 1), padding='same', kernel_regularizer=regularizers.l2(reg_weights))(x)
        identity = BatchNormalization()(identity)
        return Add()([identity, a])

    return _res_func

def time_res_conv(nb_filter, depth, height, width):
    def _res_func(x):
        a = TimeDistributed(Conv3D(nb_filter, (depth, height, width), padding='same', kernel_regularizer=regularizers.l2(reg_weights)))(x)
        a = TimeDistributed(BatchNormalization())(a)
        a = TimeDistributed(Activation("relu"))(a)
        a = TimeDistributed(Conv3D(nb_filter, (depth, height, width), padding='same', kernel_regularizer=regularizers.l2(reg_weights)))(a)
        a = TimeDistributed(BatchNormalization())(a)
        
        identity = TimeDistributed(Conv3D(nb_filter, (1, 1, 1), padding='same', kernel_regularizer=regularizers.l2(reg_weights)))(x)
        identity = TimeDistributed(BatchNormalization())(identity)
        return Add()([identity, a])

    return _res_func

def time_gating_signal(out_size, activation="relu"):
    def _gating_signal(x):
        x = TimeDistributed(Conv3D(out_size, (1, 1, 1), padding='same'))(x)
        x = TimeDistributed(BatchNormalization())(x)
        x = TimeDistributed(Activation(activation))(x)
        return x
    
    return _gating_signal

def time_attention_block(nb_filter, stride=(2, 2, 2)):
    def _attention(x, gating):       
        theta_x        = TimeDistributed(Conv3D(nb_filter, (2, 2, 2), strides=stride, padding='same'))(x)       
        phi_g          = TimeDistributed(Conv3D(nb_filter, (1, 1, 1), padding='same'))(gating)      
        concatenate_xg = TimeDistributed(Add())([phi_g, theta_x])
        activation_xg  = TimeDistributed(Activation('relu'))(concatenate_xg)   
        psi            = TimeDistributed(Conv3D(1, (1, 1, 1), padding='same'))(activation_xg)
        sigmoid_xg     = TimeDistributed(Activation('sigmoid'))(psi)    
        upsample_psi   = TimeDistributed(UpSampling3D(size=stride))(sigmoid_xg)
        y              = TimeDistributed(Multiply())([upsample_psi, x])
        result         = TimeDistributed(Conv3D(nb_filter, (1, 1, 1), padding = 'same'))(y)
        result_bn      = TimeDistributed(BatchNormalization())(result) 
        return result_bn
    
    return _attention
       
class RepeatConv(Layer):
    def __init__(self, n, **kwargs):
        super(RepeatConv, self).__init__(**kwargs)
        self.n = n
        self.input_spec = InputSpec(ndim=5)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.n, input_shape[1], input_shape[2], input_shape[3], input_shape[4])

    def call(self, inputs):        
        x = K.expand_dims(inputs, 1)
        pattern = tf.stack([1, self.n, 1, 1, 1, 1])
        return K.tile(x, pattern)

    def get_config(self):
        config = {'n': self.n}
        base_config = super(RepeatConv, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))