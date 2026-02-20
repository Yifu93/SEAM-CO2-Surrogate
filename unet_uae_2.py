import numpy as np
from layers_3D import *
from keras import backend as K
from keras.layers import Input, Flatten, Dense, Lambda, Reshape, concatenate, TimeDistributed, RepeatVector, ConvLSTM3D, MaxPooling3D
from keras.models import Model
import tensorflow as tf
from tensorflow.keras.layers import Layer, MultiHeadAttention, LayerNormalization

def create_vae(input_shape, depth):  
    input = Input(shape=input_shape, name='image')
    enc1 = res_conv(16, 3, 3, 3)(input)
    time_enc1 = RepeatConv(depth)(enc1)
    enc1 = MaxPooling3D(pool_size = (2, 2, 2))(enc1)    
    
    enc2 = res_conv(32, 3, 3, 3)(enc1)
    time_enc2 = RepeatConv(depth)(enc2) 
    
    enc3 = res_conv(32, 3, 3, 3)(enc2)
    time_enc3 = RepeatConv(depth)(enc3) 
    enc3 = MaxPooling3D(pool_size = (2, 2, 2))(enc3)  
    
    enc4 = res_conv(64, 3, 3, 3)(enc3)
    time_enc4 = RepeatConv(depth)(enc4)
    enc4 = MaxPooling3D(pool_size = (2, 2, 2))(enc4) 
    
    encoder_layer1 = TransformerEncoder3D(embed_dim=64, num_heads=4, ff_dim=64)
    enc4 = encoder_layer1(enc4)

    x    = RepeatConv(depth)(enc4)
    dec4 = ConvLSTM3D(64, (3, 3, 3), strides=(1, 1, 1), padding = 'same', activation='relu', return_sequences = True)(x)
    
    gating4 = time_gating_signal(64)(dec4)
    att4    = time_attention_block(64)(time_enc4, gating4)
    dec4    = TimeDistributed(UpSampling3D(size=(2, 2, 2)))(dec4)
    merge4  = concatenate([dec4, att4], axis = -1)   
    dec3    = time_res_conv(64, 3, 3, 3)(merge4)  
    
    gating3 = time_gating_signal(32)(dec3)
    att3    = time_attention_block(32)(time_enc3, gating3)
    dec3    = TimeDistributed(UpSampling3D(size=(2, 2, 2)))(dec3)
    merge3  = concatenate([dec3, att3], axis = -1)   
    dec2    = time_res_conv(32, 3, 3, 3)(merge3)  
    
    gating2 = time_gating_signal(32)(dec2)
    att2    = time_attention_block(32, stride=(1, 1, 1))(time_enc2, gating2)
    merge2  = concatenate([dec2, att2], axis = -1)   
    dec1    = time_res_conv(32, 3, 3, 3)(merge2)
    
    gating1 = time_gating_signal(16)(dec1)
    att1    = time_attention_block(16)(time_enc1, gating1)
    dec1    = TimeDistributed(UpSampling3D(size=(2, 2, 2)))(dec1)
    merge1  = concatenate([dec1, att1], axis = -1)  
    dec0    = time_res_conv(16, 3, 3, 3)(merge1)
    
    output  = TimeDistributed(Conv3D(1, (3, 3, 3), padding='same'))(dec0)
    output  = TimeDistributed(BatchNormalization())(output)
    output  = TimeDistributed(Activation("relu"))(output) 
    
    full_model = Model(input, output)
    return full_model
        
class TransformerEncoder3D(Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, **kwargs):
        super(TransformerEncoder3D, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.mha = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn = tf.keras.Sequential([Dense(ff_dim, activation="gelu"), Dense(embed_dim)])
        self.layer_norm1 = LayerNormalization(epsilon=1e-6)
        self.layer_norm2 = LayerNormalization(epsilon=1e-6)
        self.positional_encoding = None

    def build(self, input_shape):
        _, depth, height, width, channels = input_shape
        if channels != self.embed_dim:
            raise ValueError(f"Input channels ({channels}) must match embed_dim ({self.embed_dim}).")

        self.positional_encoding = self.add_weight(shape=(1, depth, height, width, channels), initializer="zeros", trainable=True, name="positional_encoding")
        super(TransformerEncoder3D, self).build(input_shape)

    def call(self, inputs):    
        batch_size = tf.shape(inputs)[0]
        depth, height, width, channels = inputs.shape[1:] 
        inputs_with_position = inputs + self.positional_encoding         
        inputs_flat = tf.reshape(inputs_with_position, [batch_size, depth * height * width, channels])
        
        # Multi-head attention
        attention_normed_1 = self.layer_norm1(inputs_flat)
        attention_output_1 = self.mha(attention_normed_1, attention_normed_1, attention_normed_1)
        out1 = inputs_flat + attention_output_1      
        # Feed-forward network
        ffn_normed_1 = self.layer_norm2(out1)
        ffn_output_1 = self.ffn(ffn_normed_1)
        outputs_flat_1 = out1 + ffn_output_1
        
        # Multi-head attention
        attention_normed_2 = self.layer_norm1(outputs_flat_1)
        attention_output_2 = self.mha(attention_normed_2, attention_normed_2, attention_normed_2)
        out2 = outputs_flat_1 + attention_output_2      
        # Feed-forward network
        ffn_normed_2 = self.layer_norm2(out2)
        ffn_output_2 = self.ffn(ffn_normed_2)
        outputs_flat_2 = out2 + ffn_output_2
        
        outputs = tf.reshape(outputs_flat_2, [batch_size, depth, height, width, channels])
        return outputs