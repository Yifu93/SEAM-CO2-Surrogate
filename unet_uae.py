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

        self.ln1_1 = LayerNormalization(epsilon=1e-6)
        self.ln1_2 = LayerNormalization(epsilon=1e-6)
        self.mha1 = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn1 = tf.keras.Sequential([Dense(ff_dim, activation="gelu"), Dense(embed_dim)])

        self.ln2_1 = LayerNormalization(epsilon=1e-6)
        self.ln2_2 = LayerNormalization(epsilon=1e-6)
        self.mha2 = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn2 = tf.keras.Sequential([Dense(ff_dim, activation="gelu"), Dense(embed_dim)])

        self.positional_encoding = None

    def build(self, input_shape):
        _, D, H, W, C = input_shape
        if C != self.embed_dim:
            raise ValueError(f"Input channels ({C}) must match embed_dim ({self.embed_dim}).")

        self.positional_encoding = self.add_weight(
            shape=(1, D, H, W, C),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
            name="positional_encoding"
        )

        super().build(input_shape)

    def call(self, inputs):
        b = tf.shape(inputs)[0]
        D, H, W, C = inputs.shape[1:]

        x = inputs + self.positional_encoding

        x = tf.reshape(x, [b, D * H * W, C])

        x_norm = self.ln1_1(x)
        attn = self.mha1(x_norm, x_norm)
        x = x + attn

        x_norm = self.ln1_2(x)
        ffn_out = self.ffn1(x_norm)
        x = x + ffn_out
        
        x_norm = self.ln2_1(x)
        attn = self.mha2(x_norm, x_norm)
        x = x + attn

        x_norm = self.ln2_2(x)
        ffn_out = self.ffn2(x_norm)
        x = x + ffn_out

        x = tf.reshape(x, [b, D, H, W, C])

        return x