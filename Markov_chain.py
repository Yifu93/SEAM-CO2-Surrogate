import numpy as np
import h5py
import math

time_step_data_to_use = np.array([0, 1, 2, 3, 4])                                          

def load_data(data_path, array_name_list):
    
    hf_r = h5py.File(data_path, 'r')
    result = []
    for name in array_name_list:
        result.append(np.array(hf_r.get(name)))
    hf_r.close()
    
    return result

def load_true_simulation_data():
    
    # Read noisy pressure
    true_pressure_dir = '/HM_Data/Observation_Pressure_1.h5'
    true_pressure = load_data(true_pressure_dir, ['pressure'])
    true_pressure = np.array(true_pressure)
    true_pressure = true_pressure.reshape(3, 10, 37)
    
    # Read noisy saturation
    true_saturation_dir = '/HM_Data/Observation_Saturation_1.h5'
    true_saturation = load_data(true_saturation_dir, ['saturation'])
    true_saturation = np.array(true_saturation)
    true_saturation = true_saturation.reshape(3, 10, 37)
      
    # Saturation at observation data
    true_saturation = true_saturation[:, time_step_data_to_use, :]  
    # Pressure at observation data
    true_pressure   = true_pressure[:, time_step_data_to_use, :]     
  
    return true_pressure, true_saturation