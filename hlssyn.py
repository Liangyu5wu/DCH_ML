import h5py
import numpy as np
import tensorflow as tf
from tensorflow.keras import models
from tensorflow.keras.models import load_model
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.metrics import MeanAbsoluteError
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from qkeras import QDense, QActivation, quantized_bits, quantized_relu
import hls4ml

model = load_model("10_5_0.6_pruned_500_dense_8_32_8_lr=3e-4.h5",
                   custom_objects={'QDense': QDense,
                                   'QActivation': QActivation,
                                   'quantized_bits': quantized_bits,
                                   'quantized_relu': quantized_relu})
config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vitis')
print("-----------------------------------")
print("Configuration")
print(config)
print("-----------------------------------")
config['Model']['Strategy']= 'Latency'
# config['Model']['Strategy']= 'Resource'
hls_model = hls4ml.converters.create_config(backend='Vitis')
hls_model['HLSConfig'] = config  #print this!
hls_model['KerasModel'] = model
hls_model['ClockPeriod'] = 5
hls_model['OutputDir'] = 'TEST_HLS_dnn_8_32_8_qat_latency_5ns_name_xcu250'
hls_model['IOType'] = 'io_parallel'
# hls_model['IOType'] = 'io_stream'
# hls_model['Part'] = 'xcvu9p-flga2104-2-e'
hls_model['Part'] = 'xcu250-figd2104-2L-e'
hls_model_compile = hls4ml.converters.keras_to_hls(hls_model)
hls_model_compile.compile()
#no DSP manu.
hls_model_compile.build(csim=True, vsynth=True, export=True)
# hls4ml.utils.plot_model(hls_model, show_shapes=True, show_precision=True)
# hls4ml.utils.fetch_example_list()
# hls4ml.report.read_vivado_report('my-hls-test')