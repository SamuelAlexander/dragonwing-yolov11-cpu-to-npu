#!/usr/bin/env python3
"""Gating experiment: can the QNN TFLite delegate load on GPU / HTP backends at all?

Run one combo at a time (pass its name as argv[1]) so a hard abort in one backend
doesn't take out the others. Quiet logging to keep output readable.
"""
import sys
import time
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

MODEL = "../models/yolov11n_det_qcs9075.tflite"
DELEGATE_LIB = "/usr/lib/libQnnTFLiteDelegate.so"

# The delegate only accepts numbers here; a word aborts the process. The values are the
# enums in /usr/include/QNN/TFLiteDelegate/QnnTFLiteDelegate.h (package qairt-headers):
# log_level 1 = errors only; gpu_precision 1 = fp32, 2 = fp16 (the default); htp_precision 1 = fp16.
COMBOS = {
    "gpu_fp32": {"backend_type": "gpu", "gpu_precision": "1", "log_level": "1"},
    "gpu_fp16": {"backend_type": "gpu", "gpu_precision": "2", "log_level": "1"},
    "htp_default": {"backend_type": "htp", "log_level": "1"},
    "htp_fp16": {"backend_type": "htp", "htp_precision": "1", "log_level": "1"},
}

name = sys.argv[1]
opts = COMBOS[name]
x = np.random.rand(1, 640, 640, 3).astype(np.float32)

print(f"--- {name}: {opts} ---", flush=True)
t0 = time.perf_counter()
delegate = load_delegate(DELEGATE_LIB, options=opts)
t_load = time.perf_counter() - t0
print(f"delegate object created in {t_load:.2f}s", flush=True)

interp = Interpreter(model_path=MODEL, experimental_delegates=[delegate])
interp.allocate_tensors()
print("tensors allocated (graph accepted by delegate)", flush=True)

inp = interp.get_input_details()[0]
t0 = time.perf_counter()
interp.set_tensor(inp["index"], x)
interp.invoke()
t_run = (time.perf_counter() - t0) * 1000
print(f"RESULT OK first_invoke={t_run:.1f}ms", flush=True)
