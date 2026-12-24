"""Make a short-segment copy of the HTDemucs ONNX graph, so it needs far less memory.

The export at https://huggingface.co/webnn/stem-separator is fixed to 336 STFT frames (7.8 s).
Every size in it follows from the frame count, so this rewrites those sizes for a smaller one.
The weights don't change: the new graph still points at htdemucs_fwd.onnx.data.

Usage (needs `pip install onnx numpy`, and both model files in the same folder):
    python shorten_model.py path/to/htdemucs_fwd.onnx 63 ../models/htdemucs_fwd_63.onnx

Use the same frame count with segmentLayout() in worker.js.
"""
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper

ORIGINAL_FRAMES = 336


def size_map(frames):
    # value = a * frames + b
    forms = [
        (1, 0),  # STFT frames
        (4, 0),  # time branch at the transformer
        (8, 0),  # frequency branch at the transformer (8 bands x frames)
        (1024, -84), (256, -21), (64, -5), (16, -1),  # waveform length after each stride-4 layer
        (1024, -82), (256, -19), (64, -3), (16, 1),  # ends of the decoder's crops (length + 2)
    ]
    return {a * ORIGINAL_FRAMES + b: a * frames + b for a, b in forms}


def main():
    source, frames, target = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    base_dir = os.path.dirname(os.path.abspath(source))
    sizes = size_map(frames)
    model = onnx.load(source, load_external_data=False)
    graph = model.graph

    for init in graph.initializer:
        if init.data_type == onnx.TensorProto.INT64:  # shapes, slice ends and index ranges
            values = numpy_helper.to_array(init, base_dir)
            if any(d in sizes for d in values.shape):
                assert np.array_equal(values, np.arange(values.size)), init.name
                values = np.arange(sizes[values.size], dtype=np.int64)
            else:
                flat = [sizes.get(int(v), int(v)) for v in values.ravel()]
                values = np.array(flat, dtype=np.int64).reshape(values.shape)
            init.CopyFrom(numpy_helper.from_array(values, init.name))
        elif any(d in sizes for d in init.dims):  # position tables, one row per time step
            values = numpy_helper.to_array(init, base_dir)
            assert [d in sizes for d in values.shape].index(True) == 0, init.name
            init.CopyFrom(numpy_helper.from_array(values[: sizes[values.shape[0]]].copy(), init.name))

    del graph.value_info[:]
    for value in [*graph.input, *graph.output]:
        for dim in value.type.tensor_type.shape.dim:
            dim.dim_value = sizes.get(dim.dim_value, dim.dim_value)
    onnx.save(model, target)


if __name__ == "__main__":
    main()
