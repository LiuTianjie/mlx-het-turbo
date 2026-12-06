import numpy as np
import coremltools as ct
import coremltools.models.datatypes as datatypes
from coremltools.models import neural_network as nn

C_IN = 4096
C_HID = 12288

for s_ane in [1024, 1536]:
    for nbits in [16, 8]:
        input_features = [("x", datatypes.Array(1, C_IN, 1, s_ane))]
        output_features = [("y", datatypes.Array(1, C_IN, 1, s_ane))]
        builder = nn.NeuralNetworkBuilder(
            input_features, output_features, disable_rank5_shape_mapping=True
        )
        rng = np.random.default_rng(42)
        w_gate = rng.standard_normal((1, 1, C_IN, C_HID)).astype(np.float16) * 0.02
        w_up = rng.standard_normal((1, 1, C_IN, C_HID)).astype(np.float16) * 0.02
        w_down = rng.standard_normal((1, 1, C_HID, C_IN)).astype(np.float16) * 0.02

        builder.add_convolution(
            name="gate_proj", kernel_channels=C_IN, output_channels=C_HID,
            height=1, width=1, stride_height=1, stride_width=1,
            border_mode="valid", groups=1, W=w_gate, b=None, has_bias=False,
            input_name="x", output_name="gate_pre"
        )
        builder.add_activation(name="gate_sig", non_linearity="SIGMOID", input_name="gate_pre", output_name="gate_s")
        builder.add_elementwise(name="gate_silu", input_names=["gate_pre", "gate_s"], output_name="gate", mode="MULTIPLY")
        builder.add_convolution(
            name="up_proj", kernel_channels=C_IN, output_channels=C_HID,
            height=1, width=1, stride_height=1, stride_width=1,
            border_mode="valid", groups=1, W=w_up, b=None, has_bias=False,
            input_name="x", output_name="up"
        )
        builder.add_elementwise(name="swiglu", input_names=["gate", "up"], output_name="mid", mode="MULTIPLY")
        builder.add_convolution(
            name="down_proj", kernel_channels=C_HID, output_channels=C_IN,
            height=1, width=1, stride_height=1, stride_width=1,
            border_mode="valid", groups=1, W=w_down, b=None, has_bias=False,
            input_name="mid", output_name="y"
        )
        spec = builder.spec
        spec.specificationVersion = 4
        model = ct.models.MLModel(spec, skip_model_load=True)
        model_q = ct.models.neural_network.quantization_utils.quantize_weights(model, nbits=nbits)
        fname = f"ffn_ane_s{s_ane}_b{nbits}.mlmodel"
        model_q.save(fname)
        print(f"Saved {fname}")
