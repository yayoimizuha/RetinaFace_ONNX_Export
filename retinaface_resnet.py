import copy
from functools import partial

import torch
from torch.utils import model_zoo
from torchinfo import summary
from torch import manual_seed, rand, compile, inference_mode, save, ao, quantization, onnx
from os import environ, pathsep

from compare_onnx import load_and_process_images
from retinaface_quant_resnet_pytorch.retinaface import QuantRetinaFace, Output

torch.backends.quantized.engine = 'fbgemm'

environ["VSLANG"] = "1033"
environ["LIB"] += pathsep + r"C:\Users\tomokazu\AppData\Local\Programs\Python\Python312\libs"

exporter = partial(onnx.export, export_params=True, verbose=False, input_names=["input"], optimize=True,
                   output_names=["bbox", "confidence", "landmark"], opset_version=18,
                   dynamic_axes={"input": {0: "batch_size", 2: "height", 3: "width"},
                                 "bbox": {0: "batch_size", 1: "length"},
                                 "confidence": {0: "batch_size", 1: "length"},
                                 "landmark": {0: "batch_size", 1: "length"}, },
                   do_constant_folding=True)

modules_to_fuse = [
    ['body.conv1', 'body.bn1'],
    # layer1
    ['body.layer1.0.conv1', 'body.layer1.0.bn1'],
    ['body.layer1.0.conv2', 'body.layer1.0.bn2'],
    ['body.layer1.0.conv3', 'body.layer1.0.bn3'],
    ['body.layer1.0.downsample.0', 'body.layer1.0.downsample.1'],
    ['body.layer1.1.conv1', 'body.layer1.1.bn1'],
    ['body.layer1.1.conv2', 'body.layer1.1.bn2'],
    ['body.layer1.1.conv3', 'body.layer1.1.bn3'],
    ['body.layer1.2.conv1', 'body.layer1.2.bn1'],
    ['body.layer1.2.conv2', 'body.layer1.2.bn2'],
    ['body.layer1.2.conv3', 'body.layer1.2.bn3'],
    # layer2
    ['body.layer2.0.conv1', 'body.layer2.0.bn1'],
    ['body.layer2.0.conv2', 'body.layer2.0.bn2'],
    ['body.layer2.0.conv3', 'body.layer2.0.bn3'],
    ['body.layer2.0.downsample.0', 'body.layer2.0.downsample.1'],
    ['body.layer2.1.conv1', 'body.layer2.1.bn1'],
    ['body.layer2.1.conv2', 'body.layer2.1.bn2'],
    ['body.layer2.1.conv3', 'body.layer2.1.bn3'],
    ['body.layer2.2.conv1', 'body.layer2.2.bn1'],
    ['body.layer2.2.conv2', 'body.layer2.2.bn2'],
    ['body.layer2.2.conv3', 'body.layer2.2.bn3'],
    ['body.layer2.3.conv1', 'body.layer2.3.bn1'],
    ['body.layer2.3.conv2', 'body.layer2.3.bn2'],
    ['body.layer2.3.conv3', 'body.layer2.3.bn3'],
    # layer3
    ['body.layer3.0.conv1', 'body.layer3.0.bn1'],
    ['body.layer3.0.conv2', 'body.layer3.0.bn2'],
    ['body.layer3.0.conv3', 'body.layer3.0.bn3'],
    ['body.layer3.0.downsample.0', 'body.layer3.0.downsample.1'],
    ['body.layer3.1.conv1', 'body.layer3.1.bn1'],
    ['body.layer3.1.conv2', 'body.layer3.1.bn2'],
    ['body.layer3.1.conv3', 'body.layer3.1.bn3'],
    ['body.layer3.2.conv1', 'body.layer3.2.bn1'],
    ['body.layer3.2.conv2', 'body.layer3.2.bn2'],
    ['body.layer3.2.conv3', 'body.layer3.2.bn3'],
    ['body.layer3.3.conv1', 'body.layer3.3.bn1'],
    ['body.layer3.3.conv2', 'body.layer3.3.bn2'],
    ['body.layer3.3.conv3', 'body.layer3.3.bn3'],
    ['body.layer3.4.conv1', 'body.layer3.4.bn1'],
    ['body.layer3.4.conv2', 'body.layer3.4.bn2'],
    ['body.layer3.4.conv3', 'body.layer3.4.bn3'],
    ['body.layer3.5.conv1', 'body.layer3.5.bn1'],
    ['body.layer3.5.conv2', 'body.layer3.5.bn2'],
    ['body.layer3.5.conv3', 'body.layer3.5.bn3'],
    # layer4
    ['body.layer4.0.conv1', 'body.layer4.0.bn1'],
    ['body.layer4.0.conv2', 'body.layer4.0.bn2'],
    ['body.layer4.0.conv3', 'body.layer4.0.bn3'],
    ['body.layer4.0.downsample.0', 'body.layer4.0.downsample.1'],
    ['body.layer4.1.conv1', 'body.layer4.1.bn1'],
    ['body.layer4.1.conv2', 'body.layer4.1.bn2'],
    ['body.layer4.1.conv3', 'body.layer4.1.bn3'],
    ['body.layer4.2.conv1', 'body.layer4.2.bn1'],
    ['body.layer4.2.conv2', 'body.layer4.2.bn2'],
    ['body.layer4.2.conv3', 'body.layer4.2.bn3'],
    # fpn
    ['fpn.output1.0', 'fpn.output1.1'],
    ['fpn.output2.0', 'fpn.output2.1'],
    ['fpn.output3.0', 'fpn.output3.1'],
    ['fpn.merge1.0', 'fpn.merge1.1'],
    ['fpn.merge2.0', 'fpn.merge2.1'],
    # model.ssh1
    ['ssh1.conv3X3.0', 'ssh1.conv3X3.1'],
    ['ssh1.conv5X5_1.0', 'ssh1.conv5X5_1.1'],
    ['ssh1.conv5X5_2.0', 'ssh1.conv5X5_2.1'],
    ['ssh1.conv7X7_2.0', 'ssh1.conv7X7_2.1'],
    ['ssh1.conv7x7_3.0', 'ssh1.conv7x7_3.1'],
    # model.ssh2
    ['ssh2.conv3X3.0', 'ssh2.conv3X3.1'],
    ['ssh2.conv5X5_1.0', 'ssh2.conv5X5_1.1'],
    ['ssh2.conv5X5_2.0', 'ssh2.conv5X5_2.1'],
    ['ssh2.conv7X7_2.0', 'ssh2.conv7X7_2.1'],
    ['ssh2.conv7x7_3.0', 'ssh2.conv7x7_3.1'],
    # model.ssh3
    ['ssh3.conv3X3.0', 'ssh3.conv3X3.1'],
    ['ssh3.conv5X5_1.0', 'ssh3.conv5X5_1.1'],
    ['ssh3.conv5X5_2.0', 'ssh3.conv5X5_2.1'],
    ['ssh3.conv7X7_2.0', 'ssh3.conv7X7_2.1'],
    ['ssh3.conv7x7_3.0', 'ssh3.conv7x7_3.1']
]
dummy_input = torch.tensor(data=load_and_process_images(r"D:\helloproject-ai-data\blog_images\吉田姫杷"),
                           dtype=torch.float32)

state_dict = model_zoo.load_url(
    "https://github.com/ternaus/retinaface/releases/download/0.01/retinaface_resnet50_2020-07-20-f168fae3c.zip",
    map_location="cpu")

model = QuantRetinaFace()
model.load_state_dict(state_dict)

with inference_mode():
    model = QuantRetinaFace()
    model.load_state_dict(state_dict)
    model.eval()

    manual_seed(42)

    print(model)

    summary(model=model, input_data=dummy_input)
    exporter(model=model, args=(dummy_input,), f="onnx_dest/retinaface_resnet.onnx")

    resp_orig: Output = model(dummy_input)

    qmodel = copy.deepcopy(model)
    qmodel.qconfig = quantization.get_default_qconfig(backend="fbgemm")
    qmodel.eval()
    fused = quantization.fuse_modules(qmodel, modules_to_fuse)

    exporter(model=fused, args=(dummy_input,), f="onnx_dest/retinaface_resnet_fused.onnx")

    fp16_model = copy.deepcopy(fused)
    fp16_model = fp16_model.to(torch.float16)
    exporter(model=fp16_model, args=(dummy_input.to(torch.float16),), f="onnx_dest/retinaface_resnet_fused_fp16.onnx")

    quantization.prepare(fused, inplace=True)
    fused(dummy_input)
    q_fused = quantization.convert(fused, inplace=True)
    q_fused.eval()

    summary(model=q_fused, input_data=dummy_input)
    exporter(model=q_fused, args=(dummy_input,), f="onnx_dest/retinaface_resnet_fused_q8.onnx")

    resp_q: Output = q_fused(dummy_input)
    print(q_fused)
    save(q_fused.state_dict(), "quant.pth")
    print(f"{resp_orig.bbox=}")
    print(f"{resp_q.bbox=}")
    # print([v.shape for v in resp_q.__dict__.values()])
