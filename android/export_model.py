"""Export a locked context model for fixed-size, single-photo Android inference."""
import hashlib
import json
import re
from pathlib import Path

import onnx
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs/detail_review"
DEST = ROOT / "runs/android/assets"


def constant_positions(output, scale):
    # This model always uses 448px inputs. Evaluate the position grid once with
    # PyTorch's exact scale instead of delegating its cubic sampling to each runtime.
    model = onnx.load(str(output))
    graph = model.graph
    resize, = [node for node in graph.node if node.op_type == "Resize"]
    sources = {node.output[0]: node for node in graph.node if node.op_type == "Constant"}
    data, scales = (sources[resize.input[i]] for i in (0, 2))
    array = onnx.numpy_helper.to_array(data.attribute[0].t)
    assert array.shape == (1, 768, 37, 37)
    positions = torch.nn.functional.interpolate(torch.tensor(array), scale_factor=scale,
                                                mode="bicubic", align_corners=False)
    assert positions.shape[-2:] == (32, 32)
    graph.initializer.append(onnx.numpy_helper.from_array(positions.numpy(), name=resize.output[0]))
    for node in (resize, data, scales):
        graph.node.remove(node)
    # Represent large static tensors as weights for mobile memory planning.
    for node in list(graph.node):
        if node.op_type == "Constant" and node.attribute[0].t.ByteSize() > 2048:
            value = node.attribute[0].t
            value.name = node.output[0]
            graph.initializer.append(value)
            graph.node.remove(node)
    onnx.save(model, str(output))
    onnx.checker.check_model(str(output))


def main():
    torch.set_num_threads(4)
    config = json.loads((MODEL / "model.json").read_text())
    source = MODEL / "photo_health.ts"
    if config["detail_head"] != "context_no_peak" or config["image_size"] != 448:
        raise ValueError("Expected the 448px context classifier")
    if hashlib.sha256(source.read_bytes()).hexdigest() != config["model_sha256"]:
        raise ValueError("Checkpoint mismatch")
    DEST.mkdir(exist_ok=True, parents=True)
    output = DEST / "leaf.onnx"
    with torch.no_grad():
        net = torch.jit.load(str(source), map_location="cpu").eval()
        scale = float(re.search(r"value=(0\.867[0-9]+)", str(net.inlined_graph)).group(1))
        net = torch.jit.freeze(net)
        torch.onnx.export(net, torch.zeros(1, 3, 448, 448), str(output), opset_version=17,
                          input_names=["photo"], output_names=["margin", "heat"],
                          do_constant_folding=True, export_params=True)
        del net
        constant_positions(output, scale)
    info = dict(sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                parent=config["model_sha256"], size=config["image_size"],
                threshold=config["review_below"], show=config["spot_probe"]["display_minimum"])
    (DEST / "leaf.json").write_text(json.dumps(info, indent=2)+"\n")
    print(output, output.stat().st_size, info)


if __name__ == "__main__":
    main()
