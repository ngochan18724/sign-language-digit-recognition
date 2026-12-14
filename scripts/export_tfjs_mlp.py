from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import keras
import numpy as np


def _keras_activation_to_tfjs(act: str | None) -> str | None:
    if act is None or act == "linear":
        return None
    mapping = {
        "relu": "relu",
        "sigmoid": "sigmoid",
        "tanh": "tanh",
        "softmax": "softmax",
        "elu": "elu",
        "selu": "selu",
        "gelu": "gelu",
    }
    return mapping.get(act, act)


def export_mlp_to_tfjs(keras_path: Path, out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = keras.models.load_model(keras_path)
    layers_cfg: list[dict] = []
    weight_specs: list[dict] = []
    byte_chunks: list[bytes] = []

    for idx, layer in enumerate(model.layers):
        cfg = layer.get_config()
        cls_name = layer.__class__.__name__

        if cls_name == "InputLayer":
            batch_shape = cfg.get("batch_shape") or cfg.get("batch_input_shape")
            if batch_shape is None:
                in_shape = cfg.get("shape") or model.input_shape[1:]
                batch_shape = [None, *list(in_shape)]
            layers_cfg.append(
                {
                    "className": "InputLayer",
                    "config": {
                        "batchInputShape": batch_shape,
                        "dtype": "float32",
                        "sparse": False,
                        "name": cfg.get("name", f"input_{idx}"),
                    },
                }
            )
            continue

        if cls_name == "Dense":
            act = _keras_activation_to_tfjs(cfg.get("activation"))
            tfjs_cfg: dict = {
                "units": int(cfg["units"]),
                "activation": act,
                "useBias": bool(cfg.get("use_bias", True)),
                "kernelInitializer": {"className": "GlorotUniform", "config": {"seed": None}},
                "biasInitializer": {"className": "Zeros", "config": {}},
                "name": cfg.get("name", f"dense_{idx}"),
            }
            if idx == 1 and layers_cfg and layers_cfg[0]["className"] == "InputLayer":
                tfjs_cfg["batchInputShape"] = layers_cfg[0]["config"]["batchInputShape"]
                tfjs_cfg["dtype"] = "float32"
            layers_cfg.append({"className": "Dense", "config": tfjs_cfg})

        elif cls_name == "Dropout":
            layers_cfg.append(
                {
                    "className": "Dropout",
                    "config": {
                        "rate": float(cfg["rate"]),
                        "name": cfg.get("name", f"dropout_{idx}"),
                    },
                }
            )

        elif cls_name == "BatchNormalization":
            layers_cfg.append(
                {
                    "className": "BatchNormalization",
                    "config": {
                        "axis": int(cfg.get("axis", -1)),
                        "momentum": float(cfg.get("momentum", 0.99)),
                        "epsilon": float(cfg.get("epsilon", 0.001)),
                        "center": bool(cfg.get("center", True)),
                        "scale": bool(cfg.get("scale", True)),
                        "name": cfg.get("name", f"bn_{idx}"),
                    },
                }
            )
        elif cls_name == "Activation":
            act_fn = layer.get_config().get("activation")
            # Apply matching activation in your TF.js graph/weights builder (relu, softmax, etc.)
        else:
            raise ValueError(f"Unsupported layer for lightweight TF.js export: {cls_name}")

        for w_name, w_arr in zip(
            [w.name.split(":")[0] for w in layer.weights],
            layer.get_weights(),
        ):
            arr_f32 = np.asarray(w_arr, dtype="<f4")
            weight_specs.append(
                {
                    "name": f"{cfg.get('name', f'layer_{idx}')}/{w_name.split('/')[-1]}",
                    "shape": list(arr_f32.shape),
                    "dtype": "float32",
                }
            )
            byte_chunks.append(arr_f32.tobytes(order="C"))

    shard_name = "group1-shard1of1.bin"
    all_bytes = b"".join(byte_chunks)
    (out_dir / shard_name).write_bytes(all_bytes)

    model_json = {
        "format": "layers-model",
        "generatedBy": "custom-keras-mlp-exporter",
        "convertedBy": "TensorFlow.js Layers Exporter",
        "modelTopology": {
            "keras_version": "3.x",
            "backend": "tensorflow",
            "model_config": {
                "class_name": "Sequential",
                "config": {
                    "name": "sequential_mlp",
                    "layers": layers_cfg,
                },
            },
        },
        "weightsManifest": [
            {
                "paths": [shard_name],
                "weights": weight_specs,
            }
        ],
    }

    (out_dir / "model.json").write_text(
        json.dumps(model_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    label_src = keras_path.with_suffix(".labels.json")
    if label_src.exists():
        shutil.copyfile(label_src, out_dir / "labels.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    export_mlp_to_tfjs(args.model, args.out)


if __name__ == "__main__":
    main()
