"""
DINOv3 feature extraction for SimLBR using ONNX Runtime.

Extracts features from images using the ONNX version of DINOv3-ViT-B/16.
Uses mean pooling over patch tokens for the final feature representation.
"""
import os
import numpy as np
import onnxruntime as ort
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional
from tqdm import tqdm


# DINOv3 ONNX model ID on HuggingFace
DINOV3_MODEL_ID = "onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX"


def load_dinov3_onnx(
    cache_dir: str = None,
    device: str = "cuda",
) -> Tuple[ort.InferenceSession, str, str]:
    """
    Load pretrained DINOv3 ONNX model.

    Returns:
        session: ONNX Runtime inference session
        input_name: name of the input tensor
        output_name: name of the output tensor
    """
    if cache_dir is None:
        cache_dir = os.environ.get("HF_HOME", "/home/user/data/downloads/hf_cache")

    if device == "cuda" and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            print(f"ONNX Runtime CUDA preload failed, provider selection will decide fallback: {exc}")

    local_model_path = Path(
        os.environ.get(
            "SIMLBR_DINOV3_ONNX_PATH",
            "/home/user/data/downloads/dinov3-vitb16-pretrain-lvd1689m-ONNX/onnx/model.onnx",
        )
    )
    if local_model_path.exists():
        model_path = str(local_model_path)
    else:
        model_dir = os.path.join(
            cache_dir,
            f"models--{DINOV3_MODEL_ID.replace('/', '--')}/snapshots",
        )
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                "DINOv3 ONNX model not found. Run scripts/download.sh before "
                "submitting compute jobs."
            )

        # Find the snapshot directory created by older HuggingFace-cache downloads.
        snapshots = os.listdir(model_dir)
        snapshot_dir = os.path.join(model_dir, snapshots[0], "onnx")
        model_path = os.path.join(snapshot_dir, "model.onnx")

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = int(os.environ.get("ORT_INTRA_OP_NUM_THREADS", "1"))
    session_options.inter_op_num_threads = int(os.environ.get("ORT_INTER_OP_NUM_THREADS", "1"))
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    # Determine ONNX Runtime providers
    if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(model_path, sess_options=session_options, providers=providers)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    return session, input_name, output_name


def preprocess_image(
    image: Image.Image,
    size: int = 224,
    resize_short_edge: int = 256,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """
    Preprocess a PIL image for DINOv3.

    Args:
        image: PIL Image in RGB format
        size: target image size (224 for DINOv3)
        mean: ImageNet mean for normalization
        std: ImageNet std for normalization

    Returns:
        (3, H, W) numpy array of normalized pixels
    """
    # Match the paper-style ImageNet preprocessing used elsewhere:
    # resize the short edge to 256, then center-crop to 224.
    w, h = image.size
    if w < h:
        new_w = resize_short_edge
        new_h = int(round(resize_short_edge * h / w))
    else:
        new_h = resize_short_edge
        new_w = int(round(resize_short_edge * w / h))
    image = image.resize((new_w, new_h), Image.BICUBIC)

    # Center crop
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    image = image.crop((left, top, left + size, top + size))

    # To numpy, normalize
    arr = np.array(image, dtype=np.float32) / 255.0

    # Normalize
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr

    # HWC -> CHW
    arr = arr.transpose(2, 0, 1)
    return arr


def extract_features_for_image_batch(
    session: ort.InferenceSession,
    input_name: str,
    output_name: str,
    images: np.ndarray,
) -> np.ndarray:
    """
    Extract features for a batch of images.

    Args:
        session: ONNX Runtime session
        input_name: input tensor name
        output_name: output tensor name
        images: (B, 3, H, W) normalized image tensor

    Returns:
        (B, D) feature array, where D is 768 for ViT-Base
    """
    out = session.run([output_name], {input_name: images})[0]
    # DINOv3 ViT-B/16 ONNX returns patch tokens plus 5 special/register tokens
    # for 224x224 inputs. Pool only patch tokens when that sequence is present.
    if out.ndim == 3 and out.shape[1] > 196:
        out = out[:, -196:, :]
    feat = out.mean(axis=1)  # (B, D)
    return feat


class DinoV3ONNXExtractor:
    """DINOv3 feature extractor using ONNX Runtime."""

    def __init__(
        self,
        cache_dir: str = None,
        device: str = "cuda",
        batch_size: int = 64,
    ):
        self.session, self.input_name, self.output_name = load_dinov3_onnx(
            cache_dir, device
        )
        self.batch_size = batch_size
        self.device = device

    def extract(
        self,
        image_paths: list,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Extract features for a list of image paths.

        Args:
            image_paths: list of image file paths
            mean: normalization mean
            std: normalization std

        Returns:
            features: (N, D) numpy array
            labels: (N,) numpy array (all zeros - override per-dataset)
            paths: list of image paths
        """
        all_features = []
        all_paths = []
        batch_imgs = []
        batch_paths = []

        for img_path in tqdm(image_paths, desc="Extracting features"):
            try:
                img = Image.open(img_path).convert("RGB")
                arr = preprocess_image(img, mean=mean, std=std)
                batch_imgs.append(arr)
                batch_paths.append(img_path)
            except Exception:
                continue

            if len(batch_imgs) == self.batch_size:
                batch = np.stack(batch_imgs).astype(np.float32)
                feats = extract_features_for_image_batch(
                    self.session, self.input_name, self.output_name, batch
                )
                all_features.append(feats)
                all_paths.extend(batch_paths)
                batch_imgs = []
                batch_paths = []

        # Handle remaining images
        if batch_imgs:
            batch = np.stack(batch_imgs).astype(np.float32)
            feats = extract_features_for_image_batch(
                self.session, self.input_name, self.output_name, batch
            )
            all_features.append(feats)
            all_paths.extend(batch_paths)

        if all_features:
            features = np.concatenate(all_features, axis=0)
        else:
            features = np.zeros((0, 768), dtype=np.float32)

        labels = np.zeros(len(features), dtype=np.int64)
        return features, labels, all_paths
