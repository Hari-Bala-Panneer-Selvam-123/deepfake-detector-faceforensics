import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
try:
    from src.transforms import get_val_transforms
    from src.model import DeepfakeDetector
except ModuleNotFoundError:
    from transforms import get_val_transforms
    from model import DeepfakeDetector


def load_model(model_path):
    """
    Load trained model from checkpoint.
    model_path : path to best_model.pth
    """
    model = DeepfakeDetector(dropout_rate=0.4)

    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"  Model loaded from {model_path}")
    print(f"  Checkpoint epoch : {checkpoint['epoch']}")
    print(f"  Val AUC          : {checkpoint['val_auc']:.4f}")
    return model


def preprocess_image(image_path):
    """
    Load and preprocess a single image for inference.
    Returns both the tensor (for model) and numpy array (for overlay).
    """
    transform = get_val_transforms()

    # Open image
    image = Image.open(image_path).convert("RGB")
    original_size = image.size  # (width, height)

    # Convert to numpy for overlay later (values 0.0-1.0)
    image_resized = image.resize((224, 224))
    image_np = np.array(image_resized).astype(np.float32) / 255.0

    # Apply transforms for model input
    image_tensor = transform(image).unsqueeze(0)  # add batch dimension

    return image_tensor, image_np


def generate_gradcam(model, image_tensor, image_np):
    """
    Generate Grad-CAM heatmap for a single image.

    model        : loaded DeepfakeDetector model
    image_tensor : preprocessed image tensor [1, 3, 224, 224]
    image_np     : original image as numpy array (0.0-1.0) for overlay

    Returns:
        prediction   : float (0.0=real, 1.0=fake)
        confidence   : percentage confidence
        label        : 'REAL' or 'FAKE'
        cam_image    : heatmap overlaid on original image (numpy array)
    """

    # Target layer — last conv block of EfficientNet-B4
    # This is where spatial information is richest
    target_layers = [model.backbone._blocks[-1]]

    # Run inference to get prediction
    with torch.no_grad():
        output = model(image_tensor)
        prediction = output.item()

    confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
    label = "FAKE" if prediction > 0.5 else "REAL"

    # Custom target for binary classifier
    # Our model outputs a single value, not a class array
    class BinaryClassifierTarget:
        def __call__(self, model_output):
            return model_output

    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [BinaryClassifierTarget()]

    # grayscale_cam shape: [1, 224, 224]
    grayscale_cam = cam(
        input_tensor = image_tensor,
        targets      = targets
    )
    grayscale_cam = grayscale_cam[0]  # remove batch dimension

    # Overlay heatmap on original image
    # show_cam_on_image blends the heatmap with the original
    cam_image = show_cam_on_image(
        image_np,
        grayscale_cam,
        use_rgb=True
    )

    return prediction, confidence, label, cam_image


def analyse_image(image_path, model_path="models/best_model.pth"):
    """
    Full pipeline: load image → run model → generate heatmap.
    
    image_path : path to input image
    model_path : path to trained model checkpoint
    """
    print(f"\nAnalysing: {image_path}")

    # Load model
    model = load_model(model_path)

    # Preprocess image
    image_tensor, image_np = preprocess_image(image_path)

    # Generate prediction + heatmap
    prediction, confidence, label, cam_image = generate_gradcam(
        model, image_tensor, image_np
    )

    print(f"\n  Result     : {label}")
    print(f"  Confidence : {confidence:.1f}%")
    print(f"  Raw score  : {prediction:.4f} (0=real, 1=fake)")

    # Save heatmap
    output_path = image_path.replace(".jpg", "_gradcam.jpg")
    cam_pil = Image.fromarray(cam_image)
    cam_pil.save(output_path)
    print(f"  Heatmap saved: {output_path}")

    return label, confidence, cam_image
def analyse_image_from_pil(pil_image, model):
    """
    Run inference + Grad-CAM on a PIL image with a preloaded model.
    Used by Flask API — model is loaded once and reused.

    pil_image : PIL Image object
    model     : already loaded DeepfakeDetector model

    Returns:
        label      : 'REAL' or 'FAKE'
        confidence : float percentage
        cam_image  : heatmap numpy array (RGB)
    """
    transform = get_val_transforms()

    # Prepare numpy version for overlay
    image_resized = pil_image.resize((224, 224))
    image_np = np.array(image_resized).astype(np.float32) / 255.0

    # Prepare tensor for model
    image_tensor = transform(pil_image).unsqueeze(0)

    # Generate prediction + heatmap
    prediction, confidence, label, cam_image = generate_gradcam(
        model, image_tensor, image_np
    )

    return label, confidence, cam_image

if __name__ == "__main__":
    import sys
    import os

    # Test with a sample image from our dataset
    test_image = "data/test/fake/00276TOPP4.jpg"

    if not os.path.exists(test_image):
        # Find any jpg in test folder
        for root, dirs, files in os.walk("data/test"):
            for f in files:
                if f.endswith(".jpg"):
                    test_image = os.path.join(root, f)
                    break
            break

    print(f"Testing Grad-CAM with: {test_image}")
    label, confidence, cam_image = analyse_image(test_image)
    print(f"\n✅ Grad-CAM working! Result: {label} ({confidence:.1f}% confident)")