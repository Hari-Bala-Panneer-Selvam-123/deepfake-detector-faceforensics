import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet


class DeepfakeDetector(nn.Module):
    """
    Deepfake detection model built on EfficientNet-B4.
    
    Architecture:
    1. EfficientNet-B4 feature extractor (pretrained on ImageNet)
    2. Dropout layer (prevents overfitting)
    3. Fully connected layer (maps features to 1 output)
    4. Sigmoid activation (squashes output to 0.0 - 1.0 probability)
    
    Output: single number between 0 and 1
            0.0 = definitely real
            1.0 = definitely fake
    """

    def __init__(self, dropout_rate=0.4):
        super(DeepfakeDetector, self).__init__()

        # Load EfficientNet-B4 with pretrained ImageNet weights
        # This gives us a powerful feature extractor for free
        self.backbone = EfficientNet.from_pretrained('efficientnet-b4')

        # Get the number of features the backbone outputs
        # EfficientNet-B4 outputs 1792 features
        in_features = self.backbone._fc.in_features

        # Remove the original classification head
        # (it was designed for 1000 ImageNet classes)
        # We replace it with our own binary classifier
        self.backbone._fc = nn.Identity()

        # Our custom classifier head
        self.classifier = nn.Sequential(
            # Dropout randomly zeros out neurons during training
            # Prevents model from memorising training data
            nn.Dropout(p=dropout_rate),

            # Fully connected layer: 1792 features → 1 output
            nn.Linear(in_features, 1),
        )

        # Sigmoid squashes any number to range 0.0 - 1.0
        # Interprets output as "probability of being fake"
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Forward pass — what happens when an image goes through the model.
        
        x : batch of images, shape [batch_size, 3, 224, 224]
        """
        # Extract features using EfficientNet backbone
        # Output shape: [batch_size, 1792]
        features = self.backbone(x)

        # Pass through our classifier head
        # Output shape: [batch_size, 1]
        output = self.classifier(features)

        # Squeeze to remove extra dimension
        # Shape: [batch_size]
        output = output.squeeze(1)

        # Apply sigmoid to get probability
        return self.sigmoid(output)

    def freeze_backbone(self):
        """
        Freeze all backbone weights — only train the classifier head.
        Use this at the start of training for faster, more stable results.
        """
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("  Backbone frozen — training classifier head only")

    def unfreeze_backbone(self):
        """
        Unfreeze backbone weights — fine-tune the entire model.
        Use this after initial training to squeeze out more accuracy.
        """
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("  Backbone unfrozen — fine-tuning entire model")

    def count_parameters(self):
        """Print total and trainable parameter counts."""
        total  = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  Total parameters     : {total:,}")
        print(f"  Trainable parameters : {trainable:,}")


if __name__ == "__main__":
    print("\nBuilding DeepfakeDetector model...\n")

    # Build the model
    model = DeepfakeDetector(dropout_rate=0.4)

    # Freeze backbone — only train classifier head initially
    model.freeze_backbone()

    # Print parameter counts
    model.count_parameters()

    # Test with a dummy batch — 4 images, 3 channels, 224x224
    dummy_input = torch.randn(4, 3, 224, 224)
    output = model(dummy_input)

    print(f"\n  Input shape  : {dummy_input.shape}")
    print(f"  Output shape : {output.shape}")
    print(f"  Output values: {output.detach().numpy()}")
    print(f"\n✅ Model built successfully!")