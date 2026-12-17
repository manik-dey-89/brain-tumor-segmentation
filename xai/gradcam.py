import numpy as np
import torch
import torch.nn.functional as F
import cv2
from typing import Optional, Tuple


class GradCAM:
    """
    Grad-CAM implementation for Attention U-Net segmentation model.
    Hooks into the last encoder DoubleConvBlock (before bottleneck) to
    produce a spatial heatmap showing which regions the model attended to.
    """

    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None):
        self.model = model
        self.model.eval()

        # Locate target layer: last encoder DoubleConvBlock before bottleneck
        # Attention U-Net encoder layers are typically stored in self.enc* attributes
        self.target_layer = target_layer or self._find_target_layer()

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._hooks = []
        self._guided_hooks = []

    def _find_target_layer(self) -> torch.nn.Module:
        """Auto-detect the last encoder DoubleConvBlock before bottleneck."""
        # Try common attribute names used in Attention U-Net implementations
        candidates = []
        for name, module in self.model.named_modules():
            # Look for DoubleConv or Conv blocks in encoder path
            class_name = type(module).__name__.lower()
            if 'doubleconv' in class_name or ('conv' in class_name and 'block' in class_name):
                candidates.append((name, module))

        if not candidates:
            # Fallback: grab last Conv2d in the model before any upsampling
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    candidates.append((name, module))

        if not candidates:
            raise ValueError('Could not find a suitable target layer in the model.')

        # Pick the layer roughly at the middle depth (last encoder before bottleneck)
        # This is typically the layer at index len//2 in encoder-only candidates
        mid = max(0, len(candidates) // 2 - 1)
        return candidates[mid][1]

    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""
        self._remove_hooks()

        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_backward_hook(backward_hook))

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _register_guided_hooks(self):
        """Register hooks for guided backpropagation (zero out negative gradients at ReLUs)."""
        self._remove_guided_hooks()

        def guided_relu_hook(module, grad_in, grad_out):
            # Zero out negative incoming gradients
            return (torch.clamp(grad_in[0], min=0.0),)

        for module in self.model.modules():
            if isinstance(module, torch.nn.ReLU):
                self._guided_hooks.append(module.register_backward_hook(guided_relu_hook))

    def _remove_guided_hooks(self):
        for h in self._guided_hooks:
            h.remove()
        self._guided_hooks = []

    def _compute_gradcam(self, input_tensor: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run forward + backward pass and compute the Grad-CAM heatmap.
        Returns (grad_cam_map, guided_grads) both as (H,W) numpy arrays.
        """
        input_tensor = input_tensor.clone().requires_grad_(True)
        self._register_hooks()

        # Forward pass — use sum of output as scalar to backprop through segmentation map
        output = self.model(input_tensor)
        if isinstance(output, (list, tuple)):
            output = output[0]

        # Scalar target: sum of all positive activations in output
        score = output.sum()

        self.model.zero_grad()
        score.backward()

        activations = self._activations  # (1, C, H', W')
        gradients = self._gradients      # (1, C, H', W')
        self._remove_hooks()

        if activations is None or gradients is None:
            raise RuntimeError('Hooks did not capture activations/gradients. '
                               'Check that the target layer is part of the forward pass.')

        # Global average pool the gradients over spatial dims
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, H', W')
        cam = F.relu(cam)

        # Upsample to input resolution
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam = F.interpolate(cam, size=(h, w), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()  # (H, W)

        # Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        # Collect guided gradients w.r.t. input
        guided_grads = input_tensor.grad.squeeze().cpu().numpy() if input_tensor.grad is not None else np.zeros(cam.shape)

        return cam, guided_grads

    def generate(
        self,
        input_tensor: torch.Tensor,
        guided: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Generate Grad-CAM (and optionally Guided Grad-CAM) heatmaps.

        Parameters
        ----------
        input_tensor : torch.Tensor  shape (1, 1, 256, 256)
            Preprocessed MRI tensor on the same device as the model.
        guided : bool
            If True also compute Guided Grad-CAM.

        Returns
        -------
        grad_cam : np.ndarray  (256, 256)  float32 in [0, 1]
        guided_grad_cam : np.ndarray or None  (256, 256)  float32 in [0, 1]
        """
        if guided:
            self._register_guided_hooks()

        try:
            grad_cam, guided_grads = self._compute_gradcam(input_tensor)
        finally:
            if guided:
                self._remove_guided_hooks()

        guided_grad_cam = None
        if guided:
            # Element-wise product of Grad-CAM and guided backprop
            guided_grad_cam = grad_cam * np.abs(guided_grads)
            g_min, g_max = guided_grad_cam.min(), guided_grad_cam.max()
            if g_max - g_min > 1e-8:
                guided_grad_cam = (guided_grad_cam - g_min) / (g_max - g_min)
            else:
                guided_grad_cam = np.zeros_like(guided_grad_cam)

        return grad_cam.astype(np.float32), (guided_grad_cam.astype(np.float32) if guided_grad_cam is not None else None)

    def overlay_on_image(
        self,
        mri_array: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Blend a [0,1] heatmap onto a greyscale MRI array.

        Parameters
        ----------
        mri_array : np.ndarray  (H, W)  or (H, W, 1)  float or uint8
        heatmap   : np.ndarray  (H, W)  float in [0, 1]

        Returns
        -------
        overlay : np.ndarray  (H, W, 3)  uint8
        """
        # Normalise MRI to uint8
        mri = mri_array.squeeze()
        if mri.dtype != np.uint8:
            mri_min, mri_max = mri.min(), mri.max()
            if mri_max - mri_min > 1e-8:
                mri = ((mri - mri_min) / (mri_max - mri_min) * 255).astype(np.uint8)
            else:
                mri = np.zeros(mri.shape, dtype=np.uint8)
        mri_rgb = cv2.cvtColor(mri, cv2.COLOR_GRAY2BGR)

        # Colourmap the heatmap
        heat_uint8 = (heatmap * 255).astype(np.uint8)
        heat_colored = cv2.applyColorMap(heat_uint8, colormap)

        overlay = cv2.addWeighted(mri_rgb, 1 - alpha, heat_colored, alpha, 0)
        return overlay
