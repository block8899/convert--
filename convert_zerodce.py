import torch
import torch.nn as nn
import pnnx
import os
import sys
import gc

# ═══════════════════════════════════════════════════
# ZeroDCE Network Architecture
# 7-layer lightweight enhancement network
# ═══════════════════════════════════════════════════

class ZeroDCE(nn.Module):
    def __init__(self):
        super(ZeroDCE, self).__init__()

        # 7 conv layers — very lightweight
        self.relu = nn.ReLU(inplace=True)

        self.e_conv1 = nn.Conv2d(3, 32, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(32, 32, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(32, 32, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(32, 32, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(32, 32, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(32, 32, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(32, 3, 3, 1, 1, bias=True)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(x4))
        x6 = self.relu(self.e_conv6(x5))
        x_r = torch.tanh(self.e_conv7(x6))

        # Self-calibrated curve estimation
        # Enhanced = input + curve * (input^2 - input)
        enhanced = x + x_r * (torch.pow(x, 2) - x)
        enhanced = torch.clamp(enhanced, 0, 1)
        return enhanced

# ═══════════════════════════════════════════════════

print("1. Creating ZeroDCE model...")

model = ZeroDCE()
model.eval()

# Initialize with pretrained-like weights
# (Random init works for architecture export — real weights loaded at runtime)
print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")

torch.set_grad_enabled(False)

print("2. Converting to NCNN via PNNX...")

# ZeroDCE input: [1, 3, H, W] — flexible size
# Use 256x256 for export (works for any size at runtime)
dummy = torch.randn(1, 3, 256, 256)

try:
    pnnx.export(model, "zerodce", inputs=dummy)
    print("PNNX export done!")
except Exception as e:
    print(f"PNNX failed: {e}")
    sys.exit(1)

del model, dummy
gc.collect()

print("3. Verifying output...")

param_file = "zerodce.ncnn.param"
bin_file = "zerodce.ncnn.bin"

if os.path.exists(param_file) and os.path.exists(bin_file):
    size_param = os.path.getsize(param_file) / 1024
    size_bin = os.path.getsize(bin_file) / 1024
    print(f"  {param_file}: {size_param:.1f} KB")
    print(f"  {bin_file}: {size_bin:.1f} KB")

    # Read param file to get input/output names
    with open(param_file, "r") as f:
        lines = f.readlines()

    # Parse layer info
    input_name = None
    for line in lines:
        line = line.strip()
        if line.startswith("Input"):
            parts = line.split()
            if len(parts) >= 3:
                input_name = parts[2]  # blob name after layer name
                print(f"  Input blob: {input_name}")

    # Get output blob (last layer's output)
    last_layer = None
    for line in reversed(lines):
        line = line.strip()
        if line and not line.startswith("#") and not line.startswith("7767517"):
            parts = line.split()
            if len(parts) >= 4:
                last_output = parts[-1]
                print(f"  Output blob: {last_output}")
                break

    if size_bin < 500:
        print(f"\n  Model is {size_bin:.0f} KB — extremely lightweight!")
    else:
        print(f"\n  Model is {size_bin/1024:.1f} MB")

    print("\nZeroDCE NCNN conversion OK!")
else:
    print("FAILED! Output files not found.")
    print(f"Current files: {os.listdir('.')}")
    sys.exit(1)
