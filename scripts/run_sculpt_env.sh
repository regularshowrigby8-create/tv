#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
STUB_DIR="$ROOT_DIR/scripts/headless_gl_stubs"

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  "$VENV_DIR/bin/pip" install \
    bpy==5.0.1 \
    trimesh \
    pymeshlab \
    libigl \
    mediapipe==0.10.21 \
    dlib-bin==20.0.1.post1 \
    face-recognition-models==0.3.0 \
    mahotas==1.4.15 \
    colour-science \
    gudhi \
    pywavelets \
    z3-solver \
    pydantic \
    onnxruntime \
    ai-edge-litert \
    torch \
    torchvision \
    kornia \
    facenet-pytorch \
    pyyaml \
    pillow \
    scipy \
    scikit-image \
    "numpy==1.26.4"
  "$VENV_DIR/bin/pip" install --no-deps face-recognition==1.3.0
  "$VENV_DIR/bin/pip" uninstall -y opencv-contrib-python || true
  "$VENV_DIR/bin/pip" install --force-reinstall --no-deps opencv-python-headless==4.11.0.86
  "$VENV_DIR/bin/pip" install "numpy==1.26.4"
fi

mkdir -p "$STUB_DIR"
if [ ! -f "$STUB_DIR/libusb-1.0.so.0" ]; then
  "$VENV_DIR/bin/python" - "$VENV_DIR" "$STUB_DIR" << 'EOF'
import os, re, subprocess, sys
venv_dir, stub_dir = sys.argv[1], sys.argv[2]
sp = os.path.join(venv_dir, "lib", "python3.11", "site-packages")
targets = []
for base_d in [os.path.join(sp, "bpy"), os.path.join(sp, "pymeshlab"), os.path.join(sp, "open3d")]:
    if os.path.isdir(base_d):
        for root, _, files in os.walk(base_d):
            for f in files:
                if f.endswith(".so") or ".so." in f:
                    targets.append(os.path.join(root, f))

syms = set()
prefixes = ("gl", "_gl", "X", "_X", "xkb_", "Smc", "Ice", "egl", "GLX", "glu", "OSMesa", "libusb_")
for t in targets:
    if not os.path.exists(t):
        continue
    res = subprocess.run(["nm", "-D", "-u", t], text=True, capture_output=True)
    if res.returncode != 0:
        continue
    out = res.stdout
    for line in out.splitlines():
        parts = line.split()
        if parts:
            sym = parts[-1].split("@")[0]
            if sym.startswith(prefixes):
                syms.add(sym)

existing = set()
for syslib in ["/usr/lib/x86_64-linux-gnu/libX11.so.6", "/usr/lib/x86_64-linux-gnu/libXext.so.6"]:
    if os.path.exists(syslib):
        out = subprocess.check_output(["nm", "-D", "--defined-only", syslib], text=True)
        for line in out.splitlines():
            parts = line.split()
            if parts:
                existing.add(parts[-1].split("@")[0])

c_path = os.path.join(stub_dir, "stubs.c")
with open(c_path, "w") as f:
    for s in sorted(syms - existing):
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", s):
            f.write(f"void* {s}(void) {{ return 0; }}\n")

libs = [
    "libXrender.so.1", "libXfixes.so.3", "libXi.so.6", "libxkbcommon.so.0",
    "libSM.so.6", "libICE.so.6", "libGL.so.1", "libOpenGL.so.0", "libGLX.so.0",
    "libGLU.so.1", "libEGL.so.1", "libOSMesa.so.8", "libXinerama.so.1",
    "libXcursor.so.1", "libXrandr.so.2", "libusb-1.0.so.0"
]
for lib in libs:
    subprocess.check_call(["gcc", "-shared", "-fPIC", c_path, f"-Wl,-soname,{lib}", "-o", os.path.join(stub_dir, lib)])
EOF
fi

mkdir -p "$ROOT_DIR/.cache/models"

MPFB_CACHE="$ROOT_DIR/.cache/mpfb2"
if [ ! -d "$MPFB_CACHE" ]; then
  git clone --depth 1 https://github.com/makehumancommunity/mpfb2.git "$MPFB_CACHE"
fi

TDDFA_CACHE="$ROOT_DIR/.cache/3DDFA_V2"
if [ ! -d "$TDDFA_CACHE" ]; then
  git clone --depth 1 https://github.com/cleardusk/3DDFA_V2.git "$TDDFA_CACHE"
  sed -i 's/np\.long/np.int64/g; s/np\.int\b/np.int64/g; s/np\.float\b/np.float64/g' \
    "$TDDFA_CACHE/bfm/bfm.py" "$TDDFA_CACHE"/utils/*.py "$TDDFA_CACHE/TDDFA.py" || true
fi

BISENET_CACHE="$ROOT_DIR/.cache/bisenet_face"
if [ ! -d "$BISENET_CACHE" ]; then
  git clone --depth 1 https://github.com/zllrunning/face-makeup.PyTorch.git "$BISENET_CACHE"
  sed -i 's/self.init_weight()/# self.init_weight()/g' "$BISENET_CACHE/resnet.py" || true
fi

MIDAS_MODEL="$ROOT_DIR/.cache/models/midas_v21_small.tflite"
if [ ! -f "$MIDAS_MODEL" ]; then
  TMP_MIDAS="$(mktemp -d)"
  git clone --depth 1 --filter=blob:none --sparse https://github.com/shubham0204/MiDaS-Android.git "$TMP_MIDAS"
  (cd "$TMP_MIDAS" && git sparse-checkout set app/src/main/assets && cp app/src/main/assets/depth_model.tflite "$MIDAS_MODEL")
  rm -rf "$TMP_MIDAS"
fi

export LD_LIBRARY_PATH="$STUB_DIR:${LD_LIBRARY_PATH:-}"
exec "$VENV_DIR/bin/python" "$@"
