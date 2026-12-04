#!/usr/bin/env bash
set -euxo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
[ -d "$ROBOTWIN_ROOT/.git" ] || git clone --branch stable_2.0 https://github.com/RoboTwin-Platform/RoboTwin.git "$ROBOTWIN_ROOT"
git -C "$ROBOTWIN_ROOT" checkout 13c3c47ff4312dd62484bcd51be034af55c062d1
git -C "$ROBOTWIN_ROOT" apply "$repo/patches/robotwin.patch"
[ -x "$ROBOTWIN_ENV/bin/python" ] || conda create -y -p "$ROBOTWIN_ENV" -c conda-forge "python=3.10.*=*_cpython"
pip=("$ROBOTWIN_ENV/bin/python" -m pip)
"${pip[@]}" install -U pip
"${pip[@]}" install torch==2.4.1 torchvision==0.19.1 "setuptools>=68" wheel
"${pip[@]}" install transforms3d==0.4.2 sapien==3.0.0b1 mplib==0.2.1 gymnasium==0.29.1 trimesh==4.4.3 open3d==0.18.0 \
    imageio==2.34.2 pydantic zarr h5py "pyglet<2" moviepy matplotlib scipy termcolor av huggingface_hub toppra==0.6.3 \
    numpy==1.26.4 pyyaml
sapien_dir=$("$ROBOTWIN_ENV/bin/python" -c "import sapien, os; print(os.path.dirname(sapien.__file__))")
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$sapien_dir/wrapper/urdf_loader.py"
mplib_dir=$("$ROBOTWIN_ENV/bin/python" -c "import mplib, os; print(os.path.dirname(mplib.__file__))")
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "$mplib_dir/planner.py"
cd "$ROBOTWIN_ROOT/envs"
[ -d curobo ] || git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git
cd curobo
PATH=$CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0} "${pip[@]}" install -e . --no-build-isolation
"${pip[@]}" install warp-lang==1.12.0 setuptools==69.5.1 numpy==1.26.4 toppra==0.6.3
"$ROBOTWIN_ENV/bin/python" -c "import sapien, mplib, toppra, torch, curobo, open3d"
