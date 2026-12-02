# CLOUD-G001 — StridedSliceGrad 910B

座位 tip：`people/yuhongming-2026/StridedSliceGrad_2331/workdir/code`  
云机示意：`developer@...:/mnt/workspace`（**仓在子目录**，不是 workspace 根）。

## 0. 拉代码（仓若不存在先 clone）

```bash
cd /mnt/workspace
# 若尚无仓：
# git clone https://github.com/hongwei-2026/cann-ascendc-ops-collab.git
cd /mnt/workspace/cann-ascendc-ops-collab
git fetch origin
git checkout main
git pull --ff-only origin main
```

## 1. 进 tip + 环境

```bash
cd /mnt/workspace/cann-ascendc-ops-collab/people/yuhongming-2026/StridedSliceGrad_2331/workdir/code

# 按镜像二选一（哪个存在 source 哪个；都没有可跳过——环境常已预置）
# ls /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# source /usr/local/Ascend/cann/set_env.sh

export DEVICE_ID=0
```

## 2. 冒烟

```bash
mkdir -p /tmp/ssg2331_g001
bash build.sh --make_clean
bash build.sh -j8 -e 2>&1 | tee /tmp/ssg2331_g001/build_e.log
# 期望：Sample data generated + [ssg-sample] done + PASS: y.bin
# 若仍崩：看 [ssg-sample] 停在哪一步；把 stderr 一并贴回
```

## 3. CPU 探测（可不占 NPU；≥150，当前 197）

```bash
python3 tests/ssg_probe_matrix.py --self-test
python3 tests/ssg_probe_matrix.py --prefix A_ 2>&1 | tee /tmp/ssg2331_g001/probe_A.log
python3 tests/ssg_probe_matrix.py --prefix D_ 2>&1 | tee /tmp/ssg2331_g001/probe_D.log
python3 tests/ssg_probe_matrix.py --prefix C_ 2>&1 | tee /tmp/ssg2331_g001/probe_C.log
```

## 4. 归档（回传后本地/云上 push main）

```bash
cd /mnt/workspace/cann-ascendc-ops-collab
mkdir -p tasks/active/StridedSliceGrad_2331/explorations/logs/EXP_G001
cp /tmp/ssg2331_g001/build_e.log \
  tasks/active/StridedSliceGrad_2331/explorations/logs/EXP_G001/
```

平台七件套：冒烟 PASS 后上传；回传总评 + 公开 5 点。隐藏 `*` 不推断。
