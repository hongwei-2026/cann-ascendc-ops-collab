# G001f — 修复 Host 读取设备索引后的真实云精度测试

G002d 已抓到首例真正的 SIGSEGV：自定义 `ReadInts<int>` 在 CPU 上对设备输入地址 `0x12c0c0015040` 执行 `ldr w2,[x0]`。本候选改为 Host 只读形状/属性，设备读原始 INT32/INT64 索引并执行原归一化，保持 Tensor API、单核清零/scatter 与 16 MiB workspace。

最新云尝试停在GitHub GnuTLS -110，尚未编译。网络仍不稳定时直接用 `CLOUD-G001f-OFFLINE.md` 的本机离线包导入，不重下仓库、不改TLS配置。

## 同一云机复制执行

```bash
(
set -eo pipefail
source /home/developer/Ascend/cann-9.1.0/set_env.sh
cd /mnt/workspace/cann-ascendc-ops-collab
SSG_REV=c81df42c4c1fd41eb023ef220cff57a4336c16e9
if ! git cat-file -e "${SSG_REV}^{commit}" 2>/dev/null; then
    git -c http.version=HTTP/1.1 fetch --no-tags origin "$SSG_REV"
fi
SSG_RUN="/mnt/workspace/ssg2331_g001f_$(date +%Y%m%d_%H%M%S)_$$"
git worktree add --detach "$SSG_RUN" "$SSG_REV"
cd "$SSG_RUN/people/yuhongming-2026/StridedSliceGrad_2331/workdir/code"
ASCEND_CUSTOM_OPP_PATH= DEVICE_ID=0 SSG_SUITE=full SSG_PROFILE=0 \
SSG_PROBE_OUT="/tmp/ssg2331_G001f_$(date +%Y%m%d_%H%M%S)_$$" \
bash tests/run_ssg_cloud_probe.sh
)
```

独立目录构建，保留之前两个 G002c 构建及 G002d 取证现场。该子进程清空继承的 custom OPP 列表，随后样例和测试脚本指向本次 vendor；不修改全局安装或用户 shell 环境。这样也避免新旧 tiling 布局在不同构建之间混用。

顺序是 CANN 构建、旧 Tensor 样例、真实 Tensor runner、gate6、其余精度矩阵，共 670 例；入口失败仍阻断后续。SSG_PROFILE=0，不采性能。每例的实际符号所属库、返回码、输出和 guard 结果照常保留。

把完整控制台输出贴回；优先下载末尾 `EVIDENCE_ARCHIVE=...tar.gz` 并提供本地路径。构建失败、GetWorkspaceSize 返回错误、设备异常或精度错误都需要原日志，不能仅贴最后 SUMMARY。

## 判据与候选包

- GetWorkspaceSize 不再 SIGSEGV 只是入口闸；真实输出对拍、guard 和 670 例全部 PASS 才说明本轮设备精度通过。
- 本地 CPU API 桩验证不含 CANN 编译、设备流水、FP16/BF16 指令、真实非连续张量转换或平台执行。
- `people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001f_PLATFORM_UPLOAD/` 是新七文件候选，parse 已内联进 kernel 头；旧 G001e 目录不动。先看本次云结果，未绿不标可提交 PASS。
- InferShape 要求 Tensor 调用者给出完整已知 y 形状；无已知输出形状的 GE 动态推导明确不支持，不以 Host 读取设备值或写 -1 蒙混过去。
