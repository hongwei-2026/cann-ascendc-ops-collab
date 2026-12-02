# G001f — GitHub TLS 中断时的离线导入

本次用户输出在 `git fetch origin main` 报 GnuTLS -110，尚未创建新 worktree、编译或运行设备测试。c81df42 算子源码不变，设备精度仍待验证。

本机离线包：`people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001f_OFFLINE/ssg2331_G001f_c81df42.bundle`，763,297字节，约0.73MiB。它只包含云机已使用过的6aa8678之后到c81df42的提交；Git bundle verify通过，HEAD为完整c81df42。包留在本机交付，未把二进制加入协作仓；manifest.json记录版本和SHA256。

先通过云平台文件上传入口，把这个包放到 `/mnt/workspace/ssg2331_G001f_c81df42.bundle`。随后复制以下命令；导入和测试过程都不连接GitHub。

```bash
(
set -eo pipefail
SSG_BUNDLE=/mnt/workspace/ssg2331_G001f_c81df42.bundle
printf 'f9dce63a1de811f49a519ff97a72fb014a5db524f4133c5ffa129e969e8a4836  %s\n' "$SSG_BUNDLE" | sha256sum -c -
cd /mnt/workspace/cann-ascendc-ops-collab
git bundle verify "$SSG_BUNDLE"
git fetch "$SSG_BUNDLE" HEAD
SSG_REV=c81df42c4c1fd41eb023ef220cff57a4336c16e9
git cat-file -e "${SSG_REV}^{commit}"
SSG_RUN="/mnt/workspace/ssg2331_g001f_offline_$(date +%Y%m%d_%H%M%S)_$$"
git worktree add --detach "$SSG_RUN" "$SSG_REV"
source /home/developer/Ascend/cann-9.1.0/set_env.sh
cd "$SSG_RUN/people/yuhongming-2026/StridedSliceGrad_2331/workdir/code"
ASCEND_CUSTOM_OPP_PATH= DEVICE_ID=0 SSG_SUITE=full SSG_PROFILE=0 \
SSG_PROBE_OUT="/tmp/ssg2331_G001f_$(date +%Y%m%d_%H%M%S)_$$" \
bash tests/run_ssg_cloud_probe.sh
)
```

SHA256或bundle前置对象校验失败会立即停止。前置对象是6aa86785505655bb3115d8df92ae80535a6affcf，来自已跑过的G002c工作树；不要删旧仓库或旧证据。

完整670例与原CLOUD-G001f判据一致：真实Tensor runner输出、guard、独立oracle全部通过才算本轮设备精度通过。bundle校验通过只验证传输包，不是算子精度。末尾EVIDENCE_ARCHIVE归档和完整控制台仍需回传。
