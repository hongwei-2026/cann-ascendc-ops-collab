# G002d — 复用 G002c 失败现场，定位 Tensor Host 崩溃

已取得首例最终故障栈，见 `explorations/EXP_G002d_cloud_Q6gv9D.md`。当前下一步改用 `CLOUD-G001f.md` 测修复候选；以下保留原取证复现步骤。

G002c 的真实结果是：CANN 构建成功、Tensor runner 编译链接成功；6 个公开交叉入口 RUNTIME_ERROR，132 例 BLOCKED。旧样例明确在 GetWorkspaceSize 阶段 SIGSEGV。六例各自的信号和阶段尚未回传，不能认定原因相同。

本次只读取旧日志并重放首例，不重新编译/安装算子，不跑性能，不更改 G001e 七文件。取证脚本只用 Python 标准库；gdb 不存在会明确记录 UNAVAILABLE，不安装依赖。

## 直接复制到同一云机

```bash
(
set -eo pipefail
cd /mnt/workspace/cann-ascendc-ops-collab
git -c http.version=HTTP/1.1 fetch origin main
source /home/developer/Ascend/cann-9.1.0/set_env.sh
SSG_DIAG_ROOT="$(mktemp -d /tmp/ssg2331_G002d_XXXXXX)"
git show origin/main:people/yuhongming-2026/StridedSliceGrad_2331/workdir/code/tests/ssg_diagnose_host.py > "$SSG_DIAG_ROOT/ssg_diagnose_host.py"
python3 -u "$SSG_DIAG_ROOT/ssg_diagnose_host.py" \
  --evidence /tmp/ssg2331_G002c_live \
  --output "$SSG_DIAG_ROOT/evidence" --device 0 \
  2>&1 | tee "$SSG_DIAG_ROOT/console.log"
)
```

命令从远端读取新脚本，从 `/tmp/ssg2331_G002c_live/runner_build/CMakeCache.txt` 的 OPP_ROOT 自动找到该 runner 对应的 vendor 和代码目录，不按时间戳猜目录。开始会打印 `RESOLVED_CODE`；第二次已知 G002c 的目录为 `ssg2331_g002c_20261202_152154`。无需切换旧工作目录，也不需要云机 push。对应构建目录及 `/tmp/ssg2331_G002c_live` 必须仍存在，不要删除原失败证据。

若构建记录缺失，脚本明确报错；只在核实后传 `--code <对应的 workdir/code>`。显式目录若与 runner 构建记录冲突，脚本会拒绝重放。CMakeCache 和链接命令一并归档。

控制台会直接显示六例的原始 returncode、最后阶段、完整 stderr，生成的 Tensor 接口头，首例重放阶段、实际 loader 绑定以及 gdb 栈。每次子进程至多 45 秒。全部原始文件保存在新目录，旧 case 只复制、不覆盖。原 runner、custom 库、生成源也归档，便于后续按具体地址定位。

## 回传

优先直接粘贴这次完整控制台文本；末尾会输出：

```text
DIAGNOSTIC_ARCHIVE=/tmp/ssg2331_G002d_XXXXXX/evidence.tar.gz
DIAGNOSTIC_RETURNCODE=...
```

若能下载，把这个归档的本地路径提供给本会话。原 `/tmp/ssg2331_G002c_live.tar.gz` 继续保留，里面有完整矩阵和构建证据。

`DIAGNOSTIC_RETURNCODE=0` 只表示取证流程完成；它不代表精度通过。`crash_stack_observed` 仅表示记录到故障信号和栈帧，不自动判断根因。无 gdb、工具超时或首例偶然成功，都不能打开性能阶段。

## 取证后的判断依据

- 六例原始 stderr 与 returncode：确认失败位置和信号，不能只读汇总状态。
- `loader_binding_highlights.log`、完整 `loader_trace.*`、`runner_ldd.log`、`gdb_backtrace.log`：核对实际加载路径、具体符号绑定和栈帧。
- `autogen/`、生成头、custom 库 SHA256 与源快照：核对 API 形态、生成代码和运行库是否一致。
- gdb 会记录 C++ throw 时的栈，继续到最终信号/退出；单个内部 throw 不能直接认定为故障根因。

本地 13 项工具测试通过，包含自动配对、冲突/缺记录/未知目录处理、原证据字节不变、超时/错误码保留、缺 gdb、归档与真实本机合成 C++ SIGSEGV 的 gdb 命令验证；均不属于 CANN/NPU 精度验证。
