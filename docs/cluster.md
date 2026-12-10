# 集群环境与登录（关键信息）

> 来源：实验室基础设施文档（2026-11 版）+ 我在 serverx40 上的实测。
> 凡标 **[实测]** 的是我在这台机器上验证过的；标 **[待验]** 的需要你在自己的 shell 里确认。

---

## 1. 机器与登录

| 项 | 内容 |
|---|---|
| 可用计算节点 | 40、41、42、43、46、47、49、50、52、53、54 |
| 内网 IP | `10.0.0.2xx`（xx = 机器编号） |
| 登录方式 | 路由器 `101.6.64.59` 的 `88xx` 端口转发到对应机器 |
| 例 | `ssh -p 8840 yanjc@101.6.64.59` |
| 前提 | 清华网环境；校外需 SSLVPN（deny.tsinghua.edu.cn） |
| 认证 | 仅公钥；初始密码 `HGzzAFW3`（首次登录改密，系统更新会重置） |
| **当前 agent 所在** | **[实测] `serverx40`，`10.0.0.240`** |
| GPU 实况 | **[实测] 8× RTX 4090 24 GB（24 564 MiB），驱动 565.57，CUDA 12.4 可用**；11-23 10:55 时 0/4 号卡被别人占（16.6 / 18.6 GB），**实际可用 6 卡** |

**含义**：我的 shell 在 40 号机上。`/home` 是**单机**的，所以我在 `/home/yanjc/jev-latent-loop` 里写的东西，41/42/… 看不到。任何要在别的节点上跑的东西，必须放共享盘。

## 2. 存储

### 2.0 目录规范（照搬 shiyh / lihx 的做法）

同组同学在 `/ssd/<用户名>/` 下的布局高度一致，我们沿用：

```
/ssd/yanjc/
├── anaconda3/        # conda 本体（shiyh、lihx 都在这）
├── envs/             # 每项目一个环境：env_awlt
├── models/           # 只放软链，指向 /ssd/common/LLMs，不复制权重
├── project/          # 代码（/ssd 不能 git clone -> 在 /home clone 后 cp 过来）
├── Data/             # 数据集
├── results/          # 指标、图、曲线
├── log/              # 训练日志、nohup.out
├── Software/         # 第三方二进制/脚本
├── tmp/              # TMPDIR（大，别放 /home）
├── pip_cache/        # PIP_CACHE_DIR
├── pip_tmp/          # 编译临时目录
├── hf_cache/         # HF_HOME
└── setup_server.sh   # 一键重建上述结构
```

要点：
- **缓存三件套必须重定向**（`HF_HOME`、`PIP_CACHE_DIR`、`TMPDIR`）。lihx 那台把 `pip_cache`、`pip_tmp`、`hf_cache` 都放在 `/ssd` 下，正是为了避免 `/home` 被写满——我们 `/home` 已经 100% 满了，这条不是优化是必需。
- `models/` 只建软链。`Qwen2.5-VL-7B` 一份 16.6 GB，复制进个人配额毫无意义。
- 环境放 `envs/env_awlt`。文档建议环境放 nvme（`/ssd` 小文件读慢），但 nvme 默认不开权限；先按惯例放 `/ssd`，若 import 明显慢再申请 nvme。

对应的本项目路径：

| 内容 | 路径 |
|---|---|
| 代码 | `/ssd/yanjc/project/awlt` |
| 数据（原始/图片/JSONL） | `/ssd/yanjc/Data/awlt/{raw,images,jsonl}` |
| 实验记录 | `/ssd/yanjc/results/awlt` |
| 日志 | `/ssd/yanjc/log/awlt` |
| HF 缓存 | `/ssd/yanjc/hf_cache` |
| 环境 | `/ssd/yanjc/envs/env_awlt` |

### 2.1 存储分层

| 位置 | 类型 | 配额 | 跨机可见 | 用途 |
|---|---|---|---|---|
| `/home/<user>` | 本地盘 | 小（**40 号机实测：100% 满，余 4.7 GB**） | ❌ | 只放代码草稿、临时文件 |
| `/ssd` | 新共享，固态 | **1 T（个人 500 G）** | ✅ | **代码 + 数据 + checkpoint 的主位置** |
| `/hdd` | 新共享，机械 | 无限额 | ✅ | 大件（图片原始包、多份 ckpt 备份） |
| `/mnt/nvme_share` | 旧共享，固态（挂在 54） | 快满 | ✅ | **推荐放 conda 环境**（小文件读写快），需申请权限 |
| `/mnt/nfs_share` | 旧共享，机械（挂在 35） | 快满 | ✅ | 默认不开权限，不用 |

**[实测]** `mount` 显示 `/ssd`、`/hdd` 在我这个 shell 里是 `ro`（NFS 导出就是只读），`/home/yanjc/jev-latent-loop` 是 `rw`。也就是说：**我能读到公共模型，但写不了共享盘**。写共享盘要你在自己的 shell 里做，或者给我一次提权（但 ro 是挂载属性，提权也改不了）。

**落位**：按 §2.0 的规范，`/ssd/yanjc/{project,Data,results,log,hf_cache}` + `/hdd/yanjc/awlt_backup`（原图与 ckpt 备份）。
`/ssd/common/LLMs` 已有全部权重，**不要复制模型**。

### 2.2 一键建目录

```bash
# 拷到目标机器后执行（我这边 /ssd 只读，跑不了）
bash setup_server.sh --dry-run   # 先看会做什么
bash setup_server.sh             # 真建
bash check_env.sh                # 8 项体检
```
脚本会：建 12 个目录 → 给 5 个模型建软链 → 往 `~/.bashrc` 写带标记的块（可重复执行，不会重复追加）→ 打印自检。

`check_env.sh` 的 8 项：目录与配额 / 代理 / 带宽探针 / GPU / Python 包 / 模型软链 / 数据 / 代码仓库。

## 3. 网络：无直连，全走代理，1 Mbps

| 项 | 内容 |
|---|---|
| 代理 | `export http_proxy=http://10.0.0.204:1080; export https_proxy=...`（1090 已弃用） |
| 带宽 | 文档标称 **1 Mbps**；**[实测 2026-11-23] 从 tuna 源与 hf-mirror 实得 13.7–90 MB/s**，1 Mbps 的限制在当前链路上不成立 |
| 直连 | **[实测] 关闭代理后 `huggingface.co` 与 `hf-mirror.com` 均连不上**（`Connection refused` / 000） |
| 镜像 | `export HF_ENDPOINT=https://hf-mirror.com`（**[实测]** 走代理可达，308 重定向正常） |

**关键认知修正**：文档说"大文件走镜像源"，但**镜像也必须经过代理**——直连镜像同样被拒。镜像能省的是回源路径。

**[实测]** 1 Mbps 的限制在 11 月的链路上已不成立：`curl` 单个 1 GB 文件跑出 13.7 MB/s，tuna 源 90 MB/s。
11.2 GB 的六件套实际下载时间约 **20 分钟**，不是文档暗示的 22 小时。**结论：数据体积不再是约束，MMMU/Mind2Web 都可以要。**

### 3.1 带宽预算（128 KB/s 折算）

| 数据 | 体积 | 预计耗时 |
|---|---|---|
| MMLU（文本） | 160 MB | ~21 min |
| ChartQA | ~400 MB | ~53 min |
| AI2D | ~500 MB | ~1.1 h |
| ScienceQA | ~600 MB | ~1.3 h |
| MMMU（图大） | ~1.2 GB | ~2.6 h |
| TextVQA（COCO） | ~5 GB | **~11 h → 放弃** |
| DocVQA | ~2 GB | **~4.4 h → 放弃** |
| Mind2Web 截图 | ~10 GB | **~22 h → 本期放弃** |

**先下 1.66 GB 四件套（MMLU+ChartQA+AI2D+ScienceQA）≈ 3.6 h，可一夜完成**；MMMU 放第二波。

**[待验]** 开跑前先做 20 MB 探针，量真实速率：
```bash
proxy_on
curl -o /dev/null -w '%{speed_download}\n' --max-time 30 \
  https://hf-mirror.com/datasets/lmms-lab/ChartQA/resolve/main/README.md
```
若实测 <80 KB/s，四件套要 5 h+，需要找管理员预下载。

## 4. 环境

- conda 自管；pip 走清华源（`pypi.tuna.tsinghua.edu.cn`）。
- `HF_HOME` **必须**指到共享盘（默认 `~/.cache/huggingface` 会把 4.7 GB 写满）。
- `apt install` 普通用户不可用，缺系统库找管理员。
- 新共享目录**不能 `git clone`**：先在 `/home` 克隆，再 `cp -r` 到 `/ssd`。
- 环境本体建议放 `/mnt/nvme_share/yanjc/envs`（`/ssd` 小文件读慢，import 会明显变慢）。

`.bashrc` 建议追加：
```bash
export http_proxy=http://10.0.0.204:1080
export https_proxy=http://10.0.0.204:1080
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/ssd/yanjc/awlt/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
alias proxy_on="export http_proxy=http://10.0.0.204:1080; export https_proxy=http://10.0.0.204:1080"
alias proxy_off="unset http_proxy; unset https_proxy"
```

## 5. 使用纪律

- **不要把小任务摊到多张卡上**：一卡一实验，占满显存或算力。本计划的 8 卡 DDP 是"单任务占满 8 卡"，合规；消融期改成"一卡一配置"也合规。
- 不要往 `/home` 放数据（配额小且不跨机）。
- 模型优先用 `/ssd/common/LLMs` 与 `/mnt/nvme_share/common/LLMs` 里现成的（见 [`env-inventory.md`](env-inventory.md) §8.1）。

## 6. 对计划的三条硬约束

1. **数据上限 1.7 GB**（四件套），MMMU 视带宽追加；TextVQA / DocVQA / Mind2Web 本期全部放弃 → **没有网页截图层**，论文只能定位"多模态判断题"，不能称"决策模型"。
2. **代码必须在 `/ssd/yanjc`**，否则换机器就丢；`/home` 只做草稿。
3. **下载是一次性长任务**（3.6 h+），必须用 `nohup`/`tmux` 挂后台，并做断点续传（`huggingface-cli download --resume-download`）。

## 7. 待你确认的事项

- [ ] `/ssd/yanjc` 是否可写（我这里是 ro，你的登录 shell 应该 rw）
- [ ] `/mnt/nvme_share/yanjc` 是否开了权限（决定 conda 环境放哪）
- [ ] 哪台机器是 8×4090（40 号机上 `nvidia-smi` 在我这里不可用）
- [ ] 是否已有同学下过 MMLU/ChartQA/AI2D/ScienceQA（可直接 copy 省 3.6 h）
