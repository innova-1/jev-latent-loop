"""tracking.py —— wandb 封装 + 结果登记表（registry.jsonl）。

约定（ADR-040）：
  project=jev-latent-loop；group=阶段；name=run_id；日志目录固定 $AWT_ROOT/log/awlt/wandb（/home 空间紧）。
  在线初始化失败自动退回 offline，并打印 `wandb sync` 命令，不阻塞训练。
  仓库不是 git 仓库，所以用 code_fingerprint() 记录代码版本。
"""
from __future__ import annotations
import fcntl, getpass, hashlib, json, os, socket, time
from pathlib import Path

from . import paths

PROJECT = "jev-latent-loop"


class Tracker:
    """wandb run 的薄封装；run=None 时所有调用都是空操作（非 rank0 或关闭时）。"""

    def __init__(self, run=None, mode: str = "disabled"):
        self.run, self.mode = run, mode

    @property
    def url(self) -> str:
        return getattr(self.run, "url", "") or ""

    def log(self, data: dict, step: int | None = None):
        if self.run is not None:
            self.run.log(data, step=step)

    def summary(self, data: dict):
        if self.run is not None:
            for k, v in data.items():
                self.run.summary[k] = v

    def table(self, name: str, columns: list, rows: list):
        if self.run is not None:
            import wandb
            self.run.log({name: wandb.Table(columns=columns, data=rows)})

    def file(self, path, name: str | None = None, kind: str = "results"):
        """把结果文件（逐样本预测等，不含图片）作为 artifact 上传。"""
        if self.run is not None:
            import wandb
            art = wandb.Artifact(name or Path(path).stem, type=kind)
            art.add_file(str(path))
            self.run.log_artifact(art)

    def finish(self):
        if self.run is not None:
            self.run.finish()


def init_tracker(run_id: str, group: str, config: dict, tags=(), job_type: str = "train",
                 mode: str | None = None, enabled: bool = True) -> Tracker:
    """enabled=False（如非 rank0）返回空操作 Tracker。"""
    if not enabled:
        return Tracker(None, "disabled")
    mode = mode or os.environ.get("WANDB_MODE") or "online"
    if mode == "disabled":
        return Tracker(None, "disabled")
    paths.WANDB_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WANDB_DIR", str(paths.WANDB_DIR))
    os.environ.setdefault("WANDB_CACHE_DIR", str(paths.ROOT / "tmp" / "wandb_cache"))
    os.environ.setdefault("WANDB_CONFIG_DIR", str(paths.ROOT / "tmp" / "wandb_config"))
    import wandb

    def _init(m):
        return wandb.init(project=PROJECT, group=group, name=run_id, tags=list(tags), config=config,
                          job_type=job_type, dir=str(paths.WANDB_DIR), mode=m,
                          settings=wandb.Settings(init_timeout=90))
    try:
        run = _init(mode)
        print(f"[wandb] {mode} {getattr(run, 'url', '')}", flush=True)
        return Tracker(run, mode)
    except Exception as e:
        print(f"[wandb] {mode} 初始化失败（{type(e).__name__}: {e}），退回 offline；"
              f"之后用 `wandb sync {paths.WANDB_DIR}/wandb/offline-run-*` 补传", flush=True)
        try:
            return Tracker(_init("offline"), "offline")
        except Exception as e2:
            print(f"[wandb] offline 也失败，只写日志文件：{e2}", flush=True)
            return Tracker(None, "disabled")


def file_sha1(path, n_bytes: int | None = None) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(n_bytes) if n_bytes else f.read())
    return h.hexdigest()[:12]


def code_fingerprint() -> str:
    """jev/、train/、eval/ 下所有 .py 的内容哈希（仓库无 git 时用来标识代码版本）。"""
    h = hashlib.sha1()
    for d in ("jev", "train", "eval"):
        for p in sorted((paths.REPO / d).rglob("*.py")):
            h.update(str(p.relative_to(paths.REPO)).encode()); h.update(p.read_bytes())
    return h.hexdigest()[:12]


def append_registry(entry: dict, registry: Path | None = None) -> dict:
    """向 registry.jsonl 追加一行（带文件锁，单次写入）。必填 run_id，其余自由字段。"""
    if "run_id" not in entry:
        raise ValueError("registry 条目必须有 run_id")
    registry = registry or paths.REGISTRY
    registry.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(),
           "user": getpass.getuser(), "code": code_fingerprint(), **entry}
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with open(registry, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line)
        fcntl.flock(f, fcntl.LOCK_UN)
    return row
