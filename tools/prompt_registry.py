"""决策提示词注册表：版本化、禁止原地修改、可按 sha256 追溯。

约定
- 每个版本一个文件（v1.md、v2.md…），内容就是提示词全文，元数据全部在 manifest.json。
- manifest 记录每个版本的 sha256；加载时逐字节校验，文件和登记不一致直接报错，
  这样"原地改提示词"会立刻失败，必须新增版本文件并登记。
- 晋升新版本时在 manifest 里补 parent / changelog / metrics，再切 active；
  被证伪的版本留在表里作为反例，不删除。
- 切 active 必须带批准凭据（版本号 + 来源 + 批准人 + 批准声明），缺一项拒绝；冻结期只放行回退。
  凭据写进该版本 metrics.activation 与知识账本，来源区分 auto（门禁自动晋升）、manual（人工批准）、
  rollback（复验/引证失败回退）。
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

FORMAT = "harness.prompt-registry.v1"
ROOT = Path(__file__).resolve().parents[1] / "prompts" / "decision"
ACTIVATION_SOURCES = ("auto", "manual", "rollback")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def workspace_of(root):
    """注册表目录 <ws>/prompts/<channel>/<line> → 工作区根；不是这个结构就把 root 本身当工作区。"""
    root = Path(root)
    if len(root.parents) >= 3 and root.parents[1].name == "prompts":
        return root.parents[2]
    return root


def freeze_path(root=None):
    return workspace_of(Path(root or ROOT)) / "state" / "prompt_evolution" / "evolve_freeze.json"


def is_frozen(root=None):
    return freeze_path(root).exists()


def make_credential(version, source, approved_by, approval, reason=None):
    """构造切换 active 的批准凭据；version 必须与要切换到的版本一致，否则 activate 拒绝。"""
    if source not in ACTIVATION_SOURCES:
        raise ValueError("credential source must be one of %s" % (ACTIVATION_SOURCES,))
    return {"version": version, "source": source, "approved_by": approved_by,
            "approval": approval, "reason": reason, "at": _now()}


def _check_credential(credential, name, root):
    """凭据校验：版本号对得上、来源合法、批准人与批准声明都不为空；冻结期只放行回退。"""
    if not isinstance(credential, dict):
        raise ValueError("切换 active 需要批准凭据（version/source/approved_by/approval）：%r" % (credential,))
    if credential.get("version") != name:
        raise ValueError("批准凭据的版本号 %r 与要切换到的版本 %r 不一致" % (credential.get("version"), name))
    source = credential.get("source")
    if source not in ACTIVATION_SOURCES:
        raise ValueError("批准凭据的 source 必须是 %s 之一，实得 %r" % ("/".join(ACTIVATION_SOURCES), source))
    for field in ("approved_by", "approval"):
        value = credential.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("批准凭据缺少 %s（来源 %s）" % (field, source))
    frozen = is_frozen(root)
    if frozen and source != "rollback":
        raise ValueError("自动晋升已冻结（%s）：source=%s 不允许切换 active，只有回退可以" % (
            freeze_path(root), source))
    return dict(credential, at=credential.get("at") or _now(), frozen=frozen)


def _append_ledger(root, manifest, previous, name, checked, digest):
    """凭据写进知识账本：自动晋升与人工批准、回退各是一条，可反查。"""
    path = workspace_of(root) / "state" / "knowledge_ledger.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": checked["at"], "action": "prompt_activation",
           "channel": manifest.get("channel"), "line": manifest.get("line"),
           "from": previous, "to": name, "version_sha256": digest,
           "source": checked["source"], "approved_by": checked["approved_by"],
           "approval": checked["approval"], "reason": checked.get("reason"), "frozen": checked.get("frozen")}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row



def user_prompt(observation):
    """观测 → user 消息。提示词轨评测与决策模型训练/推理都必须用它，保证 SFT 与推理同一格式。"""
    payload = {k: v for k, v in observation.items() if not k.startswith("_")}
    return "观测（JSON）：\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n\n请输出决策 JSON。"


def _digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _slug(name):
    if not isinstance(name, str) or not name or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789-_." for ch in name):
        raise ValueError("prompt version must be a plain slug like v1")
    return name


def load_manifest(root=None):
    path = Path(root or ROOT) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError("unsupported prompt registry format: %r" % manifest.get("format"))
    return manifest


def load(version=None, root=None):
    """返回 {version, sha256, text, parent, metrics}；未指定版本时取 manifest 的 active。"""
    root = Path(root or ROOT)
    manifest = load_manifest(root)
    name = _slug(version or manifest.get("active") or "")
    entry = (manifest.get("versions") or {}).get(name)
    if entry is None:
        raise ValueError("prompt version is not registered: %s" % name)
    raw = (root / entry["file"]).read_bytes()
    digest = _digest(raw)
    if digest != entry["sha256"]:
        raise ValueError("prompt %s drifted from registry: file=%s manifest=%s" % (name, digest, entry["sha256"]))
    return {"version": name, "sha256": digest, "text": raw.decode("utf-8"),
            "parent": entry.get("parent"), "metrics": entry.get("metrics")}


def verify(root=None):
    """全量校验；返回问题列表，空列表表示注册表自洽。"""
    root = Path(root or ROOT)
    manifest = load_manifest(root)
    versions = manifest.get("versions") or {}
    problems = []
    for name in sorted(versions):
        try:
            load(name, root)
        except (ValueError, OSError) as exc:
            problems.append("%s: %s" % (name, exc))
    if manifest.get("active") not in versions:
        problems.append("active version is not registered: %r" % manifest.get("active"))
    return problems


def register(name, text, parent=None, changelog="", metrics=None, activate=False, root=None,
             credential=None):
    """新增一个版本；已存在同名版本或同名文件一律拒绝，绝不覆盖。

    activate=True 走和 activate() 同一条带凭据的切换路径（缺省按门禁自动晋升 source=auto）。
    """
    root = Path(root or ROOT)
    name = _slug(name)
    manifest = load_manifest(root)
    if name in (manifest.get("versions") or {}):
        raise ValueError("prompt version already registered: %s" % name)
    target = root / (name + ".md")
    if target.exists():
        raise ValueError("prompt file already exists: %s" % target.name)
    raw = text.encode("utf-8")
    target.write_bytes(raw)
    manifest.setdefault("versions", {})[name] = {
        "file": target.name, "sha256": _digest(raw), "parent": parent,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "changelog": changelog, "metrics": metrics,
        "chars": len(text), "token_estimate": max(1, len(text) // 3),
    }
    _save(manifest, root)
    if activate:
        _switch_active(name, root, credential or make_credential(
            name, "auto", "gate", changelog or "门禁通过，自动晋升"))
    return load_manifest(root)["versions"][name]


def _save(manifest, root):
    (Path(root) / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def record_metrics(name, metrics, root=None):
    """给已登记版本补评估指标（基线回填、回滚标记）；只改 metrics，不动正文与 sha256。"""
    root = Path(root or ROOT)
    manifest = load_manifest(root)
    entry = (manifest.get("versions") or {}).get(_slug(name))
    if entry is None:
        raise ValueError("prompt version is not registered: %s" % name)
    entry["metrics"] = {**(entry.get("metrics") or {}), **metrics}
    _save(manifest, root)
    return entry["metrics"]


def _switch_active(name, root, credential):
    name = _slug(name)
    load(name, root)
    manifest = load_manifest(root)
    checked = _check_credential(credential, name, root)
    previous = manifest.get("active")
    entry = manifest["versions"][name]
    entry["metrics"] = {**(entry.get("metrics") or {}), "activation": checked}
    manifest["active"] = name
    _save(manifest, root)
    _append_ledger(root, manifest, previous, name, checked, entry["sha256"])
    return {"active": name, "previous": previous, "credential": checked}


def activate(name, root=None, credential=None):
    """切换 active：人工批准、门禁自动晋升、复验回退都走这里。

    必须带凭据（候选版本号 + 来源 + 批准人 + 批准声明），缺一项拒绝；冻结期只放行 source=rollback，
    否则复验该退的退不了。凭据写进该版本 metrics.activation 与知识账本，返回 {active, previous, credential}。
    """
    return _switch_active(name, Path(root or ROOT), credential)
