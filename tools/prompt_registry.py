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
VERIFICATION_FIELDS = ("condition", "parent", "checkpoint")


def _valid_verification(verification):
    """复验条件必须可证伪：判据 condition、不成立时退回的已登记版本 parent、到期点 checkpoint。

    baseline 可选（有实测读数时给 {best_rate, utility_mean}），与 prompt_gate.evaluate_verification
    的机读评估同构；缺 baseline 的条件仍挂账，等带读数的下一次登记再机读兑现。
    """
    if not isinstance(verification, dict):
        return False
    for field in VERIFICATION_FIELDS:
        value = verification.get(field)
        if not isinstance(value, str) or not value.strip():
            return False
    baseline = verification.get("baseline")
    if baseline is not None and not (isinstance(baseline, dict)
                                      and all(key in baseline for key in ("best_rate", "utility_mean"))):
        return False
    return True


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


def _ledger_path(root):
    return workspace_of(Path(root)) / "state" / "knowledge_ledger.jsonl"


def _freeze_ledger_rows(root):
    """知识账本里的冻结状态行（prompt_freeze / prompt_unfreeze），按写入顺序。"""
    path = _ledger_path(root)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)          # 账本损坏即异常，不做静默容错
        if isinstance(row, dict) and row.get("action") in ("prompt_freeze", "prompt_unfreeze"):
            rows.append(row)
    return rows


def _append_ledger_row(root, row):
    path = _ledger_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def freeze_state(root=None):
    """冻结状态以知识账本为单点记账：最后一条 freeze/unfreeze 决定是否冻结。

    evolve_freeze.json 必须存在且内容 sha 与账本记账一致；文件缺失、被改、或账本说已解冻但文件仍在，
    都判为篡改/失配异常（删除文件不再等于解冻），只能走显式 unfreeze。
    """
    root = Path(root or ROOT)
    rows = _freeze_ledger_rows(root)
    path = freeze_path(root)
    if not rows:
        if path.exists():
            raise ValueError("冻结文件存在但知识账本没有 freeze 记账（未经记账的冻结）：%s" % path)
        return {"frozen": False, "path": str(path), "sha256": None}
    last = rows[-1]
    if last.get("action") == "prompt_unfreeze":
        if path.exists():
            raise ValueError("账本已解冻但冻结文件仍在（文件与账本不一致）：%s" % path)
        return {"frozen": False, "path": str(path), "sha256": None, "ledger": last}
    if not path.exists():
        raise ValueError("账本记账为冻结但文件缺失（删除文件不再解冻，疑似绕闸门）：%s；只能用显式 unfreeze" % path)
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    if last.get("sha256") != digest:
        raise ValueError("冻结文件 sha 与账本记账不一致（疑似篡改）：记账=%s 实际=%s" % (last.get("sha256"), digest))
    return {"frozen": True, "path": str(path), "sha256": digest, "ledger": last}


def is_frozen(root=None):
    state = freeze_state(root)
    return bool(state["frozen"])


def freeze(by="operator", reason="", root=None):
    """显式冻结：写 evolve_freeze.json 并在知识账本记账（含文件 sha）；已冻结则原样返回。"""
    root = Path(root or ROOT)
    state = freeze_state(root)
    if state["frozen"]:
        return state
    path = freeze_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"at": _now(), "by": by, "reason": reason}
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    _append_ledger_row(root, {"ts": _now(), "action": "prompt_freeze", "by": by, "reason": reason,
                              "file": str(path), "sha256": digest, "payload": payload})
    return freeze_state(root)


def unfreeze(by="operator", reason="", root=None):
    """显式解冻：先在账本记 unfreeze 行，再删文件；账本与文件失配时拒绝执行。"""
    root = Path(root or ROOT)
    state = freeze_state(root)          # 失配/被删即异常，不给静默解冻
    if not state["frozen"]:
        return state
    path = freeze_path(root)
    _append_ledger_row(root, {"ts": _now(), "action": "prompt_unfreeze", "by": by, "reason": reason,
                              "file": str(path), "sha256": state["sha256"]})
    path.unlink()
    return freeze_state(root)


def make_credential(version, source, approved_by, approval, reason=None, verification=None):
    """构造切换 active 的批准凭据；version 必须与要切换到的版本一致，否则 activate 拒绝。

    verification 是可证伪的复验条件（condition=判据、parent=不成立时退回的已登记版本、
    checkpoint=到期点，baseline 可选给实测读数）：候选启用、人工激活、回退都是状态变更，
    必须挂一条，防止"启用即终点"没有兜底。
    """
    if source not in ACTIVATION_SOURCES:
        raise ValueError("credential source must be one of %s" % (ACTIVATION_SOURCES,))
    if not _valid_verification(verification):
        raise ValueError("切换 active 需要可证伪的复验条件（condition/parent/checkpoint）：%r" % (verification,))
    return {"version": version, "source": source, "approved_by": approved_by,
            "approval": approval, "reason": reason, "at": _now(), "verification": dict(verification)}


def _check_credential(credential, name, root):
    """凭据校验：版本号对得上、来源合法、批准人与批准声明都不为空、复验条件可证伪；冻结期只放行回退。"""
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
    verification = credential.get("verification")
    if not _valid_verification(verification):
        raise ValueError("状态变更必须挂可证伪的复验条件（condition/parent/checkpoint）：%r" % (verification,))
    target = verification.get("parent")
    if target not in (load_manifest(root).get("versions") or {}):
        raise ValueError("复验退回目标 %r 未在注册表登记" % (target,))
    frozen = is_frozen(root)
    if frozen and source != "rollback":
        raise ValueError("自动晋升已冻结（%s）：source=%s 不允许切换 active，只有回退可以" % (
            freeze_path(root), source))
    return dict(credential, at=credential.get("at") or _now(), frozen=frozen)


def _append_ledger(root, manifest, previous, name, checked, digest):
    """凭据写进知识账本：自动晋升与人工批准、回退各是一条，可反查；复验条件随行落账。"""
    path = workspace_of(root) / "state" / "knowledge_ledger.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": checked["at"], "action": "prompt_activation",
           "channel": manifest.get("channel"), "line": manifest.get("line"),
           "from": previous, "to": name, "version_sha256": digest,
           "source": checked["source"], "approved_by": checked["approved_by"],
           "approval": checked["approval"], "reason": checked.get("reason"), "frozen": checked.get("frozen"),
           "verification": checked.get("verification")}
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
            name, "auto", "gate", changelog or "门禁通过，自动晋升",
            verification={"condition": "best_rate >= 晋升时基线，且 utility_mean >= 基线 - 0.02",
                          "parent": parent or name, "checkpoint": "next_evolution_run_on_this_line"}))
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
    metrics = entry.get("metrics") or {}
    # 已了结（failed/passed/cancelled）的复验条件移入 verification_history 保留，不被新激活覆盖；
    # 回退再激活同一版本时，刚判定的失败记录仍可反查。
    if isinstance(metrics.get("verification"), dict) and metrics["verification"].get("status") != "pending":
        metrics.setdefault("verification_history", []).append(metrics["verification"])
    verification = {"status": "pending", **dict(checked["verification"])}
    entry["metrics"] = {**metrics, "activation": checked, "verification": verification}
    manifest["active"] = name
    _save(manifest, root)
    _append_ledger(root, manifest, previous, name, checked, entry["sha256"])
    return {"active": name, "previous": previous, "credential": checked}


def rollback_verification(target, root=None, condition=None):
    """给回退目标构造复验条件：目标在到期点的同线回放中不低于自身登记基线，不成立按其 parent 继续退。"""
    root = Path(root or ROOT)
    manifest = load_manifest(root)
    versions = manifest.get("versions") or {}
    entry = versions.get(target) or {}
    revert_to = entry.get("parent") if entry.get("parent") in versions else target
    return {"condition": condition or ("回滚目标 %s 在到期点的同线回放中不低于其登记基线"
                                        "（best_rate 与 utility 均不回撤超容差）；不成立则按本条退回 %s" % (target, revert_to)),
            "parent": revert_to, "checkpoint": "next_evolution_run_on_this_line"}


def activate(name, root=None, credential=None):
    """切换 active：人工批准、门禁自动晋升、复验回退都走这里。

    必须带凭据（候选版本号 + 来源 + 批准人 + 批准声明），缺一项拒绝；冻结期只放行 source=rollback，
    否则复验该退的退不了。凭据写进该版本 metrics.activation 与知识账本，返回 {active, previous, credential}。
    """
    return _switch_active(name, Path(root or ROOT), credential)
