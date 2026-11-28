"""校验提示词/规则所引证据的专业性：来源可追溯、正文可复算、用法过门禁。

三道检查
1. 来源存在且未被篡改：corpus 文件 sha256 必须等于 knowledge_base/manifest.json 登记值；
2. 断言可核验：claim 的 must_contain 关键词必须原文出现在该 corpus 文本里（大小写不敏感）；
3. 用法有证据：claim.used_in 指向的提示词版本必须在注册表登记，且 metrics.gate.passed 为真
   （即已在冻结 dev 切片上通过准确率/收益、schema、token 三项门禁）。

任何一条失败都退出码 1；结果写 state/prompt_evolution/sources.json，便于审计。
自进化闭环在末端调用 verify()：本轮有采纳而这里不过，active 会被回滚。

用法
    python tools/verify_prompt_sources.py            # 校验本仓库
    python tools/verify_prompt_sources.py --root DIR # 校验指定工作区
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "knowledge_base"
CLAIMS = ROOT / "prompts" / "decision" / "sources.json"
REGISTRY = ROOT / "prompts" / "decision" / "manifest.json"
REPORT = ROOT / "state" / "prompt_evolution" / "sources.json"


def use_root(root):
    """把校验路径切到指定根目录（缺省为本仓库根；多工作区与测试用）。"""
    global ROOT, KB, CLAIMS, REGISTRY, REPORT
    ROOT = Path(root)
    KB = ROOT / "knowledge_base"
    CLAIMS = ROOT / "prompts" / "decision" / "sources.json"
    REGISTRY = ROOT / "prompts" / "decision" / "manifest.json"
    REPORT = ROOT / "state" / "prompt_evolution" / "sources.json"


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def verify(claims_path=None, report_path=None, registry=None):
    """逐条校验 claim，返回报告 dict；failed 为 0 表示全部通过。
    registry：claim.used_in 所指版本所在的提示词注册表（缺省 decision；submission 通道传它自己的）。"""
    claims_path = Path(claims_path or CLAIMS)
    spec = json.loads(claims_path.read_text(encoding="utf-8"))
    if spec.get("format") != "harness.prompt-sources.v1":
        raise SystemExit("unsupported claims format: %r" % spec.get("format"))
    manifest = {entry["id"]: entry for entry in
                json.loads((KB / "manifest.json").read_text(encoding="utf-8")).get("entries", [])}
    registry = json.loads(Path(registry or REGISTRY).read_text(encoding="utf-8")).get("versions", {})

    results, problems = [], []
    for claim in spec.get("claims", []):
        source_id = claim["corpus_source"]
        entry = manifest.get(source_id)
        path = KB / "corpus" / (source_id + ".txt")
        item = {"id": claim["id"], "source": source_id, "ok": True, "issues": []}

        if entry is None or not path.exists():
            item["issues"].append("corpus 缺失：%s" % source_id)
        else:
            raw = path.read_bytes()
            if digest(raw) != entry.get("sha256"):
                item["issues"].append("sha256 与 manifest 不一致")
            text = raw.decode("utf-8", errors="replace").lower()
            missing = [word for word in claim.get("must_contain", []) if word.lower() not in text]
            if missing:
                item["issues"].append("关键词未命中：%s" % ", ".join(missing))
            item["chars"] = len(raw)

        used = claim.get("used_in")
        if used:
            version = registry.get(used)
            if version is None:
                item["issues"].append("提示词版本未登记：%s" % used)
            elif not ((version.get("metrics") or {}).get("gate") or {}).get("passed"):
                item["issues"].append("提示词版本 %s 未通过冻结基准门禁" % used)
            else:
                item["prompt_sha256"] = version.get("sha256")

        item["ok"] = not item["issues"]
        if not item["ok"]:
            problems.extend("%s: %s" % (claim["id"], issue) for issue in item["issues"])
        results.append(item)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "claims": len(results), "passed": sum(1 for item in results if item["ok"]),
        "failed": len(problems), "problems": problems, "results": results,
    }
    target = Path(report_path or REPORT)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", default=None, help="claim 登记表（缺省 prompts/decision/sources.json）")
    parser.add_argument("--report", default=None, help="报告输出路径（缺省 state/prompt_evolution/sources.json）")
    parser.add_argument("--registry", default=None, help="claim.used_in 所在的提示词注册表（缺省 prompts/decision）")
    parser.add_argument("--root", default=None, help="工作区根目录（缺省为本仓库）")
    args = parser.parse_args(argv)
    if args.root:
        use_root(args.root)
    report = verify(args.claims, args.report, args.registry)
    print(json.dumps({"claims": report["claims"], "passed": report["passed"],
                      "failed": report["failed"], "problems": report["problems"]}, ensure_ascii=False, indent=2))
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
