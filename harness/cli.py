from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .data import make_synthetic_dataset


def _cmd_init_data(args) -> int:
    cfg = load_config(args.config)
    info = make_synthetic_dataset(cfg.paths.data_dir, n=args.n, shards=args.shards, seed=args.seed)
    print(json.dumps({"reference": str(info["reference"]), "streams": [str(p) for p in info["streams"]]}, ensure_ascii=False, indent=2))
    return 0


def _cmd_run(args) -> int:
    from .loop import Harness

    cfg = load_config(args.config)
    harness = Harness(cfg)
    summaries = harness.run(args.cycles)
    for s in summaries:
        gate = s.get("gate") or {}
        gate_label = "n/a" if s.get("gate") is None else ("pass" if gate.get("passed") else "reject")
        print(
            f"[cycle {s['cycle']}] drift={s['drift']['severity']}({s['drift']['score']}) "
            f"cause={s['diagnosis']['cause']} promoted={s['promoted']} "
            f"gate={gate_label} champion={s['champion']}"
        )
    print(json.dumps(harness.status(), ensure_ascii=False, indent=2))
    return 0


def _cmd_status(args) -> int:
    from .loop import Harness

    cfg = load_config(args.config)
    print(json.dumps(Harness(cfg).status(), ensure_ascii=False, indent=2))
    return 0


def _cmd_rollback(args) -> int:
    from .loop import Harness

    cfg = load_config(args.config)
    version = Harness(cfg).force_rollback(args.reason)
    print(json.dumps({"rolled_back_to": version}, ensure_ascii=False))
    return 0 if version else 1


def _cmd_records(args) -> int:
    cfg = load_config(args.config)
    from .records import RecordStore

    store = RecordStore(cfg.paths.record_path)
    rows = store.load()
    if args.csv:
        import pandas as pd

        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"导出 {len(rows)} 条到 {args.csv}")
    print(json.dumps(store.summary(), ensure_ascii=False, indent=2))
    return 0


def _cmd_detectors(args) -> int:
    """19 条漂移检测器：默认打印注册表；给 CSV 时跑参考集 vs 流数据（只在 train 阶段）。"""
    from . import detectors

    if not args.reference and not args.stream:
        print(json.dumps(detectors.table(), ensure_ascii=False, indent=2))
        return 0

    import pandas as pd

    from .data import feature_columns

    cfg = load_config(args.config)
    ref_path = Path(args.reference) if args.reference else cfg.paths.reference_csv
    stream_path = Path(args.stream) if args.stream else cfg.paths.data_dir / "stream_01.csv"
    ref = pd.read_csv(ref_path)
    stream = pd.read_csv(stream_path)
    cols = [c for c in feature_columns(ref, cfg) if c in stream.columns]
    if not cols:
        print(json.dumps({"error": "参考集与流数据没有共同的数值列",
                          "reference": str(ref_path), "stream": str(stream_path)},
                         ensure_ascii=False, indent=2))
        return 1

    detectors.reset_default_registry()
    report = detectors.run(
        ref[cols].to_numpy(dtype=float),
        stream[cols].to_numpy(dtype=float),
        stage="train",
        labels_train=None,
        labels_val=None,
    )
    print(json.dumps({"reference": str(ref_path), "stream": str(stream_path),
                      "features": cols, **report}, ensure_ascii=False, indent=2))
    return 0


def _cmd_doctor(args) -> int:
    cfg = load_config(args.config)
    checks: dict[str, str] = {}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "yaml", "joblib"):
        try:
            __import__(mod)
            checks[mod] = "ok"
        except Exception:
            checks[mod] = "missing"
    for mod in ("optuna", "mlflow", "evidently", "nannyml", "dspy"):
        try:
            __import__(mod)
            checks[mod] = "available"
        except Exception:
            checks[mod] = "optional-missing"

    from .llm import LLMClient
    from .budget import BudgetLedger

    ledger = BudgetLedger(cfg.budget, cfg.paths.budget_path)
    llm = LLMClient(cfg.llm, ledger)
    checks["llm"] = "mock" if cfg.llm.mode == "mock" else ("configured" if llm.available else "off")
    checks["pytrio"] = json.dumps(llm.pytrio_status(), ensure_ascii=False)
    checks["reference_csv"] = "ok" if cfg.paths.reference_csv.exists() else "missing"
    checks["streams"] = str(len(list(cfg.paths.data_dir.glob(cfg.paths.stream_glob))))
    print(json.dumps({"checks": checks, "budget": ledger.summary()}, ensure_ascii=False, indent=2))
    return 0 if checks["reference_csv"] == "ok" else 1


def _cmd_init_manifest(args) -> int:
    """重新生成核心编排文件 manifest —— 开发者手动修改核心后用这个命令重新签名。"""
    from .manifest import write_manifest, compute_manifest

    path = write_manifest()
    manifest = compute_manifest()
    print(json.dumps({
        "manifest": str(path),
        "generated_at": manifest["generated_at"],
        "files": manifest["files"],
        "note": "已重新签名。policy 层无权执行此命令。",
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_export_patch(args) -> int:
    """赛后一键导出：git diff baseline-v1 生成 patch + manifest 快照。"""
    import subprocess
    from .manifest import compute_manifest

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # patch
    patch = subprocess.run(
        ["git", "diff", "baseline-v1", "--", "."],
        capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[1]),
    )
    (out_dir / "code_patch.diff").write_text(patch.stdout if patch.returncode == 0 else "", encoding="utf-8")
    # manifest 快照
    manifest = compute_manifest()
    import json as _json
    (out_dir / "core_manifest_at_export.json").write_text(_json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "out_dir": str(out_dir),
        "code_patch": str(out_dir / "code_patch.diff"),
        "core_manifest": str(out_dir / "core_manifest_at_export.json"),
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_lessons(args) -> int:
    """Kapso 经验库：查看索引 / 证据 / 探针队列，或退役某张卡。"""
    from .lesson_bank import LessonBank

    cfg = load_config(args.config)
    bank = LessonBank(cfg.paths.lessons_dir, cfg.lessons.harness_coord)
    if args.retire:
        card = bank.bank.retire(args.retire, args.reason)
        print(json.dumps({"retired": card.name}, ensure_ascii=False))
        return 0
    payload = {
        "summary": bank.summary(),
        "index": bank.bank.render_index({"harness": cfg.lessons.harness_coord}, top_k=args.top_k)["text"],
        "probe_queue": bank.bank.compile_probe_queue() if args.probes else None,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_evolve(args) -> int:
    """OpenEvolve 岛屿种群：查看策略搜索的 archive / 岛 / 精英。"""
    from .evolve import PolicyEvolver

    cfg = load_config(args.config)
    evolver = PolicyEvolver(
        mutable=list(cfg.policy_mutable),
        state_path=cfg.paths.evolve_path,
        seed=cfg.loop.seed,
    )
    print(json.dumps({
        "stats": evolver.stats(),
        "top": [
            {"id": p.id, "score": p.score, "island": p.island, "policy": p.policy, "changes": p.changes}
            for p in evolver.db.top(args.top_k)
        ],
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_bench(args) -> int:
    from .integrations.bench import run_task

    print(json.dumps(run_task(args.task, args.work), ensure_ascii=False, indent=2))
    return 0


def _cmd_inspect(args) -> int:
    from .integrations.tracking import run_inspect_eval

    print(json.dumps(run_inspect_eval(args.out), ensure_ascii=False, indent=2))
    return 0


def _cmd_dvc(args) -> int:
    from .integrations import repro

    root = Path(__file__).resolve().parents[1]
    if args.action == "init":
        out = repro.ensure_repo(root)
    elif args.action == "track":
        out = repro.track(args.paths or ["data"], root)
    elif args.action == "pipeline":
        out = {"dvc_yaml": str(repro.write_pipeline(root))}
    elif args.action == "repro":
        out = repro.reproduce(root, args.stage)
    else:
        out = repro.status(root)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.action == "track":
        return 0 if all(t.get("status") == "ok" for t in out.get("tracked", [])) else 1
    return 0 if out.get("status") in ("ok", "already-initialized") else 1


def _cmd_finetune(args) -> int:
    """LlamaFactory：把参考集导成 SFT jsonl + 生成配置，可选真拉起训练。"""
    import pandas as pd

    from .integrations import finetune

    cfg = load_config(args.config)
    data_dir = Path(args.out).resolve()
    frame = pd.read_csv(cfg.paths.reference_csv)
    feats = [c for c in frame.columns if c not in (cfg.target, cfg.id_column)]
    finetune.export_sft_jsonl(frame, data_dir / "train.jsonl", feats, cfg.target)
    finetune.write_dataset_info(data_dir)
    config_path = finetune.write_config(data_dir, data_dir / "sft.yaml", base_model=args.base_model)
    out = {"config": str(config_path), **finetune.launch(config_path, dry_run=not args.train)}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def _cmd_integrations(args) -> int:
    from .integrations import status, summary_text

    print(summary_text())
    print(json.dumps(status(), ensure_ascii=False, indent=2))
    return 0


def _cmd_pytrio(args) -> int:
    """PyTRIO 连通性自检：SDK / Key / 可用模型，可选真发一次采样。"""
    from .budget import BudgetLedger
    from .llm import LLMClient

    cfg = load_config(args.config)
    llm = LLMClient(cfg.llm, BudgetLedger(cfg.budget, cfg.paths.budget_path))
    out: dict = {"status": llm.pytrio_status()}
    if args.query:
        try:
            import pytrio as trio

            service = trio.ServiceClient()
            out["supported_models"] = service.get_supported_models()
        except Exception as exc:  # noqa: BLE001 - 自检命令只报告，不抛出
            out["query_error"] = f"{type(exc).__name__}: {exc}"
    if args.prompt:
        reply = llm.chat("你是一个简洁的工业运维助手。", args.prompt, max_tokens=64)
        out["reply"] = reply
        out["llm_stats"] = llm.stats()
        out["last_error"] = llm.last_error
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if (not args.prompt or out.get("reply")) else 1


def _cmd_agent(args) -> int:
    """AIDE 式编码 agent：受限工具改代码 + 评估 + 方案树归档。"""
    from .agent import CodingAgent
    from .budget import BudgetLedger
    from .llm import LLMClient

    cfg = load_config(args.config)
    ledger = BudgetLedger(cfg.budget, cfg.paths.budget_path)
    llm = LLMClient(cfg.llm, ledger)
    seeded = None
    if args.seed_from:
        from .agent import seed_workspace

        try:
            seeded = seed_workspace(args.seed_from, args.workdir)
        except ValueError as exc:
            print(json.dumps({"status": "seed_failed", "error": str(exc)}, ensure_ascii=False, indent=2))
            return 1
    lessons = None
    if cfg.lessons.enabled:
        try:
            from .lesson_bank import LessonBank

            lessons = LessonBank(cfg.paths.lessons_dir, cfg.lessons.harness_coord)
        except Exception:
            lessons = None
    agent = CodingAgent(
        cfg,
        args.workdir,
        llm,
        lessons=lessons,
        eval_cmd=args.eval_cmd,
        max_steps=args.max_steps,
        max_debug_depth=args.max_debug_depth,
        maximize=not args.lower_is_better,
        seed=cfg.loop.seed,
        tree_path=args.tree,
    )
    out = agent.run(args.task).to_dict()
    out["llm_status"] = llm.pytrio_status()
    if seeded:
        out["seed"] = seeded
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["status"] in ("finished", "step_limit") else 1


def _cmd_knowledge(args) -> int:
    """知识层：爬虫账本 / 入库 / 经验抽取 / 离线检索问答。"""
    from . import knowledge
    from .budget import BudgetLedger
    from .llm import LLMClient

    cfg = load_config(args.config)
    ledger = knowledge.ledger_of(cfg)
    if args.action == "status":
        from knowledge_base.retriever import KnowledgeBase

        out = {"ledger": ledger.summary(),
               "kb": KnowledgeBase.load(knowledge.kb_root(cfg)).stats()}
    elif args.action == "crawl":
        # 爬完直接触发自进化；语料没变化时进化会自行跳过，不花 token
        out = knowledge.crawl(cfg, only=args.only, delay=args.delay, chain=not args.no_evolve,
                              offline=args.offline, eval_size=args.eval_size,
                              max_generations=args.max_generations)
    elif args.action == "evolve":
        out = knowledge.evolve(cfg, reason="manual", force=args.force, offline=args.offline,
                               eval_size=args.eval_size, max_generations=args.max_generations, channel=args.channel)
    elif args.action == "ingest":
        out = knowledge.ingest(cfg)
    elif args.action == "extract":
        llm = LLMClient(cfg.llm, BudgetLedger(cfg.budget, cfg.paths.budget_path))
        out = knowledge.extract(cfg, llm, limit=args.limit)
    elif args.action == "ask":
        if not args.query:
            print(json.dumps({"error": "ask 需要 --query"}, ensure_ascii=False))
            return 2
        llm = None
        if not args.no_llm:
            llm = LLMClient(cfg.llm, BudgetLedger(cfg.budget, cfg.paths.budget_path))
        out = knowledge.ask(cfg, args.query, k=args.k, task=args.task, llm=llm)
    else:
        print(json.dumps({"error": f"未知 action: {args.action}"}, ensure_ascii=False))
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def _cmd_agent_lab(args) -> int:
    """Agent 实验台：agent 自己改代码出候选，平台只给数据和评分。"""
    from dataclasses import replace

    from .budget import BudgetLedger
    from .lab import AgentLab
    from .llm import LLMClient

    cfg = load_config(args.config)
    if cfg.llm.mode not in ("pytrio", "openai"):
        cfg.llm = replace(cfg.llm, mode="pytrio")
    llm = LLMClient(cfg.llm, BudgetLedger(cfg.budget, cfg.paths.budget_path))
    if not llm.available:
        print(json.dumps({"status": "error", "reason": "模型后端不可用；实验台不使用规则兜底",
                          "llm": llm.pytrio_status()}, ensure_ascii=False, indent=2))
        return 1
    lab = AgentLab(cfg, llm, line=args.line, pkg=args.pkg, hidden=args.hidden,
                   workdir=args.workdir, max_steps=args.max_steps, fresh=args.fresh,
                   lobo=not args.no_lobo)
    print(json.dumps(lab.run(args.rounds), ensure_ascii=False, indent=2))
    return 0


def _cmd_sft_pytrio(args) -> int:
    """PyTRIO 千问 LoRA：默认 dry-run，`--go --yes-spend` 才真训练并产出 trio:// 路径。"""
    from .integrations import pytrio_sft

    cfg = load_config(args.config)
    legacy = [Path(p) for p in args.legacy] if args.legacy is not None else pytrio_sft.default_legacy_paths()
    extra = [Path(p) for p in args.extra] if args.extra else []
    out = pytrio_sft.train(
        cfg,
        out_dir=args.out,
        legacy_paths=legacy,
        extra_paths=extra,
        base_model=args.base_model,
        rank=args.rank,
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_samples=args.max_samples,
        name=args.name,
        resume_path=args.resume,
        resume_mode=args.resume_mode,
        save_state=not args.no_save_state,
        state_name=args.state_name,
        go=args.go,
        yes_spend=args.yes_spend,
    )
    if args.probe and out.get("trio_path"):
        out["probe"] = pytrio_sft.probe(cfg, out["trio_path"], args.probe)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("status") in ("dry_run", "trained") else 1


def _cmd_decision_model(args) -> int:
    """PyTRIO 决策模型（Jev 稀疏监督）：stats 只看语料；train 默认 dry-run，
    `--go --yes-spend` 才真训练；evaluate 只评冻结 dev 切片，不提供 test 评测（test 封存）。"""
    from .integrations import pytrio_decision as dm

    cfg = load_config(args.config)
    bench = cfg.paths.root / "benchmarks" / "decision" / "bench.jsonl"
    slice_path = cfg.paths.root / "benchmarks" / "decision" / "eval_slice.json"
    if args.action == "evaluate":
        if not args.trio_path:
            print("evaluate 需要 --trio-path（已保存的 trio:// 权重路径）")
            return 2
        out = dm.evaluate_decision_model(cfg, args.trio_path, dm.slice_records(bench, slice_path),
                                        limit=args.limit)
    else:
        subset = dm.build_training_set(bench, slice_path, [Path(p) for p in args.extra])
        if args.action == "stats":
            out = {"status": "stats", "trainable_groups": subset["bench_groups"],
                   "excluded_slice_groups": subset["excluded_slice_groups"],
                   "blocked": subset["blocked"], "corpus_stats": dm.corpus_stats(subset["records"])}
        else:
            out = dm.train_decision_model(
                cfg, subset["records"], args.out, go=args.go, yes_spend=args.yes_spend,
                epochs=args.epochs, rank=args.rank, learning_rate=args.lr,
                batch_size=args.batch_size, seed=args.seed,
                estimated_minutes=args.estimated_minutes)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("status") in ("stats", "dry_run", "trained") else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="harness", description="工业模型自进化 Harness")
    ap.add_argument("--config", default=None, help="YAML 配置路径")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init-data", help="生成合成数据（无官方数据包时本地自测）")
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--shards", type=int, default=6)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=_cmd_init_data)

    p = sub.add_parser("run", help="运行自进化闭环")
    p.add_argument("--cycles", type=int, default=None)
    p.set_defaults(func=_cmd_run)

    sub.add_parser("status", help="查看 champion、预算与策略状态").set_defaults(func=_cmd_status)

    p = sub.add_parser("rollback", help="手动回滚到上一版本")
    p.add_argument("--reason", default="manual")
    p.set_defaults(func=_cmd_rollback)

    p = sub.add_parser("records", help="汇总实验记录，可选导出 CSV")
    p.add_argument("--csv", default=None)
    p.set_defaults(func=_cmd_records)

    p = sub.add_parser("detectors", help="19 条漂移检测器：注册表 / 参考集 vs 流数据")
    p.add_argument("--reference", default=None, help="参考集 CSV（缺省用 config 的 paths.reference_csv）")
    p.add_argument("--stream", default=None, help="流数据 CSV（缺省用 data/stream_01.csv）")
    p.set_defaults(func=_cmd_detectors)

    sub.add_parser("doctor", help="环境与依赖自检").set_defaults(func=_cmd_doctor)

    sub.add_parser("init-manifest", help="重新生成核心编排文件签名（开发者手动改核心后用）").set_defaults(func=_cmd_init_manifest)

    p = sub.add_parser("export-patch", help="赛后一键导出 git diff patch + manifest 快照")
    p.add_argument("--out", default="postmortem", help="导出目录")
    p.set_defaults(func=_cmd_export_patch)

    p = sub.add_parser("lessons", help="Kapso 经验库：索引/探针队列/退役")
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--probes", action="store_true")
    p.add_argument("--retire", default=None)
    p.add_argument("--reason", default="manual")
    p.set_defaults(func=_cmd_lessons)

    p = sub.add_parser("evolve", help="OpenEvolve 岛屿种群状态")
    p.add_argument("--top-k", type=int, default=5)
    p.set_defaults(func=_cmd_evolve)

    p = sub.add_parser("bench", help="内部基准（MLE-bench 契约）")
    p.add_argument("--task", default="synthetic-drift")
    p.add_argument("--work", default=str(Path(__file__).resolve().parents[1] / "state" / "bench"))
    p.set_defaults(func=_cmd_bench)

    p = sub.add_parser("inspect-eval", help="inspect_ai 标准化 eval（离线 mockllm）")
    p.add_argument("--out", default=None)
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("dvc", help="DVC 数据/流水线版本")
    p.add_argument("--action", default="status", choices=["init", "track", "pipeline", "repro", "status"])
    p.add_argument("--paths", nargs="*", default=None)
    p.add_argument("--stage", default=None)
    p.set_defaults(func=_cmd_dvc)

    p = sub.add_parser("finetune", help="LlamaFactory：导出 SFT 数据 + 生成配置")
    p.add_argument("--out", default="state/finetune")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--train", action="store_true", help="真的拉起训练（默认只生成配置）")
    p.set_defaults(func=_cmd_finetune)

    sub.add_parser("integrations", help="第三方能力可用性一览").set_defaults(func=_cmd_integrations)

    p = sub.add_parser("pytrio-check", help="PyTRIO SDK/Key/模型自检，可选真发一次采样")
    p.add_argument("--query", action="store_true", help="查询账号可用模型列表（联网）")
    p.add_argument("--prompt", default=None, help="真发一次采样验证链路（会计 token）")
    p.set_defaults(func=_cmd_pytrio)

    p = sub.add_parser("agent", help="AIDE 式编码 agent：受限工具改代码 + 评估 + 方案树")
    p.add_argument("--task", required=True, help="自然语言任务")
    p.add_argument("--workdir", default=str(Path(__file__).resolve().parents[1] / "state" / "agent_ws"))
    p.add_argument("--eval-cmd", default=None, help="评估命令；输出 JSON 含 metric 或 pytest 通过率")
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--max-debug-depth", type=int, default=2)
    p.add_argument("--lower-is-better", action="store_true", help="指标越小越好（如 rmse）")
    p.add_argument("--tree", default=None, help="方案树路径（缺省 state/agent_tree.json）")
    p.add_argument("--seed-from", default=None, help="把该目录复制成工作区（跳过 state/data/大文件）")
    p.set_defaults(func=_cmd_agent)

    p = sub.add_parser("knowledge", help="爬虫账本 / 语料入库 / 经验抽取 / 离线检索问答 / 提示词自进化")
    p.add_argument("--action", choices=["status", "crawl", "ingest", "extract", "ask", "evolve"], default="status")
    p.add_argument("--only", action="append", default=None, help="只爬指定 source id，可重复")
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=3, help="一次最多抽取几张经验卡")
    p.add_argument("--query", default=None)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--task", default=None, help="检索时优先该任务（A/B/C）")
    p.add_argument("--no-llm", action="store_true", help="强制只用检索，不调模型")
    p.add_argument("--offline", action="store_true", help="自进化只跑规则轨与质检，不调模型")
    p.add_argument("--no-evolve", action="store_true", help="crawl 后不触发自进化")
    p.add_argument("--force", action="store_true", help="evolve 忽略触发指纹，强制重跑")
    p.add_argument("--eval-size", type=int, default=20, help="自进化的 dev 评估切片条数")
    p.add_argument("--max-generations", type=int, default=2, help="自进化最多迭代几代")
    p.add_argument("--channel", choices=["decision", "submission", "all"], default="decision",
                   help="进化哪个提示词通道：decision=旧动作空间，submission=官方提交超参决策")
    p.set_defaults(func=_cmd_knowledge)

    p = sub.add_parser("agent-lab", help="Agent 实验台：agent 改代码出候选，平台只评分")
    p.add_argument("--line", default="B")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--workdir", default=None)
    p.add_argument("--pkg", default=None, help="假平台数据包目录")
    p.add_argument("--hidden", default=None, help="隐藏集 JSONL（只做事后报告）")
    p.add_argument("--fresh", action="store_true", help="清空工作区重新开始")
    p.add_argument("--no-lobo", action="store_true", help="跳过留一轴承评分（默认开启）")
    p.set_defaults(func=_cmd_agent_lab)

    p = sub.add_parser("sft-pytrio", help="PyTRIO 千问 LoRA：构建语料并微调，产出 trio:// 权重路径")
    p.add_argument("--out", default=None, help="语料与结果目录（缺省 state/pytrio_sft）")
    p.add_argument("--legacy", nargs="*", default=None, help="老代 chat JSONL 语料路径（缺省自动探测）")
    p.add_argument("--extra", nargs="*", default=None, help="额外 chat JSONL 语料")
    p.add_argument("--base-model", default=None, help="缺省用 llm.pytrio_model")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--max-samples", type=int, default=64)
    p.add_argument("--name", default=None, help="权重名（save_weights_for_sampler 用）")
    p.add_argument("--resume", default=None, help="续训起点：上一轮 save_state 的 trio:// 路径")
    p.add_argument("--resume-mode", choices=["state", "weights"], default="state",
                   help="state=恢复权重+优化器；weights=只恢复权重")
    p.add_argument("--state-name", default=None, help="save_state 的名称")
    p.add_argument("--no-save-state", action="store_true", help="不保存 Train checkpoint（无法续训）")
    p.add_argument("--go", action="store_true", help="真的发起训练（默认 dry-run）")
    p.add_argument("--yes-spend", action="store_true", help="确认消耗 PyTRIO 额度")
    p.add_argument("--probe", default=None, help="训练后用该提示词验证权重可加载")
    p.set_defaults(func=_cmd_sft_pytrio)

    p = sub.add_parser("decision-model", help="PyTRIO 决策模型（Jev 稀疏监督）：观测 → 动作的单 token 分类")
    p.add_argument("--action", choices=["stats", "train", "evaluate"], default="stats")
    p.add_argument("--extra", nargs="*", default=[], help="额外决策语料（与基准观测重复的会被拒绝）")
    p.add_argument("--out", default=None, help="结果目录（缺省 state/pytrio_decision）")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--estimated-minutes", type=float, default=5.0,
                   help="训练前用于预算账本预检的 GPU 分钟估时")
    p.add_argument("--trio-path", default=None, help="evaluate：已保存的 trio:// 权重路径")
    p.add_argument("--limit", type=int, default=None, help="evaluate：只评前 N 条")
    p.add_argument("--go", action="store_true", help="真的发起训练（默认 dry-run）")
    p.add_argument("--yes-spend", action="store_true", help="确认消耗 PyTRIO 额度")
    p.set_defaults(func=_cmd_decision_model)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
