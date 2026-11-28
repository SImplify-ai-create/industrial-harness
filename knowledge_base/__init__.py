"""离线知识库：构建期由 tools/crawl_knowledge.py 生成，比赛时只读检索，不联网。"""

__all__ = ["KnowledgeBase"]


def __getattr__(name: str):
    if name == "KnowledgeBase":
        from .retriever import KnowledgeBase

        return KnowledgeBase
    raise AttributeError(name)
