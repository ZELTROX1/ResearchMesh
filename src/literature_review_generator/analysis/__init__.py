"""Analysis components for the Literature Review Generator."""

from importlib import import_module

__all__ = ["GapDetector", "MethodologyExtractor", "SemanticAnalyzer", "StatisticalAnalyzer", "TopicModeler"]


def __getattr__(name: str):
    """Lazily import heavy analysis components on demand."""
    module_map = {
        "GapDetector": "gap_detector",
        "MethodologyExtractor": "methodology_extractor",
        "SemanticAnalyzer": "semantic_analyzer",
        "StatisticalAnalyzer": "statistical_analyzer",
        "TopicModeler": "topic_modeler",
    }
    if name not in module_map:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f"{__name__}.{module_map[name]}")
    return getattr(module, name)
