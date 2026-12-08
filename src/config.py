"""配置加载与访问。读取 config.yaml，提供点号访问与默认值。

用法：
    from .config import load_config
    cfg = load_config("config.yaml")
    cfg.paths.work_dir        # -> str
    cfg.dataset.size          # -> int
    cfg.get("stage1.epochs", 60)
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class Section:
    """让 dict 支持属性访问，并保留 .get。"""

    def __init__(self, data: dict):
        self._d = data or {}

    def __getattr__(self, name: str) -> Any:
        if name in self._d:
            val = self._d[name]
            return Section(val) if isinstance(val, dict) else val
        raise AttributeError(name)

    def __getitem__(self, name: str) -> Any:
        return self._d[name]

    def get(self, name: str, default: Any = None) -> Any:
        val = self._d.get(name, default)
        return Section(val) if isinstance(val, dict) else val

    def as_dict(self) -> dict:
        return self._d

    def __contains__(self, name: str) -> bool:
        return name in self._d


class Config(Section):
    def __init__(self, data: dict, path: Path | None = None):
        super().__init__(data)
        self.path = path
        self._root = Path(path).resolve().parent if path else Path.cwd()

    def get(self, dotted: str, default: Any = None) -> Any:
        """支持 'stage1.epochs' 这种点号路径。"""
        cur: Any = self._d
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def path_of(self, dotted: str) -> Path:
        """把配置里的路径解析成绝对路径（相对 config 文件目录）。"""
        raw = self.get(dotted)
        if raw is None:
            raise KeyError(f"config path missing: {dotted}")
        p = Path(raw)
        return p if p.is_absolute() else (self._root / p)

    def require(self, dotted: str) -> Any:
        val = self.get(dotted)
        if val is None:
            raise KeyError(f"config missing required key: {dotted}")
        return val


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return Config(copy.deepcopy(data), path=path)


def ensure_dirs(*dirs: str | Path) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
