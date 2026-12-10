"""evalkit 步骤适配器的默认实现集合。

导入本包即完成注册（registry 里随即出现各实现名）。
新增实现放到同目录下的新文件，并在下面加一行 import。
"""
from . import datasets, models, prompts, readings, scorings   # noqa: F401
