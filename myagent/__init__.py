"""PaperHelper 论文检索与问答程序。

源码按业务职责放在子包中。`_compat` 保留旧顶层模块名的导入能力，
使已有命令、实验工具和复现脚本可以逐步迁移。
"""

from ._compat import install_module_aliases

install_module_aliases()
