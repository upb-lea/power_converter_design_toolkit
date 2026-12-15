.. sectnum::

Welcome to the Power Converter Design Toolbox (PCDT)
====================================================


Installation
---------------------------------------
Install the Toolbox as a developer

::

    pip install -e .

Manufacturing data generation: parallel workers
----------------------------------------------
Manufacturing data generation selects the number of workers automatically from
the usable logical CPUs and the number of combinations. There is no fixed
four-worker limit. Python 3.13 and newer use ``os.process_cpu_count()``; older
Python versions use CPU affinity where available, then the system CPU count.
If CPU detection fails, processing falls back to one worker.

An optional positive integer ``max_processes`` in ``progFlow.toml`` limits the
worker count independently for each generation stage. Add the setting to the
existing sections, for example:

.. code-block:: toml

    [pre_data_generation]
    # Keep the existing settings in this section.
    max_processes = 8

    [data_generation]
    # Keep the existing settings in this section.
    max_processes = 16

Omit ``max_processes`` for automatic selection, or set it to ``1`` for serial
execution. Existing configuration files remain valid. The setting only affects
manufacturing data generation, not browser generation or component optimization.

The selected worker count is logged. RAM usage is not limited automatically:
each worker may start an additional FreeCAD process. On memory-constrained
systems, configure a suitable maximum based on measured peak memory usage.

Power Converter Design Toolbox (PCDT) documentation
===========================================================


.. automodule:: pcdt
   :members:
   :exclude-members: BaseModel, NavigationToolbar, QApplication, QMainWindow, QTabWidget, QVBoxLayout, QWidget, FigureCanvas, defaultdict, wraps
   :imported-members:
   :undoc-members:
   :show-inheritance:

