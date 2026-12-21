"""Shared helpers of the examples.

An example module holds only the model: its node classes, ``build_system`` and a
short ``main``.  Everything else lives here or in the ``figures`` module next to
the example:

* :mod:`examples.utils.figstyle` -- one figure style for all examples, the phase
  graph drawn from the compiled system;
* :mod:`examples.utils.animation` -- GIF animations drawn with that style;
* :mod:`examples.utils.cli` -- command-line options as a dataclass parsed by ``tyro``;
* :mod:`examples.utils.console` -- the compile report printed by every example.
"""
