API Reference
=============

These are the main entry points for typical use. The `HadoManager` is the main data structure that will run the automation pipeline and create the `HadoNucleotideDesign` structure that can then be exported to other CAD software (e.g., oxDNA, caDNAno, scadnano). Generally, there is not much to read here because the package is meant to automate a coarse input (i.e., a mesh) and maybe some custom args!

However, the `HadoManager` required the `Geometry`, `StapleArgs`, and `ScaffoldArgs` as inputs. Overall, the default values can / should be used in `StapleArgs` as these are what were used in experimental characterization in the journal article. However, the `scaffold_sequence` in the `ScaffoldArgs` can be used to ensure staples are properly sequenced. The Geometry class can be used to read-in standard mesh files (e.g., .ply or .obj) OR a list of vertices and edges can be passed in to create the `Geometry`. Once these three args are defined, you can pass them into the `HadoManager` and run the automated design algorithm using `HadoManager.run()`. From there, you can export this final model to other tools by e.g., `HadoManager.write_cadnano()`.

Please see the Tutorial notebook for a walk-through on how to use this package.

Custom lattice configurations can be passed directly to a manager. Use
``dataclasses.replace`` to customize a built-in definition, or construct a
``LatticeConfig`` with your own geometry and crossover rules:

.. code-block:: python

   from dataclasses import replace
   from hado import HadoManager, get_lattice_config

   custom = replace(get_lattice_config("dna_square"),
                    name="my_square", inter_helix_gap=1.2)
   manager = HadoManager.load_default("Y junction")
   manager.set_lattice_config(custom)
   manager.run()

When constructing a manager, use ``HadoManager("design", geometry,
lattice_config=custom)``. ``ScaffoldArgs(lattice_config=custom)`` is also
supported. Each design retains its own configuration, including when saved
and loaded. ``manager.set_lattice_type("dna_honeycomb")`` switches back to a
built-in definition. A custom ``grid_type`` also requires a compatible
cross-section generator, supplied with ``manager.set_cross_section_generator``.

Note that the API documentation has been auto-generated using Sphinx, if you have specific questions please reach out or open a GitHub Issue and I will try and help out as much as I can.

.. autofunction:: hado.HadoManager
.. autoclass:: hado.ScaffoldArgs
.. autoclass:: hado.StapleArgs
.. autoclass:: hado.Geometry
.. autoclass:: hado.HadoNucleotideModel
.. autoclass:: hado.LatticeConfig
.. autofunction:: hado.get_lattice_config
