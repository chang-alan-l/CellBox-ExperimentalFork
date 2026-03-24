"""
Version information for CellBox.
"""

__version__ = '0.4.0'
VERSION = __version__


def get_msg() -> None:
    """Print the version history."""

    changelog = [
        """
        version 0.3.2
        -- Feb 10, 2023 --
        * Modify CellBox to support TF2
        """,

        """
        version 0.4.0
        -- Mar 2026 --
        * Migrate from TensorFlow to JAX + diffrax
        * Use diffrax for differentiable ODE solving
        * Use optax for optimization
        * Add support for adaptive ODE stepping
        * Add new ODE solvers: tsit5, dopri5, dopri8
        """
    ]
    print(
        "=" * 80 + '\n'
        r"   _____     _ _ ____              " '\n'
        r"  / ____|   | | |  _ \             " '\n'
        r" | |     ___| | | |_) | _____  __  " '\n'
        r" | |    / _ \ | |  _ < / _ \ \/ /  " '\n'
        r" | |___|  __/ | | |_) | (_) >  <   " '\n'
        r"  \_____\___|_|_|____/ \___/_/\_\  " '\n'
        "Running CellBox scripts developed in Sander lab\n"
        "Maintained by Bo Yuan, Judy Shen, and Augustin Luna; contributions by Daniel Ritter"
    )

    print(changelog[-1])
    print(
        "Tutorials and documentations are available at https://github.com/sanderlab/CellBox\n"
        "If you want to discuss the usage or to report a bug, please use the 'Issues' function at GitHub.\n"
        "If you find CellBox useful for your research, please consider citing the corresponding publication.\n"
        "For more information, please email us at boyuan@g.harvard.edu and c_shen@g.harvard.edu, "
        "augustin_luna@hms.harvard.edu\n",
        "-" * 80
    )
