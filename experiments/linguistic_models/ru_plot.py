"""Use the same charts as in 05, writing only into the new directory."""
from . import lex_plot


if __name__ == '__main__':
    lex_plot.ROOT = lex_plot.ROOT.parent/'06_russian_tree'
    lex_plot.LABELS[2] = 'Словарь, вес G = 0'
    lex_plot.plot()
