"""A kit for assembling small two-player games of hidden information from parts (docs/gamekit.md).

    spec.py     the parts: what is dealt, betting rounds, a public card, a ladder of claims, who wins at the end
    engine.py   the rules of any game put together from them, as a tree that can be walked exhaustively
    solve.py    exact answers about strategies in such a game (no sampling)
    text.py     a game's rules and a decision point as a prompt; an answer as an action
    family.py   random games drawn from the parts, for training and for measuring
    named.py    known games put together from the same parts: Kuhn poker, Leduc hold'em, liar's dice
    run.py      self-play on a new game at every step, measured at games never trained on
"""
